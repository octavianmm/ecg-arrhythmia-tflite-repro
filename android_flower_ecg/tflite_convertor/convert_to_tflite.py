#!/usr/bin/env python3
"""Build ECG transfer-learning TFLite package for the Flower Android client.

The exported package follows Android TransferLearningModel expectations:
- initialize.tflite
- bottleneck.tflite
- train_head.tflite
- inference.tflite
- optimizer.tflite

Model design for compatibility and robustness:
- Base (bottleneck) model: our pretrained ECG feature extractor up to `concat`
  (single fused input of length 68 = derivative ECG 64 + RR 4).
- Head model: trainable softmax classifier on top of bottleneck features.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from tfltransfer import bases, heads, optimizers  # noqa: E402
from tfltransfer.tflite_transfer_converter import TFLiteTransferConverter  # noqa: E402


DEFAULT_SOURCE_MODEL = (
    THIS_DIR.parent.parent / "runs" / "sveb_cascade_best_locked" / "base_model.keras"
)
DEFAULT_OUT_DIR = THIS_DIR.parent / "client" / "app" / "src" / "main" / "assets" / "model"


class WarmStartSoftmaxHead(heads.SoftmaxClassifierHead):
    """Softmax head with optional pretrained initialization."""

    def __init__(
        self,
        train_batch_size: int,
        input_shape: tuple[int, ...],
        num_classes: int,
        init_ws: np.ndarray | None = None,
        init_bs: np.ndarray | None = None,
    ) -> None:
        super().__init__(train_batch_size, input_shape, num_classes)
        self._init_ws = init_ws
        self._init_bs = init_bs

    def generate_initial_params(self):
        ws_shape = (self._num_features, self._num_classes)
        bs_shape = (self._num_classes,)

        ws = self._init_ws
        bs = self._init_bs
        if ws is None:
            ws = np.zeros(ws_shape, dtype=np.float32)
        if bs is None:
            bs = np.zeros(bs_shape, dtype=np.float32)

        if tuple(ws.shape) != ws_shape:
            raise ValueError(f"Warm-start weight shape mismatch: {ws.shape} vs {ws_shape}")
        if tuple(bs.shape) != bs_shape:
            raise ValueError(f"Warm-start bias shape mismatch: {bs.shape} vs {bs_shape}")

        ws_const = tf.constant(ws.astype(np.float32))
        bs_const = tf.constant(bs.astype(np.float32))

        @tf.function(input_signature=[tf.TensorSpec(shape=(), dtype=tf.float32)])
        def model_func(zero):
            del zero
            return ws_const, bs_const

        return model_func


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source_model",
        type=Path,
        default=DEFAULT_SOURCE_MODEL,
        help="Optional pretrained base_model.keras used to initialize feature extractor and classifier.",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Android assets/model output directory.",
    )
    p.add_argument(
        "--tmp_base_saved_model_dir",
        type=Path,
        default=THIS_DIR / "_tmp_feature_base",
        help="Temporary SavedModel directory for bottleneck export.",
    )
    p.add_argument("--train_batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument(
        "--clean_output",
        action="store_true",
        help="Delete output_dir before writing new TFLite files.",
    )
    p.add_argument(
        "--keep_tmp_base_saved_model",
        action="store_true",
        help="Keep temporary SavedModel directory used for bottleneck export.",
    )
    return p.parse_args()


def build_single_input_feature_base() -> keras.Model:
    sample_in = keras.Input(shape=(68,), name="sample_input")

    ecg = layers.Lambda(lambda x: tf.expand_dims(x[:, :64], axis=-1), name="slice_ecg")(sample_in)
    rr = layers.Lambda(lambda x: tf.expand_dims(x[:, 64:], axis=-1), name="slice_rr")(sample_in)

    conv = layers.Conv1D(filters=11, kernel_size=64, padding="same", name="conv1d_mf")(ecg)
    x = layers.BatchNormalization(name="bn")(conv)
    x = layers.Activation("tanh", name="tanh")(x)
    x = layers.GlobalMaxPooling1D(name="gmp")(x)

    r = layers.Dense(32, activation="relu", name="rr_dense1")(rr)
    r = layers.Dense(16, activation="relu", name="rr_dense2")(r)
    r = layers.Dense(8, activation="relu", name="rr_dense3")(r)
    r = layers.Flatten(name="rr_flatten")(r)

    bottleneck = layers.Concatenate(name="concat")([x, r])

    base = keras.Model(inputs=sample_in, outputs=bottleneck, name="mfcnn_v1_feature_base")
    return base


def load_pretrained_weights(
    base: keras.Model,
    source_model_path: Path,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if source_model_path is None or not source_model_path.exists():
        print("[convert] Source model missing, using random feature extractor + zero classifier init.")
        return None, None

    source_model = keras.models.load_model(source_model_path, compile=False)
    src_layers = {layer.name: layer for layer in source_model.layers}

    copied: list[str] = []
    for layer in base.layers:
        if layer.name not in src_layers:
            continue
        src_weights = src_layers[layer.name].get_weights()
        dst_weights = layer.get_weights()
        if not dst_weights:
            continue
        if len(src_weights) != len(dst_weights):
            continue
        if not all(sw.shape == dw.shape for sw, dw in zip(src_weights, dst_weights)):
            continue
        layer.set_weights(src_weights)
        copied.append(layer.name)

    print(f"[convert] Loaded source weights from: {source_model_path}")
    print(f"[convert] Copied base layers: {copied}")

    init_ws = None
    init_bs = None
    out_layer = src_layers.get("out")
    if out_layer is not None:
        out_weights = out_layer.get_weights()
        if len(out_weights) == 2:
            init_ws = out_weights[0].astype(np.float32)
            init_bs = out_weights[1].astype(np.float32)
            print("[convert] Warm-starting softmax head from source 'out' layer.")

    return init_ws, init_bs


def main() -> None:
    args = parse_args()

    if args.train_batch_size <= 0:
        raise ValueError("train_batch_size must be > 0")

    out_dir = args.output_dir.resolve()
    tmp_base_dir = args.tmp_base_saved_model_dir.resolve()

    if args.clean_output and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if tmp_base_dir.exists():
        shutil.rmtree(tmp_base_dir)

    feature_base = build_single_input_feature_base()
    init_ws, init_bs = load_pretrained_weights(feature_base, args.source_model)

    feature_base.save(str(tmp_base_dir), save_format="tf")

    base_path = bases.saved_model_base.SavedModelBase(str(tmp_base_dir))
    bottleneck_shape = tuple(int(x) for x in base_path.bottleneck_shape())

    head = WarmStartSoftmaxHead(
        train_batch_size=args.train_batch_size,
        input_shape=bottleneck_shape,
        num_classes=3,
        init_ws=init_ws,
        init_bs=init_bs,
    )

    converter = TFLiteTransferConverter(
        3,
        base_path,
        head,
        optimizers.SGD(args.learning_rate),
        train_batch_size=args.train_batch_size,
    )
    converter.convert_and_save(str(out_dir))

    print(f"[convert] Wrote model package to: {out_dir}")
    for name in [
        "initialize.tflite",
        "bottleneck.tflite",
        "train_head.tflite",
        "inference.tflite",
        "optimizer.tflite",
    ]:
        path = out_dir / name
        print(f"[convert] {'OK' if path.exists() else 'MISSING'} {path}")

    if not args.keep_tmp_base_saved_model and tmp_base_dir.exists():
        shutil.rmtree(tmp_base_dir)


if __name__ == "__main__":
    main()
