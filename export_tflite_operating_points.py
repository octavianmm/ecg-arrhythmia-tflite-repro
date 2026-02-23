#!/usr/bin/env python3
"""Export trained cascade models to TFLite for deployment operating points.

Profiles:
- locked_balanced: models + thresholds from sveb_cascade_best_locked.
- locked_high_precision: models from sveb_cascade_best_locked and stricter
  thresholds from sveb_recalib_obj_pooled_t95.
- opt_push2_balanced: models + thresholds from sveb_cascade_opt_push2_locked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import tensorflow as tf
from tensorflow import keras


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project_root",
        type=Path,
        default=Path("/Users/octavian/work/ENFIELD/repro_sensors_23_01365"),
    )
    p.add_argument(
        "--profiles",
        type=str,
        default="locked_balanced,locked_high_precision,opt_push2_balanced",
        help=(
            "Comma-separated preset profiles. Choices: locked_balanced, "
            "locked_high_precision, opt_push2_balanced."
        ),
    )
    p.add_argument(
        "--quantization",
        type=str,
        default="float32",
        choices=["float32", "dynamic", "float16", "int8"],
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/Users/octavian/work/ENFIELD/repro_sensors_23_01365/artifacts/tflite"),
    )
    p.add_argument(
        "--rep_cache",
        type=Path,
        default=Path(
            "/Users/octavian/work/ENFIELD/repro_sensors_23_01365/data/cache/mitdb_beats_fs128_len64.npz"
        ),
        help="Representative dataset cache used for int8 quantization.",
    )
    p.add_argument("--rep_samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_profile_specs(project_root: Path) -> dict[str, dict[str, Path]]:
    runs = project_root / "runs"
    return {
        "locked_balanced": {
            "model_run_dir": runs / "sveb_cascade_best_locked",
            "threshold_report": runs / "sveb_cascade_best_locked" / "report_summary.json",
        },
        "locked_high_precision": {
            "model_run_dir": runs / "sveb_cascade_best_locked",
            "threshold_report": runs / "sveb_cascade_best_locked" / "report_high_precision_t95.json",
        },
        "opt_push2_balanced": {
            "model_run_dir": runs / "sveb_cascade_opt_push2_locked",
            "threshold_report": runs / "sveb_cascade_opt_push2_locked" / "report_summary.json",
        },
    }


def load_report(report_path: Path) -> dict[str, Any]:
    with report_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def representative_dataset_from_cache(
    rep_cache: Path, rep_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if not rep_cache.exists():
        raise FileNotFoundError(f"Representative cache not found: {rep_cache}")
    data = np.load(rep_cache, allow_pickle=False)
    if "derivative" not in data or "rr" not in data:
        raise KeyError(f"{rep_cache} missing derivative/rr arrays.")
    ecg = data["derivative"].astype(np.float32)[..., None]
    rr = data["rr"].astype(np.float32)[..., None]
    if len(ecg) != len(rr):
        raise ValueError("Representative derivative and rr arrays have mismatched lengths.")
    if rep_samples <= 0:
        raise ValueError("rep_samples must be > 0")
    n = min(rep_samples, len(ecg))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ecg), size=n, replace=False)
    return ecg[idx], rr[idx]


def _select_rep_tensor_for_input(
    input_name: str, input_shape: tuple[int | None, ...], ecg: np.ndarray, rr: np.ndarray
) -> np.ndarray:
    lname = input_name.lower()
    if "ecg" in lname:
        return ecg
    if "rr" in lname:
        return rr
    if len(input_shape) >= 2 and input_shape[1] == 64:
        return ecg
    if len(input_shape) >= 2 and input_shape[1] == 4:
        return rr
    raise ValueError(f"Cannot map representative tensor for input '{input_name}' shape={input_shape}")


def make_representative_dataset_ordered(
    ordered_inputs: list[np.ndarray],
) -> Iterator[list[np.ndarray]]:
    n = len(ordered_inputs[0])
    for arr in ordered_inputs[1:]:
        if len(arr) != n:
            raise ValueError("Representative input arrays must have equal length.")
    for i in range(n):
        yield [arr[i : i + 1] for arr in ordered_inputs]


def tflite_io_details(tflite_bytes: bytes) -> dict[str, Any]:
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    inputs = []
    for d in interpreter.get_input_details():
        q_scale, q_zero = d.get("quantization", (0.0, 0))
        inputs.append(
            {
                "name": d["name"],
                "shape": d["shape"].tolist(),
                "dtype": str(np.dtype(d["dtype"])),
                "quantization": {
                    "scale": float(q_scale),
                    "zero_point": int(q_zero),
                },
            }
        )
    outputs = []
    for d in interpreter.get_output_details():
        q_scale, q_zero = d.get("quantization", (0.0, 0))
        outputs.append(
            {
                "name": d["name"],
                "shape": d["shape"].tolist(),
                "dtype": str(np.dtype(d["dtype"])),
                "quantization": {
                    "scale": float(q_scale),
                    "zero_point": int(q_zero),
                },
            }
        )
    return {"inputs": inputs, "outputs": outputs}


def convert_model_to_tflite(
    model: keras.Model,
    quantization: str,
    rep_data: tuple[np.ndarray, np.ndarray] | None = None,
) -> bytes:
    if quantization == "dynamic":
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        return converter.convert()
    elif quantization == "float16":
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        return converter.convert()
    elif quantization == "int8":
        if rep_data is None:
            raise ValueError("int8 quantization requires representative data.")
        ecg, rr = rep_data
        # Conversion can require either Keras input order or converter internal order.
        # Try both [ecg, rr] and [rr, ecg] to make calibration robust.
        rep_orders: list[list[np.ndarray]] = [[ecg, rr], [rr, ecg]]
        last_err: Exception | None = None
        for ordered in rep_orders:
            try:
                converter = tf.lite.TFLiteConverter.from_keras_model(model)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.representative_dataset = (
                    lambda ordered=ordered: make_representative_dataset_ordered(ordered)
                )
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
                return converter.convert()
            except Exception as e:  # noqa: BLE001 - try fallback conversion order.
                last_err = e
        if last_err is not None:
            raise last_err
        raise RuntimeError("int8 conversion failed unexpectedly.")
    elif quantization != "float32":
        raise ValueError(f"Unsupported quantization mode: {quantization}")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()


def export_profile(
    profile_name: str,
    spec: dict[str, Path],
    out_dir: Path,
    quantization: str,
    rep_data: tuple[np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    model_run_dir = spec["model_run_dir"]
    threshold_report = spec["threshold_report"]

    base_model_path = model_run_dir / "base_model.keras"
    gate_model_path = model_run_dir / "gate_model.keras"
    if not base_model_path.exists() or not gate_model_path.exists():
        raise FileNotFoundError(
            f"Missing model files for {profile_name} in {model_run_dir}"
        )
    if not threshold_report.exists():
        raise FileNotFoundError(f"Missing threshold report for {profile_name}: {threshold_report}")

    report = load_report(threshold_report)
    tuned_params = report.get("tuned_params", {})
    tuned_metrics = report.get("tuned_test_metrics", {})

    base_model = keras.models.load_model(base_model_path, compile=False)
    gate_model = keras.models.load_model(gate_model_path, compile=False)

    profile_out = out_dir / profile_name
    profile_out.mkdir(parents=True, exist_ok=True)

    base_tflite = convert_model_to_tflite(base_model, quantization, rep_data=rep_data)
    gate_tflite = convert_model_to_tflite(gate_model, quantization, rep_data=rep_data)
    base_io = tflite_io_details(base_tflite)
    gate_io = tflite_io_details(gate_tflite)

    base_out = profile_out / f"base_model.{quantization}.tflite"
    gate_out = profile_out / f"gate_model.{quantization}.tflite"
    base_out.write_bytes(base_tflite)
    gate_out.write_bytes(gate_tflite)

    op_cfg = {
        "profile": profile_name,
        "quantization": quantization,
        "class_order": ["N", "SVEB", "VEB"],
        "base_model_io": base_io,
        "gate_model_io": gate_io,
        "cascade_thresholds": tuned_params,
        "test_metrics": tuned_metrics,
        "source": {
            "model_run_dir": str(model_run_dir),
            "threshold_report": str(threshold_report),
        },
        "artifacts": {
            "base_tflite": str(base_out),
            "gate_tflite": str(gate_out),
        },
    }
    cfg_out = profile_out / f"operating_point.{quantization}.json"
    with cfg_out.open("w", encoding="utf-8") as f:
        json.dump(op_cfg, f, indent=2)
    # Keep a convenience file with last exported operating point.
    latest_cfg_out = profile_out / "operating_point.json"
    with latest_cfg_out.open("w", encoding="utf-8") as f:
        json.dump(op_cfg, f, indent=2)

    return {
        "profile": profile_name,
        "base_tflite": str(base_out),
        "gate_tflite": str(gate_out),
        "operating_point": str(cfg_out),
    }


def main() -> None:
    args = parse_args()
    specs = build_profile_specs(args.project_root)

    selected = [x.strip() for x in args.profiles.split(",") if x.strip()]
    if not selected:
        raise ValueError("No profile selected.")
    unknown = [x for x in selected if x not in specs]
    if unknown:
        raise ValueError(f"Unknown profile(s): {', '.join(unknown)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rep_data = None
    if args.quantization == "int8":
        rep_data = representative_dataset_from_cache(
            rep_cache=args.rep_cache,
            rep_samples=int(args.rep_samples),
            seed=int(args.seed),
        )

    exported: list[dict[str, Any]] = []
    for name in selected:
        result = export_profile(
            profile_name=name,
            spec=specs[name],
            out_dir=args.output_dir,
            quantization=args.quantization,
            rep_data=rep_data,
        )
        exported.append(result)
        print(f"Exported {name} -> {result['base_tflite']}, {result['gate_tflite']}")

    manifest = {
        "project_root": str(args.project_root),
        "quantization": args.quantization,
        "profiles": exported,
    }
    manifest_path = args.output_dir / f"manifest_{args.quantization}.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
