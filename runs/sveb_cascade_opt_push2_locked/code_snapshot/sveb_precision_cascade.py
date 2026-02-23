#!/usr/bin/env python3
"""SVEB precision optimization with cascade + hard-negative mining.

Pipeline:
1) Train base 3-class model (variant 1 style).
2) Train binary SVEB-vs-nonSVEB gate.
3) Mine hard negatives and retrain gate.
4) Tune cascade thresholds on validation for target SVEB precision.
5) Report baseline vs tuned test metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Ensure workspace root is importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro_sensors_23_01365.mfcnn_repro import (
    VARIANTS,
    _metrics,
    build_conv_init_weights,
    build_model,
    build_or_load_raw_cache,
    build_variant_dataset,
    compute_class_weight,
    compute_mf_templates,
    set_seed,
    split_masks_with_strategy,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--physionet_root",
        type=Path,
        default=Path("repro_sensors_23_01365/data/physionet"),
    )
    p.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("repro_sensors_23_01365/data/cache"),
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("repro_sensors_23_01365/runs/sveb_cascade"),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target_fs", type=int, default=128)
    p.add_argument("--segment_len", type=int, default=64)
    p.add_argument("--epochs_base", type=int, default=200)
    p.add_argument("--epochs_gate", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument(
        "--val_strategy",
        type=str,
        default="random_records",
        choices=["paper_cutoff", "random_records"],
    )
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--base_class_weight_scale", type=float, default=0.2)
    p.add_argument("--target_sveb_precision", type=float, default=0.70)
    p.add_argument("--min_sveb_recall", type=float, default=0.10)
    p.add_argument(
        "--threshold_objective",
        type=str,
        default="pooled",
        choices=["pooled", "record_macro"],
        help=(
            "Objective for threshold tuning: pooled beat-level SVEB metrics or "
            "macro average across SVEB-positive validation records."
        ),
    )
    p.add_argument(
        "--feasible_priority",
        type=str,
        default="recall_first",
        choices=["recall_first", "precision_first", "f1_first"],
        help="How to rank candidates once precision/recall constraints are satisfied.",
    )
    p.add_argument(
        "--base_sveb_thresholds",
        type=str,
        default="0.30,0.40,0.50,0.60,0.70,0.80,0.90,0.95",
    )
    p.add_argument(
        "--gate_thresholds",
        type=str,
        default="0.30,0.40,0.50,0.60,0.70,0.80,0.90,0.95,0.97,0.99",
    )
    p.add_argument(
        "--sveb_margin_thresholds",
        type=str,
        default="0.00,0.02,0.05,0.10,0.15,0.20",
    )
    p.add_argument("--hard_negative_threshold", type=float, default=0.40)
    p.add_argument("--hard_negative_multiplier", type=int, default=3)
    p.add_argument("--temporal_majority", action="store_true")
    p.add_argument(
        "--gate_loss_type",
        type=str,
        default="bce",
        choices=["bce", "focal", "asymmetric"],
        help="Loss used for SVEB gate training.",
    )
    p.add_argument(
        "--gate_alpha_pos",
        type=float,
        default=0.5,
        help="Positive-class weight used by focal/asymmetric loss.",
    )
    p.add_argument(
        "--gate_focal_gamma",
        type=float,
        default=2.0,
        help="Focusing parameter for focal loss.",
    )
    p.add_argument(
        "--gate_asym_gamma_pos",
        type=float,
        default=0.0,
        help="Positive focusing parameter for asymmetric loss.",
    )
    p.add_argument(
        "--gate_asym_gamma_neg",
        type=float,
        default=4.0,
        help="Negative focusing parameter for asymmetric loss.",
    )
    p.add_argument(
        "--gate_asym_clip",
        type=float,
        default=0.05,
        help="Clip value for negative probability in asymmetric loss.",
    )
    p.add_argument(
        "--save_models",
        action="store_true",
        help="Save trained base and gate models in output_dir.",
    )
    p.add_argument(
        "--load_base_model",
        type=Path,
        default=None,
        help="Optional path to a pre-trained base model. Requires --load_gate_model.",
    )
    p.add_argument(
        "--load_gate_model",
        type=Path,
        default=None,
        help="Optional path to a pre-trained gate model. Requires --load_base_model.",
    )
    p.add_argument("--verbose_fit", type=int, default=0)
    return p.parse_args()


def parse_float_list(s: str) -> list[float]:
    vals = [float(x.strip()) for x in s.split(",") if x.strip()]
    if not vals:
        raise ValueError("Expected at least one numeric candidate.")
    return vals


def build_sveb_gate_model() -> keras.Model:
    ecg_in = keras.Input(shape=(64, 1), name="ecg_in")
    rr_in = keras.Input(shape=(4, 1), name="rr_in")

    x = layers.Conv1D(16, 15, padding="same", activation="relu")(ecg_in)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(24, 9, padding="same", activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x)

    r = layers.Dense(16, activation="relu")(rr_in)
    r = layers.Flatten()(r)

    z = layers.Concatenate()([x, r])
    z = layers.Dense(24, activation="relu")(z)
    out = layers.Dense(1, activation="sigmoid")(z)
    return keras.Model([ecg_in, rr_in], out, name="sveb_gate")


def compile_and_fit(
    model: keras.Model,
    x_train_ecg: np.ndarray,
    x_train_rr: np.ndarray,
    y_train: np.ndarray,
    x_val_ecg: np.ndarray,
    x_val_rr: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    patience: int,
    class_weight: dict[int, float] | None,
    loss_override: str | Any = None,
    verbose_fit: int = 0,
) -> None:
    adam_cls = getattr(keras.optimizers, "legacy", keras.optimizers).Adam
    if loss_override is not None:
        loss = loss_override
    else:
        if y_train.ndim == 1 and np.issubdtype(y_train.dtype, np.integer):
            if int(np.max(y_train)) <= 1:
                loss = "binary_crossentropy"
            else:
                loss = "sparse_categorical_crossentropy"
        else:
            loss = "categorical_crossentropy"
    model.compile(
        optimizer=adam_cls(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(3, patience // 3),
            min_lr=1e-6,
        ),
    ]
    model.fit(
        x=[x_train_ecg, x_train_rr],
        y=y_train,
        validation_data=([x_val_ecg, x_val_rr], y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=verbose_fit,
    )


def make_gate_loss(args: argparse.Namespace):
    eps = tf.keras.backend.epsilon()
    alpha = float(args.gate_alpha_pos)
    alpha = min(max(alpha, 0.0), 1.0)

    if args.gate_loss_type == "bce":
        return "binary_crossentropy"

    if args.gate_loss_type == "focal":
        gamma = float(args.gate_focal_gamma)

        def focal_loss(y_true, y_pred):
            y_true_f = tf.cast(y_true, tf.float32)
            y_pred_f = tf.clip_by_value(tf.cast(y_pred, tf.float32), eps, 1.0 - eps)
            p_t = y_true_f * y_pred_f + (1.0 - y_true_f) * (1.0 - y_pred_f)
            alpha_t = y_true_f * alpha + (1.0 - y_true_f) * (1.0 - alpha)
            ce = -(
                y_true_f * tf.math.log(y_pred_f)
                + (1.0 - y_true_f) * tf.math.log(1.0 - y_pred_f)
            )
            loss = alpha_t * tf.pow(1.0 - p_t, gamma) * ce
            return tf.reduce_mean(loss)

        return focal_loss

    if args.gate_loss_type == "asymmetric":
        gamma_pos = float(args.gate_asym_gamma_pos)
        gamma_neg = float(args.gate_asym_gamma_neg)
        clip = float(args.gate_asym_clip)

        def asym_loss(y_true, y_pred):
            y_true_f = tf.cast(y_true, tf.float32)
            y_pred_f = tf.clip_by_value(tf.cast(y_pred, tf.float32), eps, 1.0 - eps)
            p_pos = y_pred_f
            p_neg = 1.0 - y_pred_f
            if clip > 0.0:
                p_neg = tf.clip_by_value(p_neg + clip, 0.0, 1.0)
            pos_loss = -alpha * y_true_f * tf.pow(1.0 - p_pos, gamma_pos) * tf.math.log(
                p_pos
            )
            neg_loss = -(1.0 - alpha) * (1.0 - y_true_f) * tf.pow(
                1.0 - p_neg, gamma_neg
            ) * tf.math.log(p_neg)
            return tf.reduce_mean(pos_loss + neg_loss)

        return asym_loss

    raise ValueError(f"Unsupported gate_loss_type={args.gate_loss_type}")


def apply_temporal_majority(y_pred: np.ndarray, sveb_idx: int = 1) -> np.ndarray:
    out = y_pred.copy()
    if len(out) < 3:
        return out
    for i in range(1, len(out) - 1):
        window = out[i - 1 : i + 2]
        count = int(np.sum(window == sveb_idx))
        if out[i] == sveb_idx and count < 2:
            # Drop isolated SVEB spike to nearest non-SVEB class.
            non = [x for x in window if x != sveb_idx]
            out[i] = non[0] if non else 0
    return out


def cascade_predict(
    base_probs: np.ndarray,
    gate_probs: np.ndarray,
    base_thr: float,
    gate_thr: float,
    sveb_margin: float,
    temporal_majority: bool,
) -> np.ndarray:
    y_argmax = np.argmax(base_probs, axis=1).astype(np.int32)
    p_sveb = base_probs[:, 1]
    p_non = base_probs.copy()
    p_non[:, 1] = -np.inf
    best_non = np.argmax(p_non, axis=1).astype(np.int32)
    best_non_prob = p_non[np.arange(len(p_non)), best_non]

    sveb_ok = (
        (y_argmax == 1)
        & (p_sveb >= base_thr)
        & ((p_sveb - best_non_prob) >= sveb_margin)
        & (gate_probs >= gate_thr)
    )
    y = y_argmax.copy()
    demote = (y_argmax == 1) & (~sveb_ok)
    y[demote] = best_non[demote]
    if temporal_majority:
        y = apply_temporal_majority(y, sveb_idx=1)
    return y


def sveb_score_with_objective(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    objective: str,
    records: np.ndarray | None = None,
) -> tuple[float, float, float]:
    if objective == "pooled" or records is None:
        sv = _metrics(y_true, y_pred, 3)["per_class"]["SVEB"]
        return (
            float(sv["precision"]),
            float(sv["recall_sensitivity"]),
            float(sv["f1"]),
        )

    rec = records.astype("<U16")
    vals: list[tuple[float, float, float]] = []
    for rid in np.unique(rec):
        idx = rec == rid
        if not np.any(y_true[idx] == 1):
            continue
        sv = _metrics(y_true[idx], y_pred[idx], 3)["per_class"]["SVEB"]
        vals.append(
            (
                float(sv["precision"]),
                float(sv["recall_sensitivity"]),
                float(sv["f1"]),
            )
        )
    if not vals:
        sv = _metrics(y_true, y_pred, 3)["per_class"]["SVEB"]
        return (
            float(sv["precision"]),
            float(sv["recall_sensitivity"]),
            float(sv["f1"]),
        )
    arr = np.asarray(vals, dtype=np.float32)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())


def tune_precision_constrained(
    y_val: np.ndarray,
    base_probs_val: np.ndarray,
    gate_probs_val: np.ndarray,
    base_thrs: list[float],
    gate_thrs: list[float],
    margins: list[float],
    target_precision: float,
    min_recall: float,
    temporal_majority: bool,
    objective: str = "pooled",
    records_val: np.ndarray | None = None,
    feasible_priority: str = "recall_first",
) -> dict[str, float]:
    best = {
        "base_thr": 0.5,
        "gate_thr": 0.5,
        "sveb_margin": 0.0,
        "precision": -1.0,
        "recall": -1.0,
        "f1": -1.0,
    }
    candidates = []
    for bt in base_thrs:
        for gt in gate_thrs:
            for mg in margins:
                pred = cascade_predict(
                    base_probs=base_probs_val,
                    gate_probs=gate_probs_val,
                    base_thr=bt,
                    gate_thr=gt,
                    sveb_margin=mg,
                    temporal_majority=temporal_majority,
                )
                p, r, f = sveb_score_with_objective(
                    y_true=y_val,
                    y_pred=pred,
                    objective=objective,
                    records=records_val,
                )
                candidates.append((bt, gt, mg, p, r, f))

    feasible = [
        c for c in candidates if c[3] >= target_precision and c[4] >= min_recall
    ]
    if feasible:
        if feasible_priority == "precision_first":
            sort_key = lambda x: (x[3], x[5], x[4])
        elif feasible_priority == "f1_first":
            sort_key = lambda x: (x[5], x[3], x[4])
        else:
            # default: maximize recall first under precision target.
            sort_key = lambda x: (x[4], x[5], x[3])
        bt, gt, mg, p, r, f = sorted(feasible, key=sort_key, reverse=True)[0]
        best = {
            "base_thr": float(bt),
            "gate_thr": float(gt),
            "sveb_margin": float(mg),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
        }
        return best

    # If precision target is unattainable, maximize precision then recall/f1.
    bt, gt, mg, p, r, f = sorted(
        candidates, key=lambda x: (x[3], x[4], x[5]), reverse=True
    )[0]
    best = {
        "base_thr": float(bt),
        "gate_thr": float(gt),
        "sveb_margin": float(mg),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
    }
    return best


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    tf.get_logger().setLevel("ERROR")

    mitdb_root = args.physionet_root / "mitdb"
    if not mitdb_root.exists():
        raise FileNotFoundError(f"MIT-BIH missing at {mitdb_root}")

    cache_path = args.cache_dir / f"mitdb_beats_fs{args.target_fs}_len{args.segment_len}.npz"
    raw = build_or_load_raw_cache(
        mitdb_root=mitdb_root,
        cache_path=cache_path,
        target_fs=args.target_fs,
        segment_len=args.segment_len,
        force_rebuild=False,
    )
    data = build_variant_dataset(raw, num_classes=3)
    masks = split_masks_with_strategy(
        records=data["record"],
        strategy=args.val_strategy,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )

    x_ecg = data["derivative"][..., None].astype(np.float32)
    x_rr = data["rr"][..., None].astype(np.float32)
    y = data["y"].astype(np.int32)

    train_mask = masks["train"]
    val_mask = masks["val"]
    test_mask = masks["test"]
    ds1_mask = masks["ds1"]

    x_train, x_val, x_test = x_ecg[train_mask], x_ecg[val_mask], x_ecg[test_mask]
    rr_train, rr_val, rr_test = x_rr[train_mask], x_rr[val_mask], x_rr[test_mask]
    y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]
    rec_val = data["record"][val_mask]

    load_base = args.load_base_model is not None
    load_gate = args.load_gate_model is not None
    if load_base != load_gate:
        raise ValueError("Use both --load_base_model and --load_gate_model together.")

    hard_neg = np.asarray([], dtype=np.int64)

    if load_base and load_gate:
        base = keras.models.load_model(args.load_base_model, compile=False)
        gate_h = keras.models.load_model(args.load_gate_model, compile=False)
    else:
        # Stage A: base model (variant 1 architecture/setting).
        variant = VARIANTS[1]
        tmpl_sig, tmpl_der, tmpl_keys = compute_mf_templates(
            x_signal=data["signal"],
            x_derivative=data["derivative"],
            symbols=data["symbol"],
            ds1_mask=ds1_mask,
            num_classes=3,
            kernel_size=variant.kernel_size,
        )
        base = build_model(variant, n_filters=len(tmpl_keys))
        # Variant 1 uses default init; keep as-is.
        cw = compute_class_weight(y_train, 3)
        cw = {k: float(v) * float(args.base_class_weight_scale) for k, v in cw.items()}
        compile_and_fit(
            model=base,
            x_train_ecg=x_train,
            x_train_rr=rr_train,
            y_train=y_train,
            x_val_ecg=x_val,
            x_val_rr=rr_val,
            y_val=y_val,
            epochs=args.epochs_base,
            batch_size=args.batch_size,
            patience=args.patience,
            class_weight=cw,
            verbose_fit=args.verbose_fit,
        )

        # Stage B: binary gate (SVEB vs non-SVEB).
        y_train_bin = (y_train == 1).astype(np.int32)
        y_val_bin = (y_val == 1).astype(np.int32)

        gate_loss = make_gate_loss(args)

        gate = build_sveb_gate_model()
        n_pos = int(np.sum(y_train_bin == 1))
        n_neg = int(np.sum(y_train_bin == 0))
        n_total = len(y_train_bin)
        gate_cw = None
        if n_pos > 0 and n_neg > 0:
            gate_cw = {
                0: float(n_total / (2.0 * n_neg)),
                1: float(n_total / (2.0 * n_pos)),
            }
        compile_and_fit(
            model=gate,
            x_train_ecg=x_train,
            x_train_rr=rr_train,
            y_train=y_train_bin,
            x_val_ecg=x_val,
            x_val_rr=rr_val,
            y_val=y_val_bin,
            epochs=args.epochs_gate,
            batch_size=args.batch_size,
            patience=max(10, args.patience // 2),
            class_weight=gate_cw,
            loss_override=gate_loss,
            verbose_fit=args.verbose_fit,
        )

        # Hard-negative mining from training split.
        gate_train_prob = gate.predict([x_train, rr_train], verbose=0).reshape(-1)
        neg_idx = np.where(y_train_bin == 0)[0]
        hard_neg = neg_idx[gate_train_prob[neg_idx] >= float(args.hard_negative_threshold)]
        if hard_neg.size > 0 and args.hard_negative_multiplier > 0:
            dup_neg = np.repeat(hard_neg, int(args.hard_negative_multiplier))
            all_idx = np.concatenate([np.arange(len(y_train_bin)), dup_neg], axis=0)
            x_train_h = x_train[all_idx]
            rr_train_h = rr_train[all_idx]
            y_train_h = y_train_bin[all_idx]
        else:
            x_train_h, rr_train_h, y_train_h = x_train, rr_train, y_train_bin

        gate_h = build_sveb_gate_model()
        # Recompute class weights after augmentation.
        n_pos_h = int(np.sum(y_train_h == 1))
        n_neg_h = int(np.sum(y_train_h == 0))
        n_total_h = len(y_train_h)
        gate_cw_h = None
        if n_pos_h > 0 and n_neg_h > 0:
            gate_cw_h = {
                0: float(n_total_h / (2.0 * n_neg_h)),
                1: float(n_total_h / (2.0 * n_pos_h)),
            }
        compile_and_fit(
            model=gate_h,
            x_train_ecg=x_train_h,
            x_train_rr=rr_train_h,
            y_train=y_train_h,
            x_val_ecg=x_val,
            x_val_rr=rr_val,
            y_val=y_val_bin,
            epochs=args.epochs_gate,
            batch_size=args.batch_size,
            patience=max(10, args.patience // 2),
            class_weight=gate_cw_h,
            loss_override=gate_loss,
            verbose_fit=args.verbose_fit,
        )

    base_probs_train = base.predict([x_train, rr_train], verbose=0)
    base_probs_val = base.predict([x_val, rr_val], verbose=0)
    base_probs_test = base.predict([x_test, rr_test], verbose=0)
    base_pred_test = np.argmax(base_probs_test, axis=1).astype(np.int32)
    base_test_metrics = _metrics(y_test, base_pred_test, 3)

    gate_probs_val = gate_h.predict([x_val, rr_val], verbose=0).reshape(-1)
    gate_probs_test = gate_h.predict([x_test, rr_test], verbose=0).reshape(-1)

    base_thrs = parse_float_list(args.base_sveb_thresholds)
    gate_thrs = parse_float_list(args.gate_thresholds)
    margins = parse_float_list(args.sveb_margin_thresholds)

    tuned = tune_precision_constrained(
        y_val=y_val,
        base_probs_val=base_probs_val,
        gate_probs_val=gate_probs_val,
        base_thrs=base_thrs,
        gate_thrs=gate_thrs,
        margins=margins,
        target_precision=float(args.target_sveb_precision),
        min_recall=float(args.min_sveb_recall),
        temporal_majority=args.temporal_majority,
        objective=args.threshold_objective,
        records_val=rec_val,
        feasible_priority=args.feasible_priority,
    )

    tuned_pred_test = cascade_predict(
        base_probs=base_probs_test,
        gate_probs=gate_probs_test,
        base_thr=float(tuned["base_thr"]),
        gate_thr=float(tuned["gate_thr"]),
        sveb_margin=float(tuned["sveb_margin"]),
        temporal_majority=args.temporal_majority,
    )
    tuned_test_metrics = _metrics(y_test, tuned_pred_test, 3)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "dataset_counts": {
            "train": int(np.sum(train_mask)),
            "val": int(np.sum(val_mask)),
            "test": int(np.sum(test_mask)),
            "hard_negative_count": int(hard_neg.size),
        },
        "threshold_objective": args.threshold_objective,
        "feasible_priority": args.feasible_priority,
        "base_test_metrics": base_test_metrics,
        "tuned_params": tuned,
        "tuned_test_metrics": tuned_test_metrics,
    }

    if args.save_models:
        base_path = args.output_dir / "base_model.keras"
        gate_path = args.output_dir / "gate_model.keras"
        base.save(base_path)
        gate_h.save(gate_path)
        report["artifacts"] = {
            "base_model": str(base_path),
            "gate_model": str(gate_path),
        }

    out_json = args.output_dir / "report_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=json_default)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
