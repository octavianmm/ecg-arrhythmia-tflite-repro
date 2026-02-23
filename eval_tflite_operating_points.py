#!/usr/bin/env python3
"""Evaluate exported TFLite operating points on MIT-BIH DS2 test split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

# Ensure workspace root is importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro_sensors_23_01365.mfcnn_repro import (
    _metrics,
    build_or_load_raw_cache,
    build_variant_dataset,
    split_masks_with_strategy,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project_root",
        type=Path,
        default=Path("/Users/octavian/work/ENFIELD/repro_sensors_23_01365"),
    )
    p.add_argument(
        "--artifacts_root",
        type=Path,
        default=Path("/Users/octavian/work/ENFIELD/repro_sensors_23_01365/artifacts/tflite"),
    )
    p.add_argument(
        "--profiles",
        type=str,
        default="locked_balanced,locked_high_precision,opt_push2_balanced",
    )
    p.add_argument(
        "--quantizations",
        type=str,
        default="float32,float16,int8",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--val_strategy",
        type=str,
        default="random_records",
        choices=["paper_cutoff", "random_records"],
    )
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--target_fs", type=int, default=128)
    p.add_argument("--segment_len", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument(
        "--output_json",
        type=Path,
        default=Path("/Users/octavian/work/ENFIELD/repro_sensors_23_01365/artifacts/tflite/eval_tflite_metrics.json"),
    )
    p.add_argument(
        "--output_csv",
        type=Path,
        default=Path("/Users/octavian/work/ENFIELD/repro_sensors_23_01365/artifacts/tflite/eval_tflite_metrics.csv"),
    )
    return p.parse_args()


def load_test_split(
    project_root: Path,
    target_fs: int,
    segment_len: int,
    val_strategy: str,
    seed: int,
    val_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mitdb_root = project_root / "data/physionet/mitdb"
    if not mitdb_root.exists():
        raise FileNotFoundError(f"MIT-BIH missing at {mitdb_root}")

    cache_path = project_root / "data/cache" / f"mitdb_beats_fs{target_fs}_len{segment_len}.npz"
    raw = build_or_load_raw_cache(
        mitdb_root=mitdb_root,
        cache_path=cache_path,
        target_fs=target_fs,
        segment_len=segment_len,
        force_rebuild=False,
    )
    data = build_variant_dataset(raw, num_classes=3)
    masks = split_masks_with_strategy(
        records=data["record"],
        strategy=val_strategy,
        seed=seed,
        val_fraction=val_fraction,
    )
    test_mask = masks["test"]
    x_ecg = data["derivative"][..., None].astype(np.float32)[test_mask]
    x_rr = data["rr"][..., None].astype(np.float32)[test_mask]
    y = data["y"].astype(np.int32)[test_mask]
    return x_ecg, x_rr, y


def apply_temporal_majority(y_pred: np.ndarray, sveb_idx: int = 1) -> np.ndarray:
    out = y_pred.copy()
    if len(out) < 3:
        return out
    for i in range(1, len(out) - 1):
        window = out[i - 1 : i + 2]
        count = int(np.sum(window == sveb_idx))
        if out[i] == sveb_idx and count < 2:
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


def _pick_source_tensor(
    detail: dict[str, Any],
    ecg_batch: np.ndarray,
    rr_batch: np.ndarray,
) -> np.ndarray:
    name = str(detail["name"]).lower()
    shape = np.asarray(detail["shape"], dtype=np.int32)
    if "ecg" in name:
        return ecg_batch
    if "rr" in name:
        return rr_batch
    if len(shape) >= 2 and int(shape[1]) == 64:
        return ecg_batch
    if len(shape) >= 2 and int(shape[1]) == 4:
        return rr_batch
    raise ValueError(f"Unable to map input tensor by name/shape: {detail['name']} {shape.tolist()}")


def _quantize_if_needed(x: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    dtype = detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail.get("quantization", (0.0, 0))
        scale = float(scale)
        zero_point = int(zero_point)
        if scale <= 0.0:
            raise ValueError(f"Invalid quantization scale for input {detail['name']}: {scale}")
        q = np.round(x / scale + zero_point)
        info = np.iinfo(dtype)
        return np.clip(q, info.min, info.max).astype(dtype)
    return x.astype(dtype)


def _dequantize_if_needed(y: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    dtype = detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail.get("quantization", (0.0, 0))
        scale = float(scale)
        zero_point = int(zero_point)
        if scale > 0.0:
            return (y.astype(np.float32) - zero_point) * scale
    return y.astype(np.float32)


def _resize_inputs(interpreter: tf.lite.Interpreter, batch_size: int) -> None:
    for d in interpreter.get_input_details():
        shape = np.asarray(d["shape"], dtype=np.int32).copy()
        shape[0] = int(batch_size)
        interpreter.resize_tensor_input(d["index"], shape, strict=False)
    interpreter.allocate_tensors()


def run_tflite_model(
    model_path: Path,
    x_ecg: np.ndarray,
    x_rr: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
    n = len(x_ecg)
    if n == 0:
        raise ValueError("Empty inference dataset.")

    cur_bs = min(max(1, int(batch_size)), n)
    _resize_inputs(interpreter, cur_bs)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    out_detail = output_details[0]

    outs: list[np.ndarray] = []
    i = 0
    while i < n:
        bs = min(cur_bs, n - i)
        if bs != cur_bs:
            _resize_inputs(interpreter, bs)
            cur_bs = bs
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            out_detail = output_details[0]

        ecg_b = x_ecg[i : i + bs]
        rr_b = x_rr[i : i + bs]
        for d in input_details:
            source = _pick_source_tensor(d, ecg_b, rr_b)
            tensor = _quantize_if_needed(source, d)
            interpreter.set_tensor(d["index"], tensor)
        interpreter.invoke()
        y = interpreter.get_tensor(out_detail["index"])
        y = _dequantize_if_needed(y, out_detail)
        outs.append(y[:bs])
        i += bs

    elapsed = time.perf_counter() - t0
    return np.concatenate(outs, axis=0), elapsed


def load_temporal_majority_from_report(report_path: Path) -> bool:
    if not report_path.exists():
        return False
    with report_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    args = data.get("args", {})
    return bool(args.get("temporal_majority", False))


def evaluate_profile_quant(
    profile_dir: Path,
    quantization: str,
    x_ecg: np.ndarray,
    x_rr: np.ndarray,
    y_true: np.ndarray,
    batch_size: int,
) -> dict[str, Any]:
    op_path = profile_dir / f"operating_point.{quantization}.json"
    if not op_path.exists():
        raise FileNotFoundError(f"Missing operating point config: {op_path}")
    with op_path.open("r", encoding="utf-8") as f:
        op = json.load(f)

    base_model_path = Path(op["artifacts"]["base_tflite"])
    gate_model_path = Path(op["artifacts"]["gate_tflite"])
    if not base_model_path.exists() or not gate_model_path.exists():
        raise FileNotFoundError(
            f"Missing TFLite artifact(s) for profile={op.get('profile')} quant={quantization}"
        )

    base_probs, base_sec = run_tflite_model(base_model_path, x_ecg, x_rr, batch_size=batch_size)
    gate_probs, gate_sec = run_tflite_model(gate_model_path, x_ecg, x_rr, batch_size=batch_size)
    gate_probs = gate_probs.reshape(-1)

    th = op["cascade_thresholds"]
    temporal = load_temporal_majority_from_report(Path(op["source"]["threshold_report"]))
    pred = cascade_predict(
        base_probs=base_probs,
        gate_probs=gate_probs,
        base_thr=float(th["base_thr"]),
        gate_thr=float(th["gate_thr"]),
        sveb_margin=float(th["sveb_margin"]),
        temporal_majority=temporal,
    )
    metrics = _metrics(y_true, pred, 3)

    ref = op.get("test_metrics", {})
    ref_sveb = ref.get("per_class", {}).get("SVEB", {})
    cur_sveb = metrics["per_class"]["SVEB"]
    delta = {
        "acc": float(metrics["accuracy"]) - float(ref.get("accuracy", 0.0)),
        "macro_f1": float(metrics["macro_f1"]) - float(ref.get("macro_f1", 0.0)),
        "sveb_precision": float(cur_sveb["precision"]) - float(ref_sveb.get("precision", 0.0)),
        "sveb_recall": float(cur_sveb["recall_sensitivity"]) - float(
            ref_sveb.get("recall_sensitivity", 0.0)
        ),
        "sveb_f1": float(cur_sveb["f1"]) - float(ref_sveb.get("f1", 0.0)),
    }

    return {
        "profile": op.get("profile", profile_dir.name),
        "quantization": quantization,
        "temporal_majority": temporal,
        "metrics": metrics,
        "reference_metrics": ref,
        "delta_vs_reference": delta,
        "timing_sec": {
            "base_model": base_sec,
            "gate_model": gate_sec,
            "total": base_sec + gate_sec,
        },
        "paths": {
            "operating_point": str(op_path),
            "base_tflite": str(base_model_path),
            "gate_tflite": str(gate_model_path),
        },
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "profile",
        "quantization",
        "accuracy",
        "macro_f1",
        "sveb_precision",
        "sveb_recall",
        "sveb_f1",
        "delta_acc",
        "delta_macro_f1",
        "delta_sveb_precision",
        "delta_sveb_recall",
        "delta_sveb_f1",
        "time_total_sec",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            m = r["metrics"]
            sv = m["per_class"]["SVEB"]
            d = r["delta_vs_reference"]
            w.writerow(
                {
                    "profile": r["profile"],
                    "quantization": r["quantization"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "sveb_precision": sv["precision"],
                    "sveb_recall": sv["recall_sensitivity"],
                    "sveb_f1": sv["f1"],
                    "delta_acc": d["acc"],
                    "delta_macro_f1": d["macro_f1"],
                    "delta_sveb_precision": d["sveb_precision"],
                    "delta_sveb_recall": d["sveb_recall"],
                    "delta_sveb_f1": d["sveb_f1"],
                    "time_total_sec": r["timing_sec"]["total"],
                }
            )


def main() -> None:
    args = parse_args()
    profiles = [x.strip() for x in args.profiles.split(",") if x.strip()]
    quantizations = [x.strip() for x in args.quantizations.split(",") if x.strip()]
    if not profiles or not quantizations:
        raise ValueError("profiles and quantizations cannot be empty.")

    x_ecg, x_rr, y = load_test_split(
        project_root=args.project_root,
        target_fs=args.target_fs,
        segment_len=args.segment_len,
        val_strategy=args.val_strategy,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )

    results: list[dict[str, Any]] = []
    for profile in profiles:
        profile_dir = args.artifacts_root / profile
        if not profile_dir.exists():
            print(f"Skipping missing profile dir: {profile_dir}")
            continue
        for q in quantizations:
            op_path = profile_dir / f"operating_point.{q}.json"
            if not op_path.exists():
                print(f"Skipping missing config: {op_path}")
                continue
            print(f"Evaluating profile={profile} quant={q} ...")
            res = evaluate_profile_quant(
                profile_dir=profile_dir,
                quantization=q,
                x_ecg=x_ecg,
                x_rr=x_rr,
                y_true=y,
                batch_size=int(args.batch_size),
            )
            results.append(res)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)
    write_csv(results, args.output_csv)

    print(f"Wrote JSON: {args.output_json}")
    print(f"Wrote CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
