#!/usr/bin/env python3
"""Reproduce the matched-filter CNN MIT-BIH experiments from Sensors 2023, 23(3), 1365.

This script focuses on the paper's inter-patient MIT-BIH setup (DS1/DS2) and supports
Table-4-like model variants.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
import wfdb
from scipy.signal import resample_poly
from sklearn.metrics import precision_recall_fscore_support
from tensorflow import keras
from tensorflow.keras import layers


DS1_RECORDS = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "122",
    "124",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "220",
    "223",
    "230",
]

DS2_RECORDS = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]

N_SYMBOLS = {"N", "L", "R", "e", "j"}
SVEB_SYMBOLS = {"A", "a", "J", "S"}
VEB_SYMBOLS = {"V", "E"}
F_SYMBOLS = {"F"}
Q_SYMBOLS = {"/", "f", "Q"}
ALL_SYMBOLS = N_SYMBOLS | SVEB_SYMBOLS | VEB_SYMBOLS | F_SYMBOLS | Q_SYMBOLS


@dataclass(frozen=True)
class VariantConfig:
    variant_id: int
    num_classes: int
    conv_init: str  # "default" or "mf"
    conv_trainable: bool
    kernel_size: int
    input_feature: str  # "signal", "derivative", "both"
    use_class_weight: bool


VARIANTS: dict[int, VariantConfig] = {
    1: VariantConfig(1, 3, "default", True, 64, "derivative", True),
    2: VariantConfig(2, 3, "mf", True, 32, "derivative", True),
    3: VariantConfig(3, 3, "mf", False, 32, "derivative", True),
    4: VariantConfig(4, 3, "default", True, 32, "both", True),
    5: VariantConfig(5, 3, "mf", True, 32, "signal", True),
    6: VariantConfig(6, 3, "mf", True, 32, "derivative", False),
    7: VariantConfig(7, 3, "mf", True, 64, "derivative", False),
    8: VariantConfig(8, 4, "mf", True, 32, "derivative", False),
    9: VariantConfig(9, 5, "mf", True, 32, "derivative", False),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--physionet_root",
        type=Path,
        default=Path("repro_sensors_23_01365/data/physionet"),
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("repro_sensors_23_01365/runs/main"),
    )
    p.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("repro_sensors_23_01365/data/cache"),
    )
    p.add_argument("--target_fs", type=int, default=128)
    p.add_argument("--segment_len", type=int, default=64)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--val_strategy",
        type=str,
        default="paper_cutoff",
        choices=["paper_cutoff", "random_records"],
        help=(
            "Validation split strategy inside DS1: "
            "'paper_cutoff' uses record<200 train and >=200 val; "
            "'random_records' uses random DS1 record split."
        ),
    )
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument(
        "--variants",
        type=str,
        default="6",
        help="Comma-separated variant ids from 1..9.",
    )
    p.add_argument(
        "--force_rebuild_cache",
        action="store_true",
        help="Rebuild cached beat tensors from raw MIT-BIH.",
    )
    p.add_argument(
        "--save_models",
        action="store_true",
        help="Store best model checkpoints for each run.",
    )
    p.add_argument(
        "--train_resample",
        type=str,
        default="none",
        choices=["none", "oversample_equal"],
        help="Optional class-balancing strategy applied on training split only.",
    )
    p.add_argument(
        "--class_weight_scale",
        type=float,
        default=1.0,
        help="Scale factor applied to computed class weights.",
    )
    p.add_argument(
        "--tune_sveb_precision",
        action="store_true",
        help="Tune SVEB decision threshold/margin on validation to maximize SVEB precision.",
    )
    p.add_argument(
        "--sveb_threshold_candidates",
        type=str,
        default="0.30,0.40,0.50,0.60,0.70,0.80,0.90,0.95",
        help="Comma-separated SVEB probability thresholds to search.",
    )
    p.add_argument(
        "--sveb_margin_candidates",
        type=str,
        default="0.00,0.02,0.05,0.10",
        help="Comma-separated SVEB-vs-nonSVEB margin thresholds to search.",
    )
    p.add_argument(
        "--sveb_min_recall",
        type=float,
        default=0.0,
        help="Minimum SVEB recall required when selecting threshold/margin.",
    )
    p.add_argument("--verbose_fit", type=int, default=2)
    return p.parse_args()


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def class_names(num_classes: int) -> list[str]:
    if num_classes == 3:
        return ["N", "SVEB", "VEB"]
    if num_classes == 4:
        return ["N", "SVEB", "VEB", "F"]
    if num_classes == 5:
        return ["N", "SVEB", "VEB", "F", "Q"]
    raise ValueError(f"Unsupported num_classes={num_classes}")


def map_symbol_to_label(symbol: str, num_classes: int) -> int | None:
    if symbol in N_SYMBOLS:
        return 0
    if symbol in SVEB_SYMBOLS:
        return 1
    if symbol in VEB_SYMBOLS:
        return 2
    if num_classes >= 4 and symbol in F_SYMBOLS:
        return 3
    if num_classes >= 5 and symbol in Q_SYMBOLS:
        return 4
    return None


def template_keys(num_classes: int) -> list[str]:
    keys = ["N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E"]
    if num_classes >= 4:
        keys.append("F")
    if num_classes >= 5:
        keys.append("Q")
    return keys


def symbol_to_template_key(symbol: str, num_classes: int) -> str | None:
    if symbol in N_SYMBOLS | SVEB_SYMBOLS | VEB_SYMBOLS | F_SYMBOLS:
        if symbol == "F" and num_classes < 4:
            return None
        return symbol
    if symbol in Q_SYMBOLS and num_classes >= 5:
        return "Q"
    return None


def _extract_segment(x: np.ndarray, center: int, segment_len: int) -> np.ndarray:
    half = segment_len // 2
    start = center - half
    end = start + segment_len
    if start >= 0 and end <= len(x):
        return x[start:end].astype(np.float32)
    out = np.zeros((segment_len,), dtype=np.float32)
    src_start = max(0, start)
    src_end = min(len(x), end)
    dst_start = src_start - start
    dst_end = dst_start + (src_end - src_start)
    if src_end > src_start:
        out[dst_start:dst_end] = x[src_start:src_end]
    return out


def _pick_lead_index(sig_names: list[str]) -> int:
    names_upper = [s.upper() for s in sig_names]
    for target in ("MLII", "II"):
        if target in names_upper:
            return names_upper.index(target)
    return 0


def extract_beats_from_record(
    mitdb_root: Path,
    record_id: str,
    target_fs: int,
    segment_len: int,
) -> dict[str, np.ndarray]:
    rec = wfdb.rdrecord(str(mitdb_root / record_id))
    ann = wfdb.rdann(str(mitdb_root / record_id), "atr")

    lead_idx = _pick_lead_index(rec.sig_name)
    ecg = rec.p_signal[:, lead_idx].astype(np.float32)
    fs = float(rec.fs)
    if fs <= 0:
        raise ValueError(f"Invalid fs={fs} for record {record_id}")

    if int(round(fs)) != target_fs:
        ecg_rs = resample_poly(ecg, up=target_fs, down=int(round(fs))).astype(np.float32)
    else:
        ecg_rs = ecg

    ann_samples = ann.sample.astype(np.int64)
    ann_symbols = np.asarray(ann.symbol, dtype="<U3")
    ann_rs = np.rint(ann_samples.astype(np.float64) * (target_fs / fs)).astype(np.int64)

    valid_idx = np.asarray(
        [i for i, s in enumerate(ann_symbols) if str(s) in ALL_SYMBOLS], dtype=np.int64
    )
    if valid_idx.size < 3:
        return {
            "signal": np.zeros((0, segment_len), dtype=np.float32),
            "derivative": np.zeros((0, segment_len), dtype=np.float32),
            "rr": np.zeros((0, 4), dtype=np.float32),
            "symbol": np.asarray([], dtype="<U3"),
            "record": np.asarray([], dtype="<U3"),
        }

    # RR intervals computed only between beat annotations.
    rr_beats = np.diff(ann_samples[valid_idx].astype(np.float64)) / fs

    segs = []
    ders = []
    rr_feats = []
    symbols = []
    records = []
    for j in range(1, len(valid_idx) - 1):
        i = int(valid_idx[j])
        i_prev = int(valid_idx[j - 1])
        i_next = int(valid_idx[j + 1])
        symbol = str(ann_symbols[i])

        center = int(ann_rs[i])
        seg = _extract_segment(ecg_rs, center=center, segment_len=segment_len)
        der = np.diff(seg, prepend=seg[0]).astype(np.float32)

        pre_rr = float((ann_samples[i] - ann_samples[i_prev]) / fs)
        post_rr = float((ann_samples[i_next] - ann_samples[i]) / fs)

        # Use only past beat RR intervals for local/global means.
        # For beat index j, rr_beats[j-1] is the current pre-RR.
        local_rr = rr_beats[max(0, j - 80) : j]
        global_rr = rr_beats[max(0, j - 400) : j]
        if local_rr.size == 0:
            local_rr = np.asarray([pre_rr], dtype=np.float64)
        if global_rr.size == 0:
            global_rr = np.asarray([pre_rr], dtype=np.float64)

        local_mean = float(np.mean(local_rr))
        global_mean = float(np.mean(global_rr))
        local_mean = local_mean if abs(local_mean) > 1e-8 else 1.0
        global_mean = global_mean if abs(global_mean) > 1e-8 else 1.0

        rr_feat = np.asarray(
            [
                pre_rr / local_mean,
                post_rr / local_mean,
                pre_rr / global_mean,
                post_rr / global_mean,
            ],
            dtype=np.float32,
        )

        segs.append(seg)
        ders.append(der)
        rr_feats.append(rr_feat)
        symbols.append(symbol)
        records.append(record_id)

    return {
        "signal": np.asarray(segs, dtype=np.float32),
        "derivative": np.asarray(ders, dtype=np.float32),
        "rr": np.asarray(rr_feats, dtype=np.float32),
        "symbol": np.asarray(symbols, dtype="<U3"),
        "record": np.asarray(records, dtype="<U3"),
    }


def build_or_load_raw_cache(
    mitdb_root: Path,
    cache_path: Path,
    target_fs: int,
    segment_len: int,
    force_rebuild: bool,
) -> dict[str, np.ndarray]:
    if cache_path.exists() and not force_rebuild:
        data = np.load(cache_path, allow_pickle=False)
        return {k: data[k] for k in data.files}

    records = sorted(set(DS1_RECORDS + DS2_RECORDS))
    merged: dict[str, list[np.ndarray]] = {
        "signal": [],
        "derivative": [],
        "rr": [],
        "symbol": [],
        "record": [],
    }
    for rid in records:
        out = extract_beats_from_record(
            mitdb_root=mitdb_root,
            record_id=rid,
            target_fs=target_fs,
            segment_len=segment_len,
        )
        for k, v in out.items():
            merged[k].append(v)
        print(f"[prep] {rid}: {len(out['symbol'])} beats")

    packed = {
        "signal": np.concatenate(merged["signal"], axis=0),
        "derivative": np.concatenate(merged["derivative"], axis=0),
        "rr": np.concatenate(merged["rr"], axis=0),
        "symbol": np.concatenate(merged["symbol"], axis=0),
        "record": np.concatenate(merged["record"], axis=0),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **packed)
    return packed


def build_variant_dataset(
    raw: dict[str, np.ndarray],
    num_classes: int,
) -> dict[str, np.ndarray]:
    symbols = raw["symbol"].astype("<U3")
    records = raw["record"].astype("<U3")
    labels = np.asarray([map_symbol_to_label(s, num_classes) for s in symbols], dtype=np.float32)
    keep = ~np.isnan(labels)
    y = labels[keep].astype(np.int32)

    out: dict[str, np.ndarray] = {
        "signal": raw["signal"][keep],
        "derivative": raw["derivative"][keep],
        "rr": raw["rr"][keep],
        "symbol": symbols[keep],
        "record": records[keep],
        "y": y,
    }
    return out


def split_masks(records: np.ndarray) -> dict[str, np.ndarray]:
    rec = records.astype("<U3")
    ds1 = np.isin(rec, np.asarray(DS1_RECORDS))
    ds2 = np.isin(rec, np.asarray(DS2_RECORDS))
    rec_num = np.asarray([int(x) for x in rec], dtype=np.int32)
    train = ds1 & (rec_num < 200)
    val = ds1 & (rec_num >= 200)
    test = ds2
    return {"ds1": ds1, "train": train, "val": val, "test": test}


def split_masks_with_strategy(
    records: np.ndarray,
    strategy: str,
    seed: int,
    val_fraction: float,
) -> dict[str, np.ndarray]:
    if strategy == "paper_cutoff":
        return split_masks(records)

    rec = records.astype("<U3")
    ds1 = np.isin(rec, np.asarray(DS1_RECORDS))
    ds2 = np.isin(rec, np.asarray(DS2_RECORDS))
    test = ds2

    unique_ds1 = np.unique(rec[ds1])
    if len(unique_ds1) == 0:
        raise RuntimeError("No DS1 records found for split.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_ds1))
    n_val = int(round(len(unique_ds1) * float(val_fraction)))
    n_val = max(1, min(n_val, len(unique_ds1) - 1))
    val_recs = set(unique_ds1[perm[:n_val]].tolist())
    val = ds1 & np.isin(rec, np.asarray(sorted(val_recs)))
    train = ds1 & (~val)
    return {"ds1": ds1, "train": train, "val": val, "test": test}


def _center_crop_template(x: np.ndarray, kernel_size: int) -> np.ndarray:
    if x.shape[0] == kernel_size:
        return x
    if kernel_size > x.shape[0]:
        raise ValueError(f"kernel_size={kernel_size} > template_len={x.shape[0]}")
    start = (x.shape[0] - kernel_size) // 2
    return x[start : start + kernel_size]


def compute_mf_templates(
    x_signal: np.ndarray,
    x_derivative: np.ndarray,
    symbols: np.ndarray,
    ds1_mask: np.ndarray,
    num_classes: int,
    kernel_size: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    keys = template_keys(num_classes)
    t_sig = []
    t_der = []
    for key in keys:
        if key == "Q":
            sel = ds1_mask & np.isin(symbols, np.asarray(sorted(Q_SYMBOLS)))
        else:
            sel = ds1_mask & (symbols == key)
        if not np.any(sel):
            raise RuntimeError(f"No beats found for template key '{key}' in DS1.")
        mean_sig = np.mean(x_signal[sel], axis=0).astype(np.float32)
        mean_der = np.mean(x_derivative[sel], axis=0).astype(np.float32)
        t_sig.append(_center_crop_template(mean_sig, kernel_size))
        t_der.append(_center_crop_template(mean_der, kernel_size))
    t_sig_arr = np.stack(t_sig, axis=1)
    t_der_arr = np.stack(t_der, axis=1)
    return t_sig_arr, t_der_arr, keys


def build_conv_init_weights(
    variant: VariantConfig,
    templates_signal: np.ndarray,
    templates_derivative: np.ndarray,
) -> np.ndarray:
    n_filters = templates_signal.shape[1]
    kernel_size = templates_signal.shape[0]
    if variant.input_feature == "both":
        w = np.zeros((kernel_size, 2, n_filters), dtype=np.float32)
        w[:, 0, :] = templates_signal
        w[:, 1, :] = templates_derivative
        return w
    w = np.zeros((kernel_size, 1, n_filters), dtype=np.float32)
    if variant.input_feature == "signal":
        w[:, 0, :] = templates_signal
    elif variant.input_feature == "derivative":
        w[:, 0, :] = templates_derivative
    else:
        raise ValueError(f"Unsupported input_feature={variant.input_feature}")
    return w


def build_model(variant: VariantConfig, n_filters: int) -> keras.Model:
    channels = 2 if variant.input_feature == "both" else 1
    ecg_in = keras.Input(shape=(64, channels), name="ecg_input")
    rr_in = keras.Input(shape=(4, 1), name="rr_input")

    conv = layers.Conv1D(
        filters=n_filters,
        kernel_size=variant.kernel_size,
        padding="same",
        trainable=variant.conv_trainable,
        name="conv1d_mf",
    )(ecg_in)
    x = layers.BatchNormalization(name="bn")(conv)
    x = layers.Activation("tanh", name="tanh")(x)
    x = layers.GlobalMaxPooling1D(name="gmp")(x)

    r = layers.Dense(32, activation="relu", name="rr_dense1")(rr_in)
    r = layers.Dense(16, activation="relu", name="rr_dense2")(r)
    r = layers.Dense(8, activation="relu", name="rr_dense3")(r)
    r = layers.Flatten(name="rr_flatten")(r)

    z = layers.Concatenate(name="concat")([x, r])
    out = layers.Dense(variant.num_classes, activation="softmax", name="out")(z)
    model = keras.Model(inputs=[ecg_in, rr_in], outputs=out, name=f"mfcnn_v{variant.variant_id}")
    return model


def compute_class_weight(y: np.ndarray, num_classes: int) -> dict[int, float]:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    total = float(np.sum(counts))
    weights: dict[int, float] = {}
    for i in range(num_classes):
        if counts[i] <= 0:
            weights[i] = 0.0
        else:
            weights[i] = total / (float(num_classes) * counts[i])
    return weights


def oversample_equal_class(
    x_ecg: np.ndarray,
    x_rr: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    idx_by_class = {int(c): np.where(y == c)[0] for c in classes}
    max_count = max(len(v) for v in idx_by_class.values())
    sampled_idx = []
    for c, idx in idx_by_class.items():
        if len(idx) == 0:
            continue
        take = rng.choice(idx, size=max_count, replace=True)
        sampled_idx.append(take)
    merged = np.concatenate(sampled_idx, axis=0)
    rng.shuffle(merged)
    return x_ecg[merged], x_rr[merged], y[merged]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, Any]:
    names = class_names(num_classes)
    acc = float(np.mean(y_true == y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    per_class = {}
    for i, name in enumerate(names):
        per_class[name] = {
            "precision": float(prec[i]),
            "recall_sensitivity": float(rec[i]),
            "f1": float(f1[i]),
        }
    return {
        "accuracy": acc,
        "macro_precision": float(np.mean(prec)),
        "macro_recall_sensitivity": float(np.mean(rec)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
    }


def _parse_float_list(s: str) -> list[float]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    if not out:
        raise ValueError("Expected at least one numeric candidate.")
    return out


def predict_with_sveb_gate(
    probs: np.ndarray,
    sveb_index: int,
    threshold: float,
    margin: float,
) -> np.ndarray:
    """Predict class with optional SVEB gating.

    SVEB is predicted only if:
    - p(SVEB) >= threshold
    - p(SVEB) - max(p(non-SVEB)) >= margin
    Otherwise choose the best non-SVEB class.
    """
    n = probs.shape[0]
    pred = np.argmax(probs, axis=1).astype(np.int32)
    p_sveb = probs[:, sveb_index]
    probs_non = probs.copy()
    probs_non[:, sveb_index] = -np.inf
    best_non = np.argmax(probs_non, axis=1).astype(np.int32)
    best_non_prob = probs_non[np.arange(n), best_non]
    sveb_ok = (p_sveb >= threshold) & ((p_sveb - best_non_prob) >= margin)
    pred[(pred == sveb_index) & (~sveb_ok)] = best_non[(pred == sveb_index) & (~sveb_ok)]
    # Also allow promoting non-SVEB to SVEB when gate is strongly satisfied.
    promote = (pred != sveb_index) & sveb_ok
    pred[promote] = sveb_index
    return pred


def tune_sveb_precision_on_validation(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    num_classes: int,
    threshold_candidates: list[float],
    margin_candidates: list[float],
    min_recall: float,
) -> dict[str, float]:
    if num_classes < 3:
        return {"threshold": 0.5, "margin": 0.0}
    sveb_idx = 1
    best = {
        "threshold": 0.5,
        "margin": 0.0,
        "precision": -1.0,
        "recall": -1.0,
        "f1": -1.0,
    }
    for th in threshold_candidates:
        for mg in margin_candidates:
            pred = predict_with_sveb_gate(
                probs=val_probs,
                sveb_index=sveb_idx,
                threshold=th,
                margin=mg,
            )
            m = _metrics(y_val, pred, num_classes)
            sv = m["per_class"]["SVEB"]
            p = float(sv["precision"])
            r = float(sv["recall_sensitivity"])
            f = float(sv["f1"])
            if r < min_recall:
                continue
            # Maximize precision, then F1, then recall.
            if (
                p > best["precision"]
                or (p == best["precision"] and f > best["f1"])
                or (p == best["precision"] and f == best["f1"] and r > best["recall"])
            ):
                best = {
                    "threshold": float(th),
                    "margin": float(mg),
                    "precision": p,
                    "recall": r,
                    "f1": f,
                }
    if best["precision"] < 0:
        # No candidate met recall floor; fallback to best precision irrespective of recall.
        for th in threshold_candidates:
            for mg in margin_candidates:
                pred = predict_with_sveb_gate(
                    probs=val_probs,
                    sveb_index=sveb_idx,
                    threshold=th,
                    margin=mg,
                )
                m = _metrics(y_val, pred, num_classes)
                sv = m["per_class"]["SVEB"]
                p = float(sv["precision"])
                r = float(sv["recall_sensitivity"])
                f = float(sv["f1"])
                if (
                    p > best["precision"]
                    or (p == best["precision"] and f > best["f1"])
                    or (p == best["precision"] and f == best["f1"] and r > best["recall"])
                ):
                    best = {
                        "threshold": float(th),
                        "margin": float(mg),
                        "precision": p,
                        "recall": r,
                        "f1": f,
                    }
    return best


def _dataset_stats(y: np.ndarray, mask: np.ndarray, num_classes: int) -> dict[str, int]:
    names = class_names(num_classes)
    counts = np.bincount(y[mask], minlength=num_classes).astype(int)
    return {name: int(counts[i]) for i, name in enumerate(names)}


def _one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    return keras.utils.to_categorical(y, num_classes=num_classes).astype(np.float32)


def _input_tensor(data: dict[str, np.ndarray], feature: str) -> np.ndarray:
    if feature == "signal":
        return data["signal"][..., None]
    if feature == "derivative":
        return data["derivative"][..., None]
    if feature == "both":
        return np.stack([data["signal"], data["derivative"]], axis=-1)
    raise ValueError(f"Unknown input feature: {feature}")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def train_and_eval_variant(
    data: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    variant: VariantConfig,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    x_ecg = _input_tensor(data, variant.input_feature).astype(np.float32)
    x_rr = data["rr"][..., None].astype(np.float32)
    y = data["y"].astype(np.int32)

    ds1_mask = masks["ds1"]
    train_mask = masks["train"]
    val_mask = masks["val"]
    test_mask = masks["test"]

    tmpl_sig, tmpl_der, tmpl_keys = compute_mf_templates(
        x_signal=data["signal"],
        x_derivative=data["derivative"],
        symbols=data["symbol"],
        ds1_mask=ds1_mask,
        num_classes=variant.num_classes,
        kernel_size=variant.kernel_size,
    )
    n_filters = len(tmpl_keys)

    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    x_train = x_ecg[train_mask]
    x_val = x_ecg[val_mask]
    x_test = x_ecg[test_mask]

    rr_train = x_rr[train_mask]
    rr_val = x_rr[val_mask]
    rr_test = x_rr[test_mask]

    if args.train_resample == "oversample_equal":
        x_train, rr_train, y_train = oversample_equal_class(
            x_ecg=x_train,
            x_rr=rr_train,
            y=y_train,
            seed=args.seed,
        )

    class_weight = (
        compute_class_weight(y_train, variant.num_classes) if variant.use_class_weight else None
    )
    if class_weight is not None and args.class_weight_scale != 1.0:
        class_weight = {
            int(k): float(v) * float(args.class_weight_scale)
            for k, v in class_weight.items()
        }

    th_candidates = _parse_float_list(args.sveb_threshold_candidates)
    mg_candidates = _parse_float_list(args.sveb_margin_candidates)

    all_runs: list[dict[str, Any]] = []
    for run_idx in range(args.repeats):
        seed = args.seed + run_idx
        set_seed(seed)
        keras.backend.clear_session()

        model = build_model(variant=variant, n_filters=n_filters)

        if variant.conv_init == "mf":
            conv_w = build_conv_init_weights(
                variant=variant,
                templates_signal=tmpl_sig,
                templates_derivative=tmpl_der,
            )
            conv_b = np.zeros((n_filters,), dtype=np.float32)
            model.get_layer("conv1d_mf").set_weights([conv_w, conv_b])
        elif variant.conv_init != "default":
            raise ValueError(f"Unsupported conv_init={variant.conv_init}")

        adam_cls = getattr(keras.optimizers, "legacy", keras.optimizers).Adam
        model.compile(
            optimizer=adam_cls(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks: list[keras.callbacks.Callback] = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(3, args.patience // 3),
                min_lr=1e-6,
            ),
        ]
        if args.save_models:
            ckpt_path = args.output_dir / f"variant_{variant.variant_id}_run_{run_idx + 1}.keras"
            callbacks.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=str(ckpt_path),
                    monitor="val_loss",
                    save_best_only=True,
                )
            )

        history = model.fit(
            x=[x_train, rr_train],
            y=y_train,
            validation_data=([x_val, rr_val], y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=args.verbose_fit,
        )

        train_probs = model.predict([x_train, rr_train], verbose=0)
        val_probs = model.predict([x_val, rr_val], verbose=0)
        test_probs = model.predict([x_test, rr_test], verbose=0)

        y_pred_train = np.argmax(train_probs, axis=1).astype(np.int32)
        y_pred_test = np.argmax(test_probs, axis=1).astype(np.int32)

        tuned = None
        tuned_test_metrics = None
        if args.tune_sveb_precision and variant.num_classes >= 3:
            tuned = tune_sveb_precision_on_validation(
                y_val=y_val,
                val_probs=val_probs,
                num_classes=variant.num_classes,
                threshold_candidates=th_candidates,
                margin_candidates=mg_candidates,
                min_recall=float(args.sveb_min_recall),
            )
            y_pred_test_tuned = predict_with_sveb_gate(
                probs=test_probs,
                sveb_index=1,
                threshold=float(tuned["threshold"]),
                margin=float(tuned["margin"]),
            )
            tuned_test_metrics = _metrics(y_test, y_pred_test_tuned, variant.num_classes)

        run_result = {
            "variant_id": variant.variant_id,
            "run_idx": run_idx + 1,
            "seed": seed,
            "epochs_ran": int(len(history.history["loss"])),
            "best_val_loss": float(np.min(history.history["val_loss"])),
            "train_metrics": _metrics(y_train, y_pred_train, variant.num_classes),
            "test_metrics": _metrics(y_test, y_pred_test, variant.num_classes),
            "sveb_tuned": tuned,
            "test_metrics_sveb_tuned": tuned_test_metrics,
            "model_params_total": int(model.count_params()),
        }
        all_runs.append(run_result)

    summary: dict[str, Any] = {
        "variant": asdict(variant),
        "template_keys": tmpl_keys,
        "n_filters": n_filters,
        "num_train": int(np.sum(train_mask)),
        "num_val": int(np.sum(val_mask)),
        "num_test": int(np.sum(test_mask)),
        "class_counts_train": _dataset_stats(y, train_mask, variant.num_classes),
        "class_counts_val": _dataset_stats(y, val_mask, variant.num_classes),
        "class_counts_test": _dataset_stats(y, test_mask, variant.num_classes),
        "aggregate": {},
    }

    # Aggregate selected metrics across repeated runs.
    for scope in ("train_metrics", "test_metrics"):
        acc = np.asarray([r[scope]["accuracy"] for r in all_runs], dtype=np.float64)
        mp = np.asarray([r[scope]["macro_precision"] for r in all_runs], dtype=np.float64)
        mr = np.asarray([r[scope]["macro_recall_sensitivity"] for r in all_runs], dtype=np.float64)
        mf = np.asarray([r[scope]["macro_f1"] for r in all_runs], dtype=np.float64)
        summary["aggregate"][scope] = {
            "accuracy_mean": float(np.mean(acc)),
            "accuracy_std": float(np.std(acc)),
            "macro_precision_mean": float(np.mean(mp)),
            "macro_precision_std": float(np.std(mp)),
            "macro_recall_sensitivity_mean": float(np.mean(mr)),
            "macro_recall_sensitivity_std": float(np.std(mr)),
            "macro_f1_mean": float(np.mean(mf)),
            "macro_f1_std": float(np.std(mf)),
        }

    return all_runs, summary


def flatten_run_row(run: dict[str, Any]) -> dict[str, Any]:
    out = {
        "variant_id": run["variant_id"],
        "run_idx": run["run_idx"],
        "seed": run["seed"],
        "epochs_ran": run["epochs_ran"],
        "best_val_loss": run["best_val_loss"],
        "model_params_total": run["model_params_total"],
        "train_accuracy": run["train_metrics"]["accuracy"],
        "train_macro_precision": run["train_metrics"]["macro_precision"],
        "train_macro_recall_sensitivity": run["train_metrics"]["macro_recall_sensitivity"],
        "train_macro_f1": run["train_metrics"]["macro_f1"],
        "test_accuracy": run["test_metrics"]["accuracy"],
        "test_macro_precision": run["test_metrics"]["macro_precision"],
        "test_macro_recall_sensitivity": run["test_metrics"]["macro_recall_sensitivity"],
        "test_macro_f1": run["test_metrics"]["macro_f1"],
    }
    for cname, cm in run["test_metrics"]["per_class"].items():
        out[f"test_{cname}_precision"] = cm["precision"]
        out[f"test_{cname}_recall"] = cm["recall_sensitivity"]
        out[f"test_{cname}_f1"] = cm["f1"]
    return out


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    mitdb_root = args.physionet_root / "mitdb"
    if not mitdb_root.exists():
        raise FileNotFoundError(
            f"MIT-BIH dataset not found at {mitdb_root}. "
            "Run download_physionet.py first."
        )

    variant_ids = [int(x.strip()) for x in args.variants.split(",") if x.strip()]
    for vid in variant_ids:
        if vid not in VARIANTS:
            raise ValueError(f"Unknown variant id {vid}. Valid ids: {sorted(VARIANTS)}")

    set_seed(args.seed)
    tf.get_logger().setLevel("ERROR")

    raw_cache = args.cache_dir / f"mitdb_beats_fs{args.target_fs}_len{args.segment_len}.npz"
    raw = build_or_load_raw_cache(
        mitdb_root=mitdb_root,
        cache_path=raw_cache,
        target_fs=args.target_fs,
        segment_len=args.segment_len,
        force_rebuild=args.force_rebuild_cache,
    )

    full_report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "variants": [],
    }
    all_rows: list[dict[str, Any]] = []

    for vid in variant_ids:
        variant = VARIANTS[vid]
        print(f"\n=== Variant {vid} ===")
        print(json.dumps(asdict(variant), indent=2))

        data = build_variant_dataset(raw, num_classes=variant.num_classes)
        masks = split_masks_with_strategy(
            records=data["record"],
            strategy=args.val_strategy,
            seed=args.seed,
            val_fraction=args.val_fraction,
        )

        runs, summary = train_and_eval_variant(
            data=data,
            masks=masks,
            variant=variant,
            args=args,
        )
        for r in runs:
            all_rows.append(flatten_run_row(r))
        full_report["variants"].append(
            {
                "variant": asdict(variant),
                "summary": summary,
                "runs": runs,
            }
        )

    report_json = args.output_dir / "report_summary.json"
    report_csv = args.output_dir / "report_per_run.csv"
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, default=_json_default)

    if all_rows:
        fieldnames = sorted({k for row in all_rows for k in row.keys()})
        with report_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_rows:
                writer.writerow(row)

    print(f"\nSaved: {report_json}")
    print(f"Saved: {report_csv}")


if __name__ == "__main__":
    main()
