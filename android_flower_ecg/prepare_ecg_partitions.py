#!/usr/bin/env python3
"""Generate ECG partitions for Flower Android client assets.

Output format per client/split:
- data/partition_<id>_train.bin
- data/partition_<id>_test.bin

Binary layout (little-endian):
- int32 num_samples
- int32 sample_len (68)
- repeated num_samples times:
  - float32[sample_len] fused sample = derivative(64) + rr(4)
  - int32 class_index (0=N, 1=SVEB, 2=VEB)
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from repro_sensors_23_01365.mfcnn_repro import (  # noqa: E402
    build_variant_dataset,
    split_masks,
)

DEFAULT_CACHE = PROJECT_ROOT / "data" / "cache" / "mitdb_beats_fs128_len64.npz"
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "android_flower_ecg" / "client" / "app" / "src" / "main" / "assets" / "data"
)

CLASS_NAMES = ["N", "SVEB", "VEB"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cache_path", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--output_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--num_clients", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--exclude_val_from_train",
        action="store_true",
        help="Use only DS1-train for local train splits (exclude DS1-val).",
    )
    p.add_argument(
        "--max_train_per_client",
        type=int,
        default=0,
        help="Optional cap per client for train samples (0 = all).",
    )
    p.add_argument(
        "--max_test_per_client",
        type=int,
        default=0,
        help="Optional cap per client for test samples (0 = all).",
    )
    p.add_argument(
        "--clean_existing_partitions",
        action="store_true",
        help="Remove existing partition_*.bin files in output_dir first.",
    )
    return p.parse_args()


def stratified_partitions(
    indices: np.ndarray,
    labels: np.ndarray,
    num_clients: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    buckets: list[list[np.ndarray]] = [[] for _ in range(num_clients)]

    for cls in sorted(np.unique(labels[indices]).tolist()):
        cls_idx = indices[labels[indices] == cls].copy()
        rng.shuffle(cls_idx)
        cls_splits = np.array_split(cls_idx, num_clients)
        for client_id, split_idx in enumerate(cls_splits):
            if split_idx.size > 0:
                buckets[client_id].append(split_idx)

    partitions: list[np.ndarray] = []
    for client_id in range(num_clients):
        if not buckets[client_id]:
            part = np.zeros((0,), dtype=np.int64)
        else:
            part = np.concatenate(buckets[client_id], axis=0)
            rng.shuffle(part)
        partitions.append(part)

    return partitions


def maybe_cap_indices(
    idx: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if max_samples <= 0 or idx.size <= max_samples:
        return idx
    chosen = rng.choice(idx, size=max_samples, replace=False)
    rng.shuffle(chosen)
    return chosen


def write_partition_bin(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sample_len = x.shape[1] if x.size else 68

    with path.open("wb") as f:
        f.write(struct.pack("<ii", int(len(x)), int(sample_len)))
        for sample, label in zip(x, y):
            f.write(np.asarray(sample, dtype="<f4").tobytes())
            f.write(struct.pack("<i", int(label)))


def class_hist(y: np.ndarray) -> dict[str, int]:
    return {CLASS_NAMES[i]: int(np.sum(y == i)) for i in range(len(CLASS_NAMES))}


def main() -> None:
    args = parse_args()

    if args.num_clients <= 0:
        raise ValueError("num_clients must be > 0")

    if not args.cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {args.cache_path}")

    raw_npz = np.load(args.cache_path, allow_pickle=False)
    raw = {k: raw_npz[k] for k in raw_npz.files}
    variant = build_variant_dataset(raw, num_classes=3)

    derivative = variant["derivative"].astype(np.float32)
    rr = variant["rr"].astype(np.float32)
    y = variant["y"].astype(np.int32)

    if derivative.ndim != 2 or derivative.shape[1] != 64:
        raise ValueError(f"Unexpected derivative shape: {derivative.shape}")
    if rr.ndim != 2 or rr.shape[1] != 4:
        raise ValueError(f"Unexpected rr shape: {rr.shape}")

    x = np.concatenate([derivative, rr], axis=1).astype(np.float32)

    masks = split_masks(variant["record"])
    train_mask = masks["train"] if args.exclude_val_from_train else (masks["train"] | masks["val"])
    test_mask = masks["test"]

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    rng = np.random.default_rng(args.seed)
    train_parts = stratified_partitions(train_idx, y, args.num_clients, rng)
    test_parts = stratified_partitions(test_idx, y, args.num_clients, rng)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.clean_existing_partitions:
        for old_file in out_dir.glob("partition_*_*.bin"):
            old_file.unlink()

    summary: dict[str, object] = {
        "class_names": CLASS_NAMES,
        "num_clients": args.num_clients,
        "cache_path": str(args.cache_path.resolve()),
        "train_source": "ds1_train_only" if args.exclude_val_from_train else "ds1_train_plus_val",
        "clients": [],
    }

    for client_id in range(args.num_clients):
        c_train = maybe_cap_indices(train_parts[client_id], args.max_train_per_client, rng)
        c_test = maybe_cap_indices(test_parts[client_id], args.max_test_per_client, rng)

        x_train = x[c_train]
        y_train = y[c_train]
        x_test = x[c_test]
        y_test = y[c_test]

        train_path = out_dir / f"partition_{client_id}_train.bin"
        test_path = out_dir / f"partition_{client_id}_test.bin"
        write_partition_bin(train_path, x_train, y_train)
        write_partition_bin(test_path, x_test, y_test)

        summary["clients"].append(
            {
                "client_id": client_id,
                "train_samples": int(len(x_train)),
                "test_samples": int(len(x_test)),
                "train_class_hist": class_hist(y_train),
                "test_class_hist": class_hist(y_test),
                "train_file": str(train_path),
                "test_file": str(test_path),
            }
        )

    summary_path = out_dir / "partition_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[partitions] Wrote data to: {out_dir}")
    print(f"[partitions] Summary: {summary_path}")


if __name__ == "__main__":
    main()
