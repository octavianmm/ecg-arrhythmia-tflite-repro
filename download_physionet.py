#!/usr/bin/env python3
"""Download PhysioNet datasets used in Sensors 2023, 23(3), 1365."""

from __future__ import annotations

import argparse
from pathlib import Path

import wfdb


DEFAULT_DATASETS = ("mitdb", "incartdb", "qtdb", "ptbdb")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root",
        type=Path,
        default=Path("repro_sensors_23_01365/data/physionet"),
        help="Destination root for downloaded PhysioNet datasets.",
    )
    p.add_argument(
        "--datasets",
        type=str,
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated PhysioNet database ids.",
    )
    p.add_argument(
        "--skip_existing",
        action="store_true",
        help="If set, skip datasets that already have files in their target folder.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if not datasets:
        raise ValueError("No dataset ids provided.")

    for ds in datasets:
        out_dir = args.root / ds
        if out_dir.exists() and any(out_dir.iterdir()) and args.skip_existing:
            print(f"[skip] {ds}: already exists at {out_dir}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[download] {ds} -> {out_dir}")
        wfdb.dl_database(ds, dl_dir=str(out_dir))
        print(f"[done] {ds}")

    print("All requested datasets processed.")


if __name__ == "__main__":
    main()
