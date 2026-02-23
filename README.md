# Reproduction: Sensors 2023, 23(3), 1365

This folder contains a self-contained reproduction pipeline for:

Farag, M.M. "A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge", *Sensors* 2023.

## What is implemented

- PhysioNet dataset downloader for paper datasets:
  - `mitdb`
  - `incartdb`
  - `qtdb`
  - `ptbdb`
- MIT-BIH inter-patient pipeline (DS1/DS2 split) with:
  - Beat-centered 0.5 s windows at 128 Hz (64 samples)
  - Optional signal / derivative / both input modes
  - Dynamic normalized RR interval features (4 values)
  - Matched-filter template extraction and Conv1D initialization
  - Paper model variants (Table 4 style parameters)
  - Training/evaluation with repeated runs and aggregate report

## Folder structure

- `download_physionet.py`: downloads datasets to local disk.
- `mfcnn_repro.py`: prepares data, trains, evaluates, and writes reports.
- `runs/`: output reports and optional model checkpoints.
- `data/`: downloaded/processed datasets for this reproduction only.

## Environment

Use the project virtualenv if available (`/Users/octavian/work/ENFIELD/.venv`) or install requirements manually.

## Quick start

```bash
cd /Users/octavian/work/ENFIELD
source .venv/bin/activate

python repro_sensors_23_01365/download_physionet.py \
  --root repro_sensors_23_01365/data/physionet \
  --datasets mitdb,incartdb,qtdb,ptbdb

python repro_sensors_23_01365/mfcnn_repro.py \
  --physionet_root repro_sensors_23_01365/data/physionet \
  --output_dir repro_sensors_23_01365/runs/main \
  --variants 6 \
  --repeats 1
```

## Paper-like run

Paper settings are expensive (multiple variants and repeated runs). Example:

```bash
python repro_sensors_23_01365/mfcnn_repro.py \
  --physionet_root repro_sensors_23_01365/data/physionet \
  --output_dir repro_sensors_23_01365/runs/paper_like \
  --variants 1,2,3,4,5,6,7,8,9 \
  --repeats 10 \
  --epochs 500 \
  --batch_size 512
```

Outputs:

- `report_summary.json`
- `report_per_run.csv`
- `dataset_stats.json`

## Notes

- The reproduction follows details available in the paper text. Some low-level implementation choices that are not fully specified are documented in code comments.
- `incartdb`, `qtdb`, and `ptbdb` are downloaded because they are used in the paper. The primary reproduction in this script targets the paper's MIT-BIH inter-patient setup (Table 4).

## TFLite export (locked operating points)

Two locked checkpoints are available:

- `runs/sveb_cascade_best_locked` (balanced SVEB operating point).
- `runs/sveb_cascade_best_locked/report_high_precision_t95.json` (stricter threshold profile on the same locked model weights).
- `runs/sveb_cascade_opt_push2_locked` (precision-improved retrained checkpoint).

Export both base and gate models to TFLite:

```bash
cd /Users/octavian/work/ENFIELD
source .venv/bin/activate

python repro_sensors_23_01365/export_tflite_operating_points.py \
  --quantization float32
```

Common options:

- `--profiles locked_balanced,locked_high_precision,opt_push2_balanced`
- `--quantization float32|dynamic|float16|int8`
- `--output_dir repro_sensors_23_01365/artifacts/tflite`

For `int8`, the script uses the cached MIT-BIH beats as representative data:

- `data/cache/mitdb_beats_fs128_len64.npz`

Outputs per profile:

- `base_model.<quantization>.tflite`
- `gate_model.<quantization>.tflite`
- `operating_point.<quantization>.json` (thresholds + metrics + source paths)
- `operating_point.json` (latest exported quantization convenience file)

Plus a global manifest:

- `artifacts/tflite/manifest_<quantization>.json`

Validate exported TFLite metrics against DS2 test split:

```bash
python repro_sensors_23_01365/eval_tflite_operating_points.py \
  --quantizations float32,float16,int8
```

This writes:

- `artifacts/tflite/eval_tflite_metrics.json`
- `artifacts/tflite/eval_tflite_metrics.csv`

Android integration reference:

- `ANDROID_TFLITE_REFERENCE.md`

## Current reproduction snapshot (for sharing)

Reference:

- Farag, M.M. *A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge*. Sensors 2023, 23(3), 1365. https://doi.org/10.3390/s23031365

Comparison against paper inter-patient MIT-BIH DS1->DS2 report:

- Paper: Acc 98.18, MacroPrec 92.44, MacroSen 91.90, MacroF1 92.17
- Our best balanced run: Acc 95.78, MacroPrec 79.65, MacroSen 93.94, MacroF1 85.47
