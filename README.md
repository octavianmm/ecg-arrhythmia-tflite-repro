# Reproduction: Sensors 2023, 23(3), 1365

Self-contained TensorFlow reproduction and deployment pipeline for:

Farag, M.M. *A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge*. Sensors 2023, 23(3), 1365. https://doi.org/10.3390/s23031365

## What is implemented

- PhysioNet dataset downloader for paper datasets (`mitdb`, `incartdb`, `qtdb`, `ptbdb`)
- MIT-BIH inter-patient pipeline (DS1/DS2)
- Beat-centered windows (0.5 s at 128 Hz -> 64 samples)
- Single-lead derivative input + dynamic RR features
- Matched-filter Conv1D init and paper-style model variants
- SVEB-focused cascade optimization and threshold calibration
- TFLite export (`float32`, `float16`, `int8`) and parity evaluation scripts

## Repository layout

- `download_physionet.py`: dataset download
- `mfcnn_repro.py`: main paper-style training/evaluation
- `sveb_precision_cascade.py`: SVEB precision tuning pipeline
- `export_tflite_operating_points.py`: TFLite export for locked operating points
- `eval_tflite_operating_points.py`: DS2 evaluation for exported TFLite models
- `runs/`: curated, shareable checkpoints/reports
- `data/`: local datasets/cache (not committed)
- `artifacts/`: local export/eval artifacts (not committed)

## Environment

Use Python 3.9+ and install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick start

```bash
python download_physionet.py \
  --root data/physionet \
  --datasets mitdb,incartdb,qtdb,ptbdb

python mfcnn_repro.py \
  --physionet_root data/physionet \
  --output_dir runs/main \
  --variants 6 \
  --repeats 1
```

## Paper-like run

```bash
python mfcnn_repro.py \
  --physionet_root data/physionet \
  --output_dir runs/paper_like \
  --variants 1,2,3,4,5,6,7,8,9 \
  --repeats 10 \
  --epochs 500 \
  --batch_size 512
```

## Included checkpoints in `runs/`

- **Best checkpoint (recommended)**: `runs/sveb_cascade_best_locked`
  - `base_model.keras`
  - `gate_model.keras`
  - `report_summary.json`
- Alternative precision-improved retrain: `runs/sveb_cascade_opt_push2_locked`
  - `base_model.keras`
  - `gate_model.keras`
  - `report_summary.json`

For stricter SVEB operation on the same best weights:

- `runs/sveb_cascade_best_locked/report_high_precision_t95.json`

## TFLite export

```bash
python export_tflite_operating_points.py --quantization float32
```

Common options:

- `--profiles locked_balanced,locked_high_precision,opt_push2_balanced`
- `--quantization float32|dynamic|float16|int8`
- `--output_dir artifacts/tflite`

Outputs per profile:

- `base_model.<quantization>.tflite`
- `gate_model.<quantization>.tflite`
- `operating_point.<quantization>.json`

## TFLite evaluation

```bash
python eval_tflite_operating_points.py --quantizations float32,float16,int8
```

Writes:

- `artifacts/tflite/eval_tflite_metrics.json`
- `artifacts/tflite/eval_tflite_metrics.csv`

Android integration notes:

- `ANDROID_TFLITE_REFERENCE.md`

## Results snapshot (paper vs our best balanced run)

- Paper (MIT-BIH DS1->DS2): Acc 98.18, MacroPrec 92.44, MacroSen 91.90, MacroF1 92.17
- Ours (`runs/sveb_cascade_best_locked`): Acc 95.78, MacroPrec 79.65, MacroSen 93.94, MacroF1 85.47
