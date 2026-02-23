# Curated checkpoints

This repository intentionally includes only the curated checkpoints below.

## Recommended best checkpoint

- Folder: `sveb_cascade_best_locked`
- Files:
  - `base_model.keras`
  - `gate_model.keras`
  - `report_summary.json`
  - `report_high_precision_t95.json` (stricter threshold profile on same model)

Core metrics from `report_summary.json`:

- Accuracy: **95.78%**
- Macro Precision: **79.65%**
- Macro Sensitivity: **93.94%**
- Macro F1: **85.47%**
- SVEB P/R/F1: **57.33 / 88.18 / 69.48**

## Alternative checkpoint (precision-improved retrain)

- Folder: `sveb_cascade_opt_push2_locked`
- Files:
  - `base_model.keras`
  - `gate_model.keras`
  - `report_summary.json`

Core metrics:

- Accuracy: **95.68%**
- Macro F1: **83.90%**
- SVEB P/R/F1: **60.74 / 72.22 / 65.99**

## Notes

- Both folders also include `code_snapshot/` with the exact scripts used.
- Additional exploratory runs are intentionally excluded from version control.
