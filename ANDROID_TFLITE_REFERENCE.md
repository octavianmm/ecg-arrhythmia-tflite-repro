# Android TFLite Inference Reference (Single-lead ECG + RR)

This is the deployment contract for exported models in:

- `/Users/octavian/work/ENFIELD/repro_sensors_23_01365/artifacts/tflite/<profile>/`

Use the corresponding:

- `operating_point.<quantization>.json`

## 1) Input order

Read the order from JSON:

- `base_model_io.inputs`
- `gate_model_io.inputs`

For current exports the order is:

1. `rr` tensor `[1,4,1]`
2. `ecg` tensor `[1,64,1]`

Do not assume `[ecg, rr]`.

## 2) Quantization

For `int8` models, each input/output tensor has:

- `scale`
- `zero_point`

From JSON `quantization` fields:

- quantize float -> int8: `q = round(x / scale + zero_point)`
- dequantize int8 -> float: `x = (q - zero_point) * scale`

Clip quantized values to `[-128, 127]`.

## 3) Model outputs

- Base model output: class probabilities/logits vector `[1,3]`
  - class order: `["N", "SVEB", "VEB"]`
- Gate model output: SVEB probability/logit `[1,1]`

For int8 outputs, dequantize first.

## 4) Cascade post-processing

Use thresholds from:

- `cascade_thresholds.base_thr`
- `cascade_thresholds.gate_thr`
- `cascade_thresholds.sveb_margin`

Decision logic per beat:

1. `argmax = argmax(base_probs)`
2. `p_sveb = base_probs[SVEB]`
3. `best_non = argmax(base_probs with SVEB masked)`
4. `best_non_prob = base_probs[best_non]`
5. Keep SVEB iff all true:
   - `argmax == SVEB`
   - `p_sveb >= base_thr`
   - `(p_sveb - best_non_prob) >= sveb_margin`
   - `gate_prob >= gate_thr`
6. Else demote to `best_non`.

If `temporal_majority` is enabled in source report args, apply the 3-beat
majority filter for SVEB spikes.

## 5) Practical Android flow

1. Build ECG window `(64 samples)` and RR features `(4 values)` per beat.
2. Normalize exactly as training pipeline.
3. Run base interpreter.
4. Run gate interpreter.
5. Apply cascade thresholds from `operating_point.<quantization>.json`.
6. Emit class (`N` / `SVEB` / `VEB`).
