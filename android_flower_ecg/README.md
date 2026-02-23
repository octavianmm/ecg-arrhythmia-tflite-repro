---
tags: [mobile, healthcare, federated-learning]
dataset: [MIT-BIH Arrhythmia]
framework: [Android, Java, TensorFlowLite, Flower]
---

# ECG Adaptation of Flower Android Example

This folder documents and contains a full adaptation of the original Flower Android example (`examples/android`) from CIFAR-10 image FL to single-lead ECG arrhythmia FL.

The goal was to keep the Flower Android app architecture (on-device training with TFLite Transfer Learning API) and replace:
- the model package with our ECG model-compatible package
- the hard-coded CIFAR asset pipeline with ECG partitions generated from our dataset

## 1. What the original Flower app expected

The original Android sample assumes:
- Image task (CIFAR-10), RGB 32x32 input.
- Labels hard-coded to ten CIFAR classes.
- Assets downloaded from Dropbox at build time.
- `partition_<id>_train.txt` and `partition_<id>_test.txt` listing image paths.
- A TFLite transfer-learning package with exactly these files in `assets/model`:
  - `initialize.tflite`
  - `bottleneck.tflite`
  - `train_head.tflite`
  - `inference.tflite`
  - `optimizer.tflite`
- Worker code that assumed a fixed tensor count of 10 for parameter exchange.

These assumptions are incompatible with our ECG artifacts as-is, so adaptation was required at both model packaging and data loading levels.

## 2. Adaptation strategy

We preserved the app’s transfer-learning runtime contract and replaced task-specific parts.

Design decisions:
1. Keep Android `TransferLearningModel` flow unchanged.
2. Export an ECG transfer package in the same 5-file format.
3. Replace CIFAR text/image partitions with compact binary ECG partitions.
4. Keep FL wire protocol compatible by making parameter tensor count dynamic.
5. Stop remote model/data downloads; require local generated assets.

## 3. Step-by-step changes made

## Step 3.1: Isolated project folder

Created a dedicated working copy:
- `android_flower_ecg/`

This keeps changes isolated from other project code.

## Step 3.2: Built an ECG transfer-model exporter

Added:
- `tflite_convertor/convert_to_tflite.py`

What it does:
- Loads our pretrained checkpoint by default:
  - `../runs/sveb_cascade_best_locked/base_model.keras`
- Builds a single-input ECG base model with fused sample vector length `68`:
  - first 64 values: derivative ECG segment
  - last 4 values: RR features
- Uses pretrained layers from our model (`conv1d_mf`, `bn`, `rr_dense*`) as the feature extractor.
- Uses bottleneck output (`concat`, dimension 43) as transfer base output.
- Uses a trainable softmax head (`N/SVEB/VEB`) for transfer learning.
- Warm-starts softmax head from the source `out` layer when available.
- Exports Android-compatible 5-file package to:
  - `client/app/src/main/assets/model`

Why this shape:
- The Android app’s transfer runtime needs separate base and head models.
- Our original network had two inputs (`ecg`, `rr`), but Android loader expects a single float array per sample.
- We fused ECG+RR into one vector to preserve information and keep API compatibility.

## Step 3.3: Built an ECG partition generator

Added:
- `prepare_ecg_partitions.py`

What it does:
- Reads cached MIT-BIH beats:
  - `../data/cache/mitdb_beats_fs128_len64.npz`
- Uses our 3-class mapping:
  - `0=N`, `1=SVEB`, `2=VEB`
- Default split policy:
  - Train pool: DS1 train + DS1 val
  - Test pool: DS2
- Creates stratified partitions for `num_clients=10` by default.
- Writes files:
  - `client/app/src/main/assets/data/partition_<id>_train.bin`
  - `client/app/src/main/assets/data/partition_<id>_test.bin`
  - `client/app/src/main/assets/data/partition_summary.json`

Binary format used (`.bin`):
- Header:
  - `int32 num_samples`
  - `int32 sample_len` (expected 68)
- Repeated per sample:
  - `float32[sample_len]` (fused ECG+RR)
  - `int32 class_index`

Why binary:
- Faster and smaller than text-path + image decode pipeline.
- Directly matches model input type (`float[]`).

## Step 3.4: Replaced Android data loading logic

Updated:
- `client/app/src/main/java/flwr/android_client/FlowerClient.java`

Changes:
- Removed image-based loading (`partition_*.txt` + bitmap decode).
- Added binary partition loading (`partition_*_{train,test}.bin`).
- Added strict header/data validation.
- Mapped integer labels to class names via wrapper constants.
- Added samples directly to `TransferLearningModel`.

## Step 3.5: Replaced class/input assumptions in wrapper

Updated:
- `client/app/src/main/java/flwr/android_client/TransferLearningModelWrapper.java`

Changes:
- Removed CIFAR constants/classes.
- Added:
  - `SAMPLE_FLOATS = 68`
  - `CLASS_NAMES = {"N", "SVEB", "VEB"}`
- Kept transfer API integration and training flow unchanged.

## Step 3.6: Removed hardcoded parameter tensor count

Updated:
- `client/app/src/main/java/flwr/android_client/FlowerWorker.java`

Changes:
- Replaced fixed `ByteBuffer[10]` allocations with dynamic `ByteBuffer[layers.size()]` in fit/evaluate handling.
- Updated log text from “Loading Bit Images” to ECG-specific message.

Why:
- Different transfer heads can have different numbers of parameter tensors.
- Dynamic handling is required for robustness.

## Step 3.7: Removed remote CIFAR/model downloads

Updated:
- `client/app/build.gradle`

Changes:
- Removed Dropbox download task and preBuild dependency.
- Added `verifyEcgAssets` task that checks required model/data files exist locally before build.
- Provides generation commands on failure.

Why:
- We now generate all assets locally from our ECG pipeline.

## Step 3.8: Documented new workflow

Updated:
- `README.md` (this file)

This README now documents adaptation rationale, code changes, generation steps, and run instructions.

## Step 3.9: Updated Android build compatibility

Updated:
- `client/app/build.gradle`
- `client/transfer_api/build.gradle`

Changes:
- Replaced deprecated/unavailable snapshot dependencies:
  - `org.tensorflow:tensorflow-lite:0.0.0-nightly-SNAPSHOT`
  - `org.tensorflow:tensorflow-lite-select-tf-ops:0.0.0-nightly-SNAPSHOT`
- With stable artifacts:
  - `org.tensorflow:tensorflow-lite:2.14.0`
  - `org.tensorflow:tensorflow-lite-select-tf-ops:2.14.0`
- For successful Gradle 7.5 builds, used JDK 17 (`openjdk@17`), not JDK 25.

## 4. Commands to reproduce the adapted assets

From `android_flower_ecg/`:

```bash
# 1) Generate transfer-learning model package
python tflite_convertor/convert_to_tflite.py --clean_output

# 2) Generate ECG partitions for clients
python prepare_ecg_partitions.py --clean_existing_partitions
```

Expected output folders:
- `client/app/src/main/assets/model/`
- `client/app/src/main/assets/data/`

## 5. Run workflow

## Step 5.1: Start server

```bash
python server.py
```

## Step 5.2: Build and run Android app

- Open `client/` in Android Studio.
- Build/install on device(s) or emulator(s).
- Enter:
  - Client ID: `1..10`
  - Server IP and port

Client `k` uses:
- `partition_{k-1}_train.bin`
- `partition_{k-1}_test.bin`

CLI build reference used during validation:

```bash
JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home \
ANDROID_SDK_ROOT=/Users/octavian/Library/Android/sdk \
ANDROID_HOME=/Users/octavian/Library/Android/sdk \
./gradlew :app:assembleDebug
```

## 6. Validation performed

Confirmed locally:
- `convert_to_tflite.py` runs and produces all five required TFLite files.
- Generated TFLite files have compatible tensor interfaces for transfer runtime.
- `prepare_ecg_partitions.py` runs and produces all client partition binaries plus summary.
- Binary partition file structure is correct (header and payload size checks).
- Python scripts compile with `py_compile`.

Not validated in this environment:
- Full Android build execution because Java runtime was unavailable in this shell.

## 7. File-by-file change map

Added:
- `tflite_convertor/convert_to_tflite.py`
- `prepare_ecg_partitions.py`

Modified:
- `client/app/src/main/java/flwr/android_client/FlowerClient.java`
- `client/app/src/main/java/flwr/android_client/TransferLearningModelWrapper.java`
- `client/app/src/main/java/flwr/android_client/FlowerWorker.java`
- `client/app/build.gradle`
- `README.md`

## 8. Operational notes

- Model classes are fixed to `N/SVEB/VEB` in this adaptation.
- Sample format is fixed to 68 floats (64 derivative + 4 RR).
- If you change class set or sample structure, update all of:
  - exporter script
  - partition script
  - wrapper constants
  - data loader validation
- The server strategy is still standard `FedAvgAndroid`; tuning rounds/clients/epochs is independent of this adaptation.

## 9. Quick troubleshooting

- Build fails with missing assets:
  - Regenerate model/data using the two scripts above.
- Runtime class mismatch errors:
  - Ensure `CLASS_NAMES` in wrapper matches partition label encoding.
- Shape mismatch errors in transfer runtime:
  - Ensure partition sample length is 68.
  - Ensure `bottleneck.tflite` input is `[1, 68]`.
- Too few samples for training on client:
  - Increase partition size or reduce training batch size in converter/export settings.
