# xdata-model-training

Training, evaluation, calibration, and INT8 ONNX export pipeline for the XData unified job-role classification and skill extraction models (`v1`–`v8`).

**V8:** [Architecture, methodology, benchmarks and references (繁體中文)](docs/V8_MODEL_ARCHITECTURE.md) · [Architecture figure](docs/v8-architecture.svg).

> **Note:** Model weights (`*.pt`, `*.onnx`, `onnx_bundle_*/`), tokenizers, and raw training datasets (`data/`, `shadow/`) are intentionally excluded from this repository via `.gitignore`. Only training code, documentation, and lightweight JSON evaluation reports (`checkpoints/metrics_report*.json`, `checkpoints/calibration*.json`) are tracked.

## Key Files

- **Architecture & Preprocessing**
  - `model.py` — Unified `v1`–`v6` multi-task model (`intfloat/multilingual-e5-small` + dual-zone role head + factorized span head).
  - `model_v7.py` — End-to-end `v7` multi-window (`4×384`) architecture with `CrossChunkContextFusion`, `LatentZoneSalienceHead`, `CrossChunkSalienceRoleHead`, and `BandedSpanHeadV7` (PU banded GlobalPointer).
  - `condenser.py` — Deterministic text condenser & zone tagger (`v1`–`v6`).
  - `model_v8.py` — V7 shared encoder with `job-role-v4` (16 L1 / 81 L2), 17 skill categories, and V7 warm-start support.
  - `raw_chunker.py` — Raw-text window packing, offsets, and training supervision for V7–V8.
- **Training & Remote Execution**
  - `train_mac.py`, `train_v5.py`, `train_v6.py`, `train_v7.py` — Multi-task training scripts (supports CUDA FP16, TPU v5e-1 XLA BF16, and Apple Silicon MPS FP32 with length-bucketed micro-batching).
  - `train_v8.py` — V8 multi-task training with encoder-only PCGrad and class-aware sampling.
  - `submit_colab_train.py` — Automated Google Colab CLI job launcher (`GPU T4` with `TPU v5e-1` fallback).
- **ONNX Export, Calibration & Inference**
  - `export_onnx.py`, `export_onnx_v6.py`, `export_onnx_v7.py` — Dynamic INT8 ONNX export, temperature/alpha/threshold calibration, and 5-suite holdout benchmarks.
  - `export_onnx_v8.py` — V8 dynamic INT8 export, role risk–coverage calibration, and skill benchmark.
  - `infer.py`, `qat_quantize.py`, `shadow_runner.py`, `test_local_distill.py` — Local inference, quantization, shadow testing, and unit checks.
- **Data & Documentation**
  - `dataset_builder.py`, `domain_rules.py`, `augment_shadow_v4.py`, `augment_decisions_v5.py`, `backfill_decisions.py`, `backfill_active_roles_to_gcs.py`
  - `MODEL_GUIDE.md` — Historical walkthrough and links to V8.

## V8 training and evaluation

Run from the model repository with the V8 datasets and taxonomy artifacts in `data/`, the tokenizer in `checkpoints/tokenizer/`, and the V7 checkpoint in `checkpoints/`. Add the `xdata-pipelines` checkout to `PYTHONPATH`.

```bash
python3 -u train_v8.py
python3 -u export_onnx_v8.py
```

Use `build_v8_datasets.py` to rebuild the datasets from existing annotations. The preparation scripts assume a local `xdata-pipelines` checkout path via `PIPELINES_ROOT`. `curate_v8_data.py` generates annotations using BigQuery and Gemini, and `backfill_v8_roles_to_gcs.py` handles role backfill.

## V7 quickstart

Ensure `xdata-pipelines` is on `PYTHONPATH` (for taxonomy & cleaning contracts):

```bash
export PYTHONPATH=/path/to/xdata-pipelines:/path/to/xdata-model-training

# Local Apple Silicon MPS / CUDA training (v7)
python3 -u train_v7.py

# Export INT8 ONNX & run all 5 benchmarks (v7)
python3 -u export_onnx_v7.py

# Or submit remotely to Google Colab (T4 -> TPU v5e-1 fallback)
python3 -u submit_colab_train.py --gpu T4 --session xdata-v7-accel --script train_v7.py --export-script export_onnx_v7.py --version v7
```
