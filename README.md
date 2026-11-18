# xdata-model-training

Training, evaluation, calibration, and INT8 ONNX export pipeline for the XData unified job-role classification and skill extraction models (`v1`–`v7`).

> **Note:** Model weights (`*.pt`, `*.onnx`, `onnx_bundle_*/`), tokenizers, and raw training datasets (`data/`, `shadow/`) are intentionally excluded from this repository via `.gitignore`. Only training code, documentation, and lightweight JSON evaluation reports (`checkpoints/metrics_report*.json`, `checkpoints/calibration*.json`) are tracked.

## Key Files

- **Architecture & Preprocessing**
  - `model.py` — Unified `v1`–`v6` multi-task model (`intfloat/multilingual-e5-small` + dual-zone role head + factorized span head).
  - `model_v7.py` — End-to-end `v7` multi-window (`4×384`) architecture with `CrossChunkContextFusion`, `LatentZoneSalienceHead`, `CrossChunkSalienceRoleHead`, and `BandedSpanHeadV7` (PU banded GlobalPointer).
  - `condenser.py` — Deterministic text condenser & zone tagger (`v1`–`v6`).
  - `raw_chunker.py` — Zero-regex multi-window raw-text packer & training-only supervision builder (`v7`).
- **Training & Remote Execution**
  - `train_mac.py`, `train_v5.py`, `train_v6.py`, `train_v7.py` — Multi-task training scripts (supports CUDA FP16, TPU v5e-1 XLA BF16, and Apple Silicon MPS FP32 with length-bucketed micro-batching).
  - `submit_colab_train.py` — Automated Google Colab CLI job launcher (`GPU T4` with `TPU v5e-1` fallback).
- **ONNX Export, Calibration & Inference**
  - `export_onnx.py`, `export_onnx_v6.py`, `export_onnx_v7.py` — Dynamic INT8 ONNX export, temperature/alpha/threshold calibration, and 5-suite holdout benchmarks.
  - `infer.py`, `qat_quantize.py`, `shadow_runner.py`, `test_local_distill.py` — Local inference, quantization, shadow testing, and unit checks.
- **Data & Documentation**
  - `dataset_builder.py`, `domain_rules.py`, `augment_shadow_v4.py`, `augment_decisions_v5.py`, `backfill_decisions.py`, `backfill_active_roles_to_gcs.py`
  - `MODEL_GUIDE.md` — Detailed Chinese walkthrough of model architecture, training pipeline, calibration, and inference.

## Quickstart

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
