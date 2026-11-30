# `legacy/` — Superseded V2–V8 Scripts

[← Back to README](../README.md)

Historical training, ONNX export, dataset augmentation, and Colab submission scripts from earlier `v2`–`v8` iterations. Preserved for experiment reproducibility and backward-reference tests (`tests/test_v8_fixes.py`); for active V9.5–V10.0 development, see [`src/README.md`](../src/README.md).

- **Early Exporters**: [`export_onnx_v6.py`](export_onnx_v6.py), [`export_onnx_v7.py`](export_onnx_v7.py), [`export_onnx_v8.py`](export_onnx_v8.py) (superseded by [`src/export_onnx_v97.py`](../src/export_onnx_v97.py))
- **Early Trainers & Colab Bridge**: [`train_v5.py`](train_v5.py), [`submit_colab_train.py`](submit_colab_train.py), [`test_local_distill.py`](test_local_distill.py)
- **Early Augmenters**: [`augment_shadow_v4.py`](augment_shadow_v4.py), [`augment_decisions_v5.py`](augment_decisions_v5.py)
