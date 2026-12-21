# `experiments/` — Benchmarks, Golden Evaluation, Kaggle Runners & Historical Reports

[← Back to README](../README.md)

| Subfolder | Contents |
|---|---|
| [`benchmark_study/`](benchmark_study/) | Controlled ablation & diagnostic scripts (`run_exp15_v11_pareto.py`, `run_fair_v9_ablation.py`, `run_kaggle_ablation_suite.py`, `run_cjk_skill_diagnostic.py`, `run_mixed_precision_quant.py`, `run_quant_outlier_fix.py`, `run_oot_osr_benchmark.py`, `run_active_learning_sim.py`, `run_baseline_a_e.py`) and verified JSON outputs under `results/` (including `results/v95_tier1/exp12..exp14` and `results/v11_fast/exp15_v11_arm3_v9`) |
| [`golden_eval/`](golden_eval/) | Zero-leakage `Golden 300` human blind extraction (`extract_golden_dataset.py`), human training extraction (`extract_human_training_dataset.py`), manifests (`golden_v1_manifest.json`, `human_train_v1_manifest.json`), and scoring/IAA (`score_golden.py`) |
| [`kaggle/`](kaggle/) | Self-contained Kaggle Tesla T4 runners (`ablation_baselines/`, `ablation_v8_v9/`, `fair_v9_a/`, `fair_v9_b/`, `v81/`) |
| [`checkpoints_history/`](checkpoints_history/) | Archived `v1`–`v8` calibration parameters (`calibration*.json`) and ONNX/PyTorch evaluation reports (`metrics_report*.json`) |
