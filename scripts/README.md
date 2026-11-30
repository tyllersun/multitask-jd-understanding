# `scripts/` — Data Curation, Dataset Building, Shadow Mining & Backfill

[← Back to README](../README.md)

Operational and data-engineering scripts connecting BigQuery/GCS (`xdata-pipelines`) with model training datasets:

| Script | Responsibility |
|---|---|
| [`build_v8_datasets.py`](build_v8_datasets.py) | Builds company-grouped, SimHash-deduplicated `roles_v8.jsonl`, `bodies_v8.jsonl`, and 17-class skill lexicon |
| [`curate_v8_data.py`](curate_v8_data.py) | Budget-enforced V8 data curation and Chinese 104 skill augmentation |
| [`curate_v81_expand.py`](curate_v81_expand.py) | High-ROI V8.1 data recovery and bounded tail-role / weak-domain distillation |
| [`dataset_builder.py`](dataset_builder.py) | Early dual-agreement role & skill dataset exporter |
| [`shadow_runner.py`](shadow_runner.py) | Read-only shadow inference & disagreement mining against production BigQuery data |
| [`backfill_decisions.py`](backfill_decisions.py) | Backfills unresolved active roles via Gemini Decisions API |
| [`backfill_active_roles_to_gcs.py`](backfill_active_roles_to_gcs.py) | Low-memory ARM64 cascade backfill (`onnx_bundle_v5`) + GCS snapshot upload |
| [`backfill_v8_roles_to_gcs.py`](backfill_v8_roles_to_gcs.py) | Cost-guarded V8 (`81` L2) active-jobs backfill to GCS |
