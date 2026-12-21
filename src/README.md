# `src/` — Core Models, Chunking, Calibration & ONNX Export

[← Back to README](../README.md)

Core model architectures, long-context chunkers, statistical calibration, Zero-Gemini Active Continuous Learning (ACL), and ONNX export modules.

## Flagship V11.0 Fast Production Pipeline

| File | Responsibility |
|---|---|
| [`model_v11_fast.py`](model_v11_fast.py) | `XDataUnifiedModelV11Fast` (`6L + FFN-2048` + `OutlierClippedQAT`), `LightweightMetaEncoder`, `SharedMultiQueryAttnPool`, `HybridSpanRefinerV11` + `span_zone_head`, calibrated distillation loss |
| [`raw_chunker_v11.py`](raw_chunker_v11.py) | Sentence-aligned packer (`overlap_chars=0`) & native 2D active-window collation (`doc_ids`, `win_pos_ids`) |
| [`vocab_pruner_v11.py`](vocab_pruner_v11.py) | Frequency/domain `250K → 50K` XLM-R vocabulary & embedding pruner |
| [`export_onnx_v11.py`](export_onnx_v11.py) | Split INT8 ONNX exporter (`meta_encoder` + `main`, zero duplicate encoder copies, foldable QAT) |
| [`build_v110_prod_bundle.py`](build_v110_prod_bundle.py) | Reproducible V110 production bundler: `span_heads.npz` parity check, `dev` ACL/OSR calibration & `model_manifest.json` |

## V9.5–V10.0 Teacher & Shared Pipeline

| File | Responsibility |
|---|---|
| [`model_v95_tier1.py`](model_v95_tier1.py) | 9-head `XDataUnifiedModelV95` (`m4_attn_routed` `384d` & `m5_base_native` `768d`), read-only Tier-1 multi-query attention, CORAL seniority, Dual-Field Meta, `QualityFlagHead` |
| [`model_v9.py`](model_v9.py) | `RotaryCrossChunkFusionV9` (`1D ChunkRoPE`) & `ZoneGatedRoleHeadV9` |
| [`raw_chunker_v9.py`](raw_chunker_v9.py) | `SP-DyChunk` salience-scored dynamic window packer (`K_train ≤ 6`, `K_infer ≤ 8`, `L ≤ 384`, `96`-char overlap) |
| [`export_onnx_v97.py`](export_onnx_v97.py) | Per-Channel Mixed INT8 ONNX exporter (`QuantizedWordEmbedding`, `reduce_range=True`, `--taxonomy-csv/json`, `--lexicon-json`, embedded `acl_calibration.npz`) |
| [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py) | Split Conformal (LAC), 4D/7D OOF Hybrid OSR (`_COLLAPSED_OOT_L2_COS_MAX = 0.75`), KG Skill-PMI, Multi-View `P(L1 ∣ Industry)` |
| [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py) | `KgCompanyResolver` entity/group guard, 5-signal AL scoring, SimHash + `z_doc` dedup, Silver-Poison Guard, Replay, 8-Gate Promotion |

## Foundational & Shared Modules (V2–V8)

- **Architectures & Chunking**: [`model.py`](model.py), [`model_v7.py`](model_v7.py), [`model_v8.py`](model_v8.py), [`raw_chunker.py`](raw_chunker.py), [`condenser.py`](condenser.py), [`domain_rules.py`](domain_rules.py), [`v8_taxonomy_v4.py`](v8_taxonomy_v4.py)
- **Calibration, Quantization, Inference & Paths**: [`role_calibration.py`](role_calibration.py), [`qat_quantize.py`](qat_quantize.py), [`infer.py`](infer.py), [`export_onnx.py`](export_onnx.py), [`paths.py`](paths.py)
- **Training Loops**: [`train_mac.py`](train_mac.py), [`train_v6.py`](train_v6.py), [`train_v7.py`](train_v7.py), [`train_v8.py`](train_v8.py)
