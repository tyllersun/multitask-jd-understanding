"""Integration tests for V9.6/V9.7 Multi-Task ONNX Export, Stage-2 Parity, and 8-Gate AL Flywheel."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = ROOT / 'src'
PIPELINES_ROOT = (
    Path(os.environ['XDATA_PIPELINES_ROOT']).resolve()
    if os.environ.get('XDATA_PIPELINES_ROOT')
    else next(
        (d / 'xdata-pipelines' for d in (ROOT, *ROOT.parents) if (d / 'xdata-pipelines').is_dir()),
        ROOT.parent / 'xdata-pipelines',
    )
)
for p in (str(PIPELINES_ROOT), str(_SRC_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from active_learning.flywheel_sampler import (
    ActiveLearningFlywheel,
    compute_eligible_heads_mask,
    verify_eight_gate_promotion,
)

try:
    import onnx
    import onnxruntime as ort
    import torch  # noqa: F401
    from export_onnx_v97 import export_v97_onnx_bundle
    from model import load_taxonomy_vocab
    from model_v95_tier1 import XDataUnifiedModelV95
    from train_v8 import V4_TAX_CSV_PATH, V4_TAX_JSON_PATH
    from transformers import XLMRobertaConfig
    from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

    TAX_CSV_PATH = V4_TAX_CSV_PATH if V4_TAX_CSV_PATH.is_file() else (PIPELINES_ROOT / 'dbt/seeds/job_role_taxonomy.csv')
    TAX_JSON_PATH = V4_TAX_JSON_PATH if V4_TAX_JSON_PATH.is_file() else (PIPELINES_ROOT / 'config/job-role-taxonomy.json')
    HAS_ONNX_EXPORT_DEPS = TAX_CSV_PATH.is_file() and TAX_JSON_PATH.is_file()
except ImportError:
    TAX_CSV_PATH = None
    TAX_JSON_PATH = None
    HAS_ONNX_EXPORT_DEPS = False


@unittest.skipUnless(HAS_ONNX_EXPORT_DEPS, 'requires torch, transformers, onnx, onnxruntime')
class TestV97OnnxExport(unittest.TestCase):
    def _build_tiny_model(self, arch_variant: str, hidden_size: int, num_heads: int, tmp_dir: str) -> XDataUnifiedModelV95:
        cfg = XLMRobertaConfig(
            vocab_size=256,
            hidden_size=hidden_size,
            num_hidden_layers=1,
            num_attention_heads=num_heads,
            intermediate_size=hidden_size * 2,
            max_position_embeddings=64,
            type_vocab_size=1,
        )
        cfg.save_pretrained(tmp_dir)
        vocab = load_taxonomy_vocab(TAX_CSV_PATH)
        return XDataUnifiedModelV95(
            tmp_dir,
            num_l2=len(vocab['l2_labels']),
            num_l1=len(vocab['l1_labels']),
            num_oot_protos=24,
            num_skill_cats=len(SKILL_CATEGORIES_V8),
            arch_variant=arch_variant,
            backbone_from_config=True,
            use_company_meta=True,
            enable_quality_flag=True,
        )

    def test_export_m4_and_m5_mixed_int8_parity_and_dynamic_shapes(self):
        vocab = load_taxonomy_vocab(TAX_CSV_PATH)
        fake_report = {
            'calibration_float64': {'t1': 1.19, 't2': 1.14, 'alpha': 0.0},
            'dev_calibration': {
                'dev_best_f1': {'thr_ascii': 0.0, 'thr_cjk': 0.25},
                'hybrid_gate_thr': 0.45,
                'sen_has_thr': 0.55,
                'ai_bias_dev': [0.0, -1.75, -0.5, -0.5],
                'qf_thr_dev': 0.1326,
            },
            'config_flags': {'backbone': 'intfloat/multilingual-e5-base'},
        }
        for arch, hidden, heads in (('m4_attn_routed', 384, 6), ('m5_base_native', 768, 12)):
            with tempfile.TemporaryDirectory() as tmp:
                cfg_dir = Path(tmp) / 'hf'
                cfg_dir.mkdir()
                out_dir = Path(tmp) / 'bundle'
                tok_json = Path(tmp) / 'tokenizer.json'
                tok_json.write_text('{"version":"1.0"}', encoding='utf-8')
                model = self._build_tiny_model(arch, hidden, heads, str(cfg_dir))

                from build_v97_acl_calibration import fit_acl_calibration

                num_l2 = len(vocab['l2_labels'])
                num_l1 = len(vocab['l1_labels'])
                rng = np.random.default_rng(7)
                role_dim = min(512, hidden) if arch == 'm5_base_native' else hidden
                acl_arrays, acl_meta = fit_acl_calibration(
                    rng.normal(size=(32, num_l2 + 1)),
                    rng.normal(size=(32, num_l1 + 1)),
                    rng.normal(size=(32, role_dim)),
                    rng.normal(size=(32, 18)),
                    np.array([i % num_l2 for i in range(28)] + [num_l2] * 4),
                    w_l2=model.role_head.w_l2.detach().numpy(),
                    w_oot=model.role_head.w_oot.detach().numpy(),
                    parent_l1_idx=vocab['parent_l1_idx'],
                )

                summary = export_v97_onnx_bundle(
                    model,
                    tok_json,
                    out_dir,
                    vocab=vocab,
                    taxonomy_json_path=TAX_JSON_PATH,
                    lexicon_path=None,
                    model_name='xdata-unified-onnx-v97',
                    onnx_filename='xdata_unified_v97_int8.onnx',
                    report=fake_report,
                    acl_calibration_arrays=acl_arrays,
                    acl_calibration_meta=acl_meta,
                )
                self.assertGreater(summary['quant_stats']['excluded_fp32_nodes'], 0)
                self.assertTrue(summary['quant_stats']['reduce_range'])
                q_proto = onnx.load(str(out_dir / 'xdata_unified_v97_int8.onnx'), load_external_data=False)
                q_inits = [
                    onnx.numpy_helper.to_array(init)
                    for init in q_proto.graph.initializer
                    if init.data_type == onnx.TensorProto.INT8 and init.name.endswith('_quantized')
                ]
                self.assertGreaterEqual(len(q_inits), 1)
                for q_arr in q_inits:
                    self.assertGreaterEqual(int(q_arr.min()), -64)
                    self.assertLessEqual(int(q_arr.max()), 64)
                self.assertTrue((out_dir / 'acl_calibration.npz').is_file())
                manifest = json.loads((out_dir / 'model_manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(manifest['schema_version'], 2)
                self.assertEqual(manifest['arch_variant'], arch)
                self.assertEqual(manifest['chunker_version'], 'v9_sp_dychunk')
                self.assertEqual(manifest['acl_calibration_file'], 'acl_calibration.npz')
                self.assertIn('0.08', manifest['calibration']['conformal']['quantiles'])
                self.assertIn('thr_95ret', manifest['osr_calibration'])
                self.assertEqual(manifest['calibration']['lzone_negated_idx'], 1)
                self.assertIn('thr_cjk', manifest['calibration'])
                self.assertIn('industry_labels', manifest['tier1_vocab'])

                sess = ort.InferenceSession(str(out_dir / 'xdata_unified_v97_int8.onnx'), providers=['CPUExecutionProvider'])
                for B, K, L, Lm in ((1, 3, 19, 10), (2, 1, 11, 6)):
                    feeds = {
                        'input_ids': np.full((B, K, L), 5, dtype=np.int64),
                        'attention_mask': np.ones((B, K, L), dtype=np.int64),
                        'is_title_mask': np.zeros((B, K, L), dtype=np.int64),
                        'is_body_mask': np.ones((B, K, L), dtype=np.int64),
                        'chunk_mask': np.ones((B, K), dtype=np.int64),
                        'has_title': np.ones((B,), dtype=np.float32),
                        'co_input_ids': np.full((B, Lm), 6, dtype=np.int64),
                        'co_attention_mask': np.ones((B, Lm), dtype=np.int64),
                        'ind_input_ids': np.full((B, Lm), 7, dtype=np.int64),
                        'ind_attention_mask': np.ones((B, Lm), dtype=np.int64),
                        'has_co': np.ones((B,), dtype=np.float32),
                        'has_ind_raw': np.ones((B,), dtype=np.float32),
                    }
                    outs = sess.run(None, feeds)
                    self.assertEqual(len(outs), 16)
                    self.assertEqual(outs[0].shape, (B, len(vocab['l2_labels']) + 1))
                    self.assertEqual(outs[4].shape, (B, 18))
                    self.assertEqual(outs[10].shape, (B, 3))
                    self.assertEqual(outs[14].shape, (B, K, L, hidden))
                    self.assertTrue(all(np.isfinite(arr).all() for arr in outs))

                if PIPELINES_ROOT.is_dir() and arch == 'm5_base_native':
                    from tokenizers import Tokenizer
                    from tokenizers.models import WordLevel
                    from tokenizers.pre_tokenizers import Whitespace
                    from xdata_pipeline.cleaning.local_unified_onnx import (
                        UnifiedOnnxCascade,
                    )

                    word_tok = Tokenizer(WordLevel(vocab={'[UNK]': 0, '<pad>': 1, 'query:': 2, '[title]': 3, '[body]': 4, 'Backend': 5, 'Engineer': 6, 'Python': 7}, unk_token='[UNK]'))
                    word_tok.pre_tokenizer = Whitespace()
                    word_tok.save(str(out_dir / 'tokenizer.json'))
                    cascade = UnifiedOnnxCascade(out_dir)
                    self.assertEqual(cascade.acl_calib_file, 'acl_calibration.npz')
                    self.assertIn('lw_precision', cascade.acl_weights)
                    preds = cascade.predict_unified_batch([{
                        'title': 'Backend Engineer',
                        'body': 'Python',
                        'company_name': 'ACME',
                        'industry_raw': 'Software',
                        'source': '104',
                    }])
                    self.assertEqual(len(preds), 1)
                    self.assertIn('conformal_set', preds[0])
                    self.assertIn('hybrid_osr', preds[0])
                    self.assertIn('acl_priority_score', preds[0])


class TestV97FlywheelExtensions(unittest.TestCase):
    def test_silver_poison_guard_masks_sparse_and_noisy_skills(self):
        long_body = '負責建立並維護大型企業ERP系統與資料管線，並與跨部門團隊協作優化系統架構。' * 10
        sparse_silver = {
            'supervision_tier': 'SILVER_VERIFIED',
            'teacher_role_id': 'backend_engineer',
            'body': long_body,
            'teacher_skills': [{'term': 'ERP', 'assertion': 'required'}],
        }
        m_sparse = compute_eligible_heads_mask(sparse_silver)
        self.assertTrue(m_sparse['role_supervise'])
        self.assertFalse(m_sparse['skill_pos_supervise'])
        self.assertTrue(m_sparse['skill_neg_supervise'])

        noisy_cjk_silver = {
            'supervision_tier': 'SILVER_VERIFIED',
            'teacher_role_id': 'backend_engineer',
            'body': long_body,
            'teacher_skills': [
                {'term': 'Python', 'assertion': 'required'},
                {'term': 'SQL', 'assertion': 'required'},
                {'term': 'Docker', 'assertion': 'required'},
                {'term': 'Kubernetes', 'assertion': 'required'},
                {'term': '溝通能力', 'assertion': 'mentioned'},
            ],
        }
        self.assertFalse(compute_eligible_heads_mask(noisy_cjk_silver)['skill_pos_supervise'])

        dense_clean_silver = {
            'supervision_tier': 'SILVER_VERIFIED',
            'teacher_role_id': 'backend_engineer',
            'body': long_body,
            'teacher_skills': [
                {'term': 'Python', 'assertion': 'required'},
                {'term': 'PostgreSQL', 'assertion': 'required'},
                {'term': 'Docker', 'assertion': 'required'},
                {'term': 'Kubernetes', 'assertion': 'preferred'},
                {'term': '資料管線', 'assertion': 'mentioned'},
            ],
        }
        self.assertTrue(compute_eligible_heads_mask(dense_clean_silver)['skill_pos_supervise'])
        self.assertTrue(compute_eligible_heads_mask({'supervision_tier': 'GOLD_HUMAN', 'body': long_body})['skill_pos_supervise'])

    def test_partition_sidecar_and_eight_gate_promotion(self):
        fw = ActiveLearningFlywheel(
            locked_holdout_companies={'Holdout Tech Co., Ltd.'},
            existing_train_counts=Counter({'backend_engineer': 500, 'patent_ip_specialist': 9}),
            max_per_company_per_cycle=2,
        )
        records = [
            {'job_id': 'g1', 'supervision_tier': 'GREEN_AUTO', 'company_name': 'Alpha', 'title': 'A', 'body': 'Python'},
            {'job_id': 'h1', 'supervision_tier': 'SILVER_VERIFIED', 'company_name': 'Holdout Tech', 'title': 'B', 'body': 'Java'},
            {'job_id': 'q1', 'supervision_tier': 'QF_QUARANTINE', 'company_name': 'Beta', 'title': '404 Not Found', 'body': 'Redirect'},
            {
                'job_id': 's1',
                'supervision_tier': 'SILVER_VERIFIED',
                'company_name': 'Gamma',
                'title': 'Backend',
                'body': 'Python PostgreSQL Docker Kubernetes Terraform AWS',
                'teacher_resolution': {'teacher_l2': 'backend_engineer', 'extracted_skill_count': 6},
                'al_uncertainty': {'role_margin_unc': 0.7, 'ind_unc': 0.2, 'oot_border': 0.3, 'cjk_grey_spans': 2},
            },
            {
                'job_id': 'd1',
                'supervision_tier': 'SILVER_DISAGREE_OR_SPARSE',
                'company_name': 'Delta',
                'title': 'Patent AI',
                'body': 'Draft patent claims for ML accelerator hardware circuits ' * 3,
                'local_predictions': {'pred_l2': 'patent_ip_specialist', 'p_top1': 0.55, 'p_top2': 0.40},
                'teacher_resolution': {'teacher_l2': 'hardware_engineer', 'local_teacher_disagreed': True},
                'al_uncertainty': {'role_margin_unc': 0.85, 'ind_unc': 0.5, 'oot_border': 0.4, 'cjk_grey_spans': 3},
                'z_doc': [1.0, 0.0, 0.0, 0.0],
            },
            {
                'job_id': 'd2',
                'supervision_tier': 'SILVER_DISAGREE_OR_SPARSE',
                'company_name': 'Epsilon',
                'title': 'IP Circuit Specialist',
                'body': 'Prosecute semiconductor patent filings and chip verification ' * 3,
                'local_predictions': {'pred_l2': 'patent_ip_specialist', 'p_top1': 0.52, 'p_top2': 0.44},
                'teacher_resolution': {'teacher_l2': 'hardware_engineer', 'local_teacher_disagreed': True},
                'al_uncertainty': {'role_margin_unc': 0.82, 'ind_unc': 0.4, 'oot_border': 0.3, 'cjk_grey_spans': 1},
                'z_doc': [0.99, 0.01, 0.0, 0.0],  # cosine redundant with d1 -> filtered
            },
        ]
        res = fw.partition_sidecar_supervision(records, human_budget_n=10, z_doc_cosine_threshold=0.92)
        self.assertEqual([r['job_id'] for r in res['auto_distill_train']], ['s1'])
        self.assertEqual([r['job_id'] for r in res['human_review_queue']], ['d1'])
        self.assertEqual([r['job_id'] for r in res['qf_anomaly_pool']], ['q1'])
        self.assertEqual(res['stats']['dropped_reasons']['green_self_excluded'], 1)
        self.assertEqual(res['stats']['dropped_reasons']['locked_holdout_company'], 1)
        self.assertEqual(res['stats']['dropped_reasons']['z_doc_redundant'], 1)

        prod = {
            'l2_acc': 0.855, 'l2_macro_f1': 0.773, 'new18_l2_acc': 0.930, 'cjk_skill_r': 0.620,
            'oot_auroc': 0.880, 'negated_leak_rate': 0.002, 'ece': 0.020,
            'industry_mf1': 0.658, 'seniority_mf1': 0.747, 'manager_mf1': 0.722, 'ai_mf1': 0.762, 'hybrid_set_f1': 0.828,
        }
        good = {**prod, 'l2_acc': 0.865, 'verbatim_hallucinations': 0, 'cpu_p95_ms': 95.0}
        self.assertTrue(verify_eight_gate_promotion(prod, good).passed)
        self.assertFalse(verify_eight_gate_promotion(prod, {**good, 'seniority_mf1': 0.700}).passed)
        self.assertFalse(verify_eight_gate_promotion(prod, {**good, 'cpu_p95_ms': 140.0}).passed)
        self.assertFalse(verify_eight_gate_promotion(prod, {**good, 'verbatim_hallucinations': 1}).passed)

    def test_stale_loop_var_z_doc_isolation_and_live_al_sidecar_schema(self):
        fw = ActiveLearningFlywheel(
            locked_holdout_companies=set(),
            existing_train_counts=Counter({'backend_engineer': 100}),
            max_per_company_per_cycle=2,
        )
        # First two review items have orthogonal local_predictions.z_doc; LAST item has [0,1,0,0].
        # Previously, Loop 3 read stale `loc` from the last item and falsely collapsed orthogonal items.
        records = [
            {
                'job_id': 'rev-1',
                'supervision_tier': 'SILVER_DISAGREE_OR_SPARSE',
                'company_name': 'Alpha',
                'title': 'Role Alpha',
                'body': 'Python Go Kubernetes cloud platform services ' * 3,
                'local_predictions': {'pred_l2': 'backend_engineer', 'p_top1': 0.55, 'p_top2': 0.40, 'z_doc': [1.0, 0.0, 0.0, 0.0]},
                'teacher_resolution': {'teacher_l2': 'software_engineer', 'local_teacher_disagreed': True},
                'al_uncertainty': {'role_margin_unc': 0.90},
            },
            {
                'job_id': 'rev-2',
                'supervision_tier': 'SILVER_DISAGREE_OR_SPARSE',
                'company_name': 'Beta',
                'title': 'Role Beta',
                'body': 'React TypeScript CSS GraphQL web frontend ' * 3,
                'local_predictions': {'pred_l2': 'frontend_engineer', 'p_top1': 0.52, 'p_top2': 0.41, 'z_doc': [0.0, 0.0, 1.0, 0.0]},
                'teacher_resolution': {'teacher_l2': 'fullstack_engineer', 'local_teacher_disagreed': True},
                'al_uncertainty': {'role_margin_unc': 0.85},
            },
            {
                'job_id': 'tail-last',
                'supervision_tier': 'SILVER_VERIFIED',
                'company_name': 'Gamma',
                'title': 'Role Gamma',
                'body': 'Java Spring Kafka microservices MySQL Docker Kubernetes AWS ' * 3,
                'local_predictions': {'pred_l2': 'backend_engineer', 'p_top1': 0.90, 'p_top2': 0.05, 'z_doc': [0.0, 1.0, 0.0, 0.0]},
                'teacher_resolution': {'teacher_l2': 'backend_engineer', 'extracted_skill_count': 6},
                'al_uncertainty': {'role_margin_unc': 0.40},
            },
        ]
        res = fw.partition_sidecar_supervision(records, human_budget_n=10, z_doc_cosine_threshold=0.92)
        self.assertEqual(len(res['human_review_queue']), 2)
        self.assertNotIn('z_doc_redundant', res['stats']['dropped_reasons'])

        # Verify live V9.7 ALSidecarLedger lowercase schema partitioning + eligible heads mask
        long_jd = '負責分散式高併發後端 API 與資料管線架構設計及雲端維運。' * 10
        live_records = [
            {
                'record_id': 'live-silver',
                'supervision_tier': 'silver_teacher',
                'teacher_source': 'gemini_decisions',
                'teacher_disagreed': False,
                'company_name': 'LiveCo1',
                'title': 'Backend Engineer',
                'body': long_jd,
                'local_pred': {'role_id': 'backend_engineer', 'l2_confidence': 0.72, 'margin': 0.40},
                'teacher_answers': {'role': {'answer': 'backend_engineer', 'score': 0.95, 'confidence': 0.93}},
                'teacher_skills': [
                    {'term': 'Python', 'assertion': 'required'},
                    {'term': 'FastAPI', 'assertion': 'required'},
                    {'term': 'PostgreSQL', 'assertion': 'required'},
                    {'term': 'Docker', 'assertion': 'preferred'},
                    {'term': 'Kubernetes', 'assertion': 'mentioned'},
                ],
                'al_composite_score': 0.60,
            },
            {
                'record_id': 'live-hvc',
                'supervision_tier': 'high_value_correction',
                'teacher_source': 'gemini_decisions',
                'teacher_disagreed': True,
                'company_name': 'LiveCo2',
                'title': 'SRE / Platform',
                'body': 'Kubernetes Terraform Prometheus Grafana SRE architecture operations ' * 3,
                'local_pred': {'role_id': 'devops_engineer', 'l2_confidence': 0.51, 'margin': 0.08, 'z_doc': [1.0, 0.0, 0.0]},
                'teacher_answers': {'role': {'answer': 'sre', 'score': 0.92, 'confidence': 0.90}},
                'al_composite_score': 0.88,
            },
            {
                'record_id': 'live-qf',
                'supervision_tier': 'quarantine_audit',
                'teacher_source': 'none',
                'company_name': 'LiveCo3',
                'title': 'Redirect Notice',
                'body': 'Page expired or invalid job post.',
            },
            {
                'record_id': 'live-self',
                'supervision_tier': 'local_self_unverified',
                'teacher_source': 'none',
                'company_name': 'LiveCo4',
                'title': 'Unverified Item',
                'body': 'Ambiguous local item awaiting human or teacher audit.',
            },
        ]
        live_res = fw.partition_sidecar_supervision(live_records, human_budget_n=10)
        self.assertEqual([r['record_id'] for r in live_res['auto_distill_train']], ['live-silver'])
        self.assertTrue(live_res['auto_distill_train'][0]['eligible_heads_mask']['role_supervise'])
        self.assertTrue(live_res['auto_distill_train'][0]['eligible_heads_mask']['skill_pos_supervise'])
        self.assertEqual([r['record_id'] for r in live_res['human_review_queue']], ['live-hvc'])
        self.assertEqual([r['record_id'] for r in live_res['qf_anomaly_pool']], ['live-qf'])
        self.assertEqual(live_res['stats']['dropped_reasons']['self_unverified'], 1)
        self.assertFalse(compute_eligible_heads_mask(live_records[3])['role_supervise'])


if __name__ == '__main__':
    unittest.main()
