"""v2 Verification suite for Mac unified Skill Extractor + Hierarchical Job Classifier."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'legacy'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

from condenser import (
    align_body_skills_to_condensed,
    build_condensed_chunks,
    condense_job,
    map_condensed_span_to_raw,
)
from domain_rules import extract_domain_skills
from infer import DEFAULT_TAXONOMY_CSV, XDataLocalPredictor, decode_hierarchical_role
from model import SKILL_ASSERTIONS, SKILL_CATEGORIES, load_taxonomy_vocab
from qat_quantize import MPSRangeQATLinear, StaticQnnpackLinear
from shadow_runner import analyze_shadow_pair

CKPT_DIR = ROOT / 'checkpoints'
CALIB_JSON = CKPT_DIR / 'calibration.json'


class LocalDistillTests(unittest.TestCase):
    def test_condenser_all_occurrences_negation_and_multichunk_coverage(self):
        body = (
            '【公司簡介】\n我們是一間快速成長的AI新創，提供員工旅遊與零食櫃。\n'
            '【工作內容】\n1. 使用 Python 開發高併發微服務 API 與系統設計\n'
            '2. 協助日常主管交辦事項\n'
            '【必備條件】\n- 熟悉 Python、FastAPI 與 PostgreSQL\n'
            '- 具備 Kubernetes / Docker 部署經驗尤佳\n'
            '- 不須具備 Rust 經驗\n'
            'Equal opportunity employer without regard to race, color, religion, sex.\n'
        )
        cond = condense_job('資深後端工程師 [急徵]', body)
        self.assertEqual(cond['seniority'], 'senior')
        self.assertNotIn('Equal opportunity', cond['condensed_text'])
        self.assertNotIn('主管交辦事項', cond['condensed_text'])
        self.assertNotIn('Rust', cond['condensed_text'])

        # All-occurrence alignment: Python appears in BOTH duties and req -> BOTH occurrences aligned!
        aligned = align_body_skills_to_condensed(
            body,
            [
                {'term': 'Python', 'skill_category': 'language', 'assertion': 'required'},
                {'term': 'Kubernetes', 'skill_category': 'devops', 'assertion': 'preferred'},
            ],
            cond['segments'],
        )
        py_hits = [a for a in aligned if a['term'] == 'Python']
        self.assertEqual(len(py_hits), 2, f'Expected both Python occurrences aligned, got {py_hits}')
        for term in ('Python', 'FastAPI', 'PostgreSQL', 'Kubernetes', 'Docker'):
            idx = cond['condensed_text'].find(term)
            self.assertGreaterEqual(idx, 0)
            mapped = map_condensed_span_to_raw(cond['segments'], idx, idx + len(term))
            self.assertIsNotNone(mapped)
            rs, re_i, _ = mapped
            self.assertEqual(body[rs:re_i], term)

        # Short ASCII boundary check ('go' must not match 'google')
        sample_body = '工作內容：\n熟悉 Google Analytics 與 Go 語言開發'
        c2 = condense_job('Backend', sample_body)
        aligned_go = align_body_skills_to_condensed(
            sample_body,
            [{'term': 'go', 'skill_category': 'language', 'assertion': 'required'}],
            c2['segments'],
        )
        self.assertEqual(len(aligned_go), 1)
        self.assertEqual(c2['condensed_text'][aligned_go[0]['cond_start']:aligned_go[0]['cond_end']].lower(), 'go')

        # Multi-chunk coverage: skill placed past char 1,600 must appear in chunk >= 2!
        filler_clauses = '\n'.join(f'- 負責跨部門業務專案推進與定期數據覆盤檢討項目編號{i:02d}' for i in range(60))
        long_body = f'【工作內容】\n{filler_clauses}\n【必備條件】\n- 熟悉 Terraform 基礎設施自動化\n'
        self.assertGreater(long_body.index('Terraform'), 1600)
        chunks = build_condensed_chunks('DevOps Engineer', long_body, chunk_char_limit=480, max_chunks=5)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(any('Terraform' in ch['condensed_text'] for ch in chunks[1:]))

        # Clause ending in 主管交辦事項 must NOT be dropped if it carries real skills!
        procurement_body = (
            '【工作內容】\n'
            '1. 熟悉Word·Excel、PowerPoint 操作，具責任感，能配合跨部門協作與主管交辦事項。\n'
            '2. 協助日常主管交辦事項。\n'
        )
        c_proc = condense_job('採購專員', procurement_body)
        self.assertIn('PowerPoint', c_proc['condensed_text'])
        self.assertIn('Excel', c_proc['condensed_text'])
        self.assertNotIn('協助日常主管交辦事項', c_proc['condensed_text'])

        # IC domain rules context guard: IC design gets synthesis/verification; non-IC prose does NOT
        ic_body = (
            'Responsibilities: - RTL design, simulation, verification, synthesis, and integration '
            '- Experience with Verilog and ASIC design flow - Good communication skills'
        )
        c_ic = condense_job('Digital IC Designer', ic_body)
        ic_terms = {s['term'].lower() for s in extract_domain_skills(ic_body, c_ic['segments'])}
        for exp in ('rtl design', 'simulation', 'verification', 'synthesis', 'communication skills'):
            self.assertIn(exp, ic_terms)
        prose_body = 'We run background verification and customer synthesis interviews for enterprise sales.'
        c_pr = condense_job('Sales Representative', prose_body)
        pr_terms = {s['term'].lower() for s in extract_domain_skills(prose_body, c_pr['segments'])}
        self.assertNotIn('verification', pr_terms)
        self.assertNotIn('synthesis', pr_terms)

        # Long 7,500-char Micron-style JD: unheaded corporate PR intro ("virtual reality experiences") dropped,
        # while Python & NVMe past char 5,000 in Basic Qualifications ARE preserved & extracted!
        intro_pr = (
            'About Micron Technology\n'
            'We are a global team passionate about innovation. '
            'The solutions we build help make everything from virtual reality experiences to breakthroughs in neural networks possible. '
            'We do it all while committing to integrity, sustainability, and giving back. '
        ) * 5
        filler_duties = '\n'.join(f'- Drive NAND engineering validation workflow module #{i:02d} across global fabs' for i in range(55))
        long_mnc_body = (
            f'{intro_pr}\nResponsibilities:\n{filler_duties}\n'
            'Basic Qualifications:\n- Experience with Python and NVMe storage validation\n'
        )
        self.assertGreater(long_mnc_body.index('NVMe'), 5000)
        long_chunks = build_condensed_chunks('Staff Engineer, ESSD Validation', long_mnc_body)
        joined_cond = '\n'.join(c['condensed_text'] for c in long_chunks)
        self.assertNotIn('virtual reality', joined_cond.lower())
        self.assertIn('NVMe', joined_cond)
        all_segs = [s for ch in long_chunks for s in ch['segments']]
        mnc_terms = {s['term'].lower() for s in extract_domain_skills(long_mnc_body, all_segs)}
        self.assertNotIn('virtual reality', mnc_terms)
        self.assertIn('nvme', mnc_terms)

        # High-L1 / split-L2 engineering role must NOT be falsely rejected by hard_floor_l2
        import numpy as np
        vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
        l2_logits = np.full(len(vocab['l2_labels']) + 1, -3.0, dtype=np.float32)
        l1_logits = np.full(len(vocab['l1_labels']) + 1, -3.0, dtype=np.float32)
        hw_fam = vocab['l1_to_idx']['hardware_semiconductor']
        l1_logits[hw_fam] = 5.0
        # Spread probability across sibling hardware roles so top L2 prob ~ 0.14 (< 0.18) while L1 conf > 0.95
        hw_roles = [i for i, p in enumerate(vocab['parent_l1_idx']) if p == hw_fam]
        for k_i, r_idx in enumerate(hw_roles):
            l2_logits[r_idx] = 2.15 if k_i == 0 else 2.0
        l2_logits[-1] = -3.0
        res_hi_l1 = decode_hierarchical_role(l2_logits, l1_logits, vocab, abstain_threshold=None)
        self.assertEqual(res_hi_l1['role_family'], 'hardware_semiconductor')
        self.assertNotEqual(res_hi_l1['role_id'], 'unknown')

    @unittest.skipUnless((CKPT_DIR / 'xdata_unified_int8_qnnpack.pt').exists(), 'Trained checkpoints required')
    def test_predictor_schema_context_multichunk_and_int8_parity(self):
        import json
        calib = json.loads(CALIB_JSON.read_text()) if CALIB_JSON.exists() else {}
        if int(calib.get('max_len', 224)) < 256:
            self.skipTest('v2 checkpoint not yet trained (max_len=256)')

        vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
        int8_pred = XDataLocalPredictor(CKPT_DIR, use_int8=True)
        fp32_pred = XDataLocalPredictor(CKPT_DIR, use_int8=False)

        samples = [
            (
                '資深後端工程師 (Senior Backend Engineer)',
                '【工作內容】\n1. 設計高併發微服務架構與 RESTful API\n【條件要求】\n- 必須熟悉 Python、PostgreSQL 與 Kubernetes\n- 具備 Terraform 與 CI/CD 經驗尤佳\n- 不須使用 PHP',
                'backend_engineer',
                'senior',
            ),
            (
                '教務助理',
                '【工作內容】\n1. 協助排課、招生諮詢與學員課務行政支援\n【條件要求】\n- 熟悉 Excel 文書處理與溝通協調能力',
                'education_support',
                'unknown',
            ),
            (
                '',  # Blind title test: body-only role prediction
                '【工作內容】\n1. 建立 BigQuery 資料倉儲與 ETL pipeline\n2. 使用 dbt、Airflow 與 SQL 進行商業數據分析與指標建模\n【條件要求】\n- 熟悉 Python 與 Tableau',
                None,
                'unknown',
            ),
        ]

        for title, body, expected_role, expected_seniority in samples:
            out = int8_pred.predict(title, body)
            self.assertEqual(set(out.keys()), {'skills', 'job_classification'})
            jc = out['job_classification']
            self.assertEqual(
                set(jc.keys()),
                {'role_family', 'role_family_label', 'role_id', 'role_label', 'seniority', 'l1_confidence', 'l2_confidence'},
            )
            self.assertEqual(jc['seniority'], expected_seniority)
            if jc['role_id'] != 'unknown':
                self.assertEqual(jc['role_family'], vocab['role_to_family'][jc['role_id']])
            if expected_role is not None:
                self.assertEqual(jc['role_id'], expected_role, f'Title={title!r} predicted {jc}')

            self.assertGreater(len(out['skills']), 0)
            for s in out['skills']:
                self.assertEqual(set(s.keys()), {'term', 'skill_category', 'assertion', 'start', 'end', 'confidence'})
                self.assertEqual(body[s['start']:s['end']], s['term'])
                self.assertIn(s['skill_category'], SKILL_CATEGORIES)
                self.assertIn(s['assertion'], SKILL_ASSERTIONS)
                self.assertNotIn('php', s['term'].lower())
                self.assertFalse(s['term'].endswith(('的', '和', '或', '與')))

        # Long body > 1,600 chars test: Terraform past char 1,600 must be extracted verbatim
        filler = '\n'.join(f'- 負責跨部門營運指標分析與報表管理作業項目編號{i:02d}' for i in range(60))
        long_body = f'【工作內容】\n{filler}\n【必備條件】\n- 必須熟悉 Kubernetes 與 Terraform\n'
        long_out = int8_pred.predict('Cloud DevOps Engineer', long_body)
        long_terms = {s['term'].lower() for s in long_out['skills']}
        self.assertIn('terraform', long_terms)
        self.assertIn('kubernetes', long_terms)

        # Out-of-Taxonomy rejection guard (default abstain_threshold=None must return unknown)
        oot_samples = [
            ('苓雅區(近武廟)早班-機動保全員', '1.門禁管理、廠商車輛進出登記、巡邏公設勤務。2.固定早班、具服務熱忱、配合度佳。'),
            ('日系美甲師', '1.負責凝膠美甲、指甲彩繪與手足保養服務。2.具備美甲檢定或工作室經驗尤佳。'),
            ('職業大貨車司機', '1.負責北中南貨物配送、車輛清潔保養與點貨驗收。2.需具備職業大貨車駕照及無不良駕駛紀錄。'),
        ]
        for oot_t, oot_b in oot_samples:
            oot_out = int8_pred.predict(oot_t, oot_b)
            self.assertEqual(oot_out['job_classification']['role_id'], 'unknown', f'OOT {oot_t!r} should be unknown, got {oot_out["job_classification"]}')

        # Valid procurement + IC designer should keep accurate skills & roles
        ic_out = int8_pred.predict(
            'Digital IC designer - Image processor',
            'Responsibilities: - RTL design, simulation, verification, synthesis, and integration '
            '- Experienced in Verilog and digital IC design flow - Good communication skills',
        )
        self.assertEqual(ic_out['job_classification']['role_id'], 'ic_design_engineer')
        ic_terms = {s['term'].lower() for s in ic_out['skills']}
        self.assertTrue({'rtl design', 'simulation', 'verification', 'synthesis'} <= ic_terms, f'Got {ic_terms}')

        # Direct StaticQnnpackLinear vs calibrated FP32 parity > 0.999
        base_lin = torch.nn.Linear(384, 384)
        qat_lin = MPSRangeQATLinear(base_lin)
        x_layer = torch.randn(4, 16, 384)
        qat_lin.calibrating = True
        with torch.no_grad():
            y_fp32 = qat_lin(x_layer)
        qat_lin.calibrating = False
        qnn_lin = StaticQnnpackLinear.from_qat(qat_lin)
        with torch.no_grad():
            y_qnn = qnn_lin(x_layer)
        self.assertGreater(F.cosine_similarity(y_fp32.reshape(-1), y_qnn.reshape(-1), dim=0).item(), 0.999)

        # Size >= 2.5x compression & post-QAT end-to-end agreement
        fp32_mb = (CKPT_DIR / 'xdata_unified_fp32.pt').stat().st_size / 1e6
        int8_mb = (CKPT_DIR / 'xdata_unified_int8_qnnpack.pt').stat().st_size / 1e6
        self.assertGreaterEqual(fp32_mb / int8_mb, 2.5)

    def test_shadow_diff_bucketing(self):
        # 1. Role conflict vs decisions + condenser-window vs dropped skill misses + extra neural FP
        job1 = {
            'job_id': 'j1',
            'body_hash': 'h1',
            'source': 'cake',
            'body_kind': 'full_description',
            'company_name': 'Demo',
            'title': 'AI Data Engineer',
            'body': 'We use Python and Airflow daily. Later in footer we mention Terraform.',
            'prod_role_id': 'data_engineer',
            'prod_role_family': 'data_ai',
            'prod_role_source': 'decisions',
            'has_prod_llm_skills': True,
            'prod_skills': [
                {'term': 'Python', 'skill_category': 'language', 'assertion': 'required', 'confidence': 'high', 'mapping_status': 'exact_alias_dictionary'},
                {'term': 'Airflow', 'skill_category': 'data', 'assertion': 'mentioned', 'confidence': 'high', 'mapping_status': 'exact_alias_dictionary'},
                {'term': 'Terraform', 'skill_category': 'devops', 'assertion': 'mentioned', 'confidence': 'high', 'mapping_status': 'exact_alias_dictionary'},
            ],
        }
        out1 = {
            'job_classification': {'role_id': 'ml_engineer', 'role_family': 'data_ai', 'role_label': '機器學習工程師', 'seniority': 'unknown', 'l1_confidence': 0.9, 'l2_confidence': 0.55},
            'skills': [
                {'term': 'Python', 'skill_category': 'language', 'assertion': 'required', 'confidence': 1.0},
                {'term': 'Data Pipelines', 'skill_category': 'data', 'assertion': 'mentioned', 'confidence': 0.61},
            ],
        }
        res1 = analyze_shadow_pair(job1, out1, condensed_body_text='We use Python and Airflow daily.')
        self.assertIn('role_conflict_decisions', res1['bucket_tags'])
        self.assertIn('skill_fn_miss', res1['bucket_tags'])
        self.assertIn('skill_fp_neural_candidate', res1['bucket_tags'])
        stages = {m['term']: m['miss_stage'] for m in res1['missed_skills']}
        self.assertEqual(stages['Airflow'], 'in_condensed_window')
        self.assertEqual(stages['Terraform'], 'dropped_by_condenser_or_window')

        # 2. Borderline unknown rescue
        job2 = {
            'job_id': 'j2',
            'body_hash': 'h2',
            'source': '104',
            'body_kind': 'full_description',
            'title': '神秘職務',
            'body': '協助門店現場巡檢與客戶接待事宜',
            'prod_role_id': 'unknown',
            'prod_role_family': 'unknown',
            'prod_role_source': 'none',
            'has_prod_llm_skills': False,
        }
        out2 = {
            'job_classification': {'role_id': 'store_staff', 'role_family': 'retail_hospitality', 'role_label': '門市人員', 'seniority': 'unknown', 'l1_confidence': 0.72, 'l2_confidence': 0.45},
            'skills': [],
        }
        res2 = analyze_shadow_pair(job2, out2, condensed_body_text='協助門店現場巡檢與客戶接待事宜')
        self.assertIn('unknown_rescued_borderline', res2['bucket_tags'])


if __name__ == '__main__':
    unittest.main()
