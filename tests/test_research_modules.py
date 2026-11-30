"""Unit tests for Active Learning Flywheel, Golden Dataset validator/IAA, and V9 RoPE toggle."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT / 'experiments'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from active_learning.flywheel_sampler import ActiveLearningFlywheel, verify_six_gate_promotion

try:
    from golden_eval.score_golden import compute_role_iaa, validate_annotations
    from train_v8 import V4_TAX_CSV_PATH

    HAS_GOLDEN_EVAL = V4_TAX_CSV_PATH.is_file()
except ImportError:
    compute_role_iaa = None
    validate_annotations = None
    HAS_GOLDEN_EVAL = False


class TestActiveLearningFlywheel(unittest.TestCase):
    def test_guards_and_diversity_cap(self):
        fw = ActiveLearningFlywheel(
            locked_holdout_companies={'Secret Holdout Co., Ltd.'},
            existing_train_counts=Counter({'backend_engineer': 300, 'patent_ip_specialist': 12}),
            max_per_company_per_cycle=2,
        )
        cands = [
            # Should be dropped: self-trained green prediction
            {'job_id': '1', 'label_source': 'local_green', 'company_name': 'Acme', 'title': 'BE', 'body': 'Python API'},
            # Should be dropped: locked holdout company
            {'job_id': '2', 'label_source': 'gemini_decision_1', 'company_name': 'Secret Holdout', 'title': 'Patent', 'body': 'Patent law'},
            # Valid diverse candidates from same company (max 2 kept, 3rd dropped by diversity cap)
            {'job_id': '3', 'label_source': 'gemini_decision_1', 'company_name': 'Beta Corp', 'title': 'Patent Engineer A', 'body': 'Patent prosecution & USPTO claims drafting ' * 4, 'local_p_top1': 0.51, 'local_p_top2': 0.45, 'local_pred_role': 'patent_ip_specialist'},
            {'job_id': '4', 'label_source': 'gemini_decision_1', 'company_name': 'Beta Corp', 'title': 'QA Automation B', 'body': 'Playwright Selenium CI pipeline regression testing ' * 4, 'local_p_top1': 0.55, 'local_p_top2': 0.40, 'local_pred_role': 'qa_engineer'},
            {'job_id': '5', 'label_source': 'gemini_decision_1', 'company_name': 'Beta Corp', 'title': 'Frontend Dev C', 'body': 'React Next.js TypeScript Tailwind CSS design system ' * 4, 'local_p_top1': 0.60, 'local_p_top2': 0.35, 'local_pred_role': 'frontend_engineer'},
            # Near-duplicate of #3 from another company -> dropped by SimHash
            {'job_id': '6', 'label_source': 'gemini_decision_1', 'company_name': 'Gamma Inc', 'title': 'Patent Engineer A', 'body': 'Patent prosecution & USPTO claims drafting ' * 4, 'local_p_top1': 0.51, 'local_p_top2': 0.45, 'local_pred_role': 'patent_ip_specialist'},
        ]
        selected, stats = fw.select_cycle_batch(cands, budget_n=10)
        self.assertEqual(len(selected), 2)
        self.assertEqual(stats['dropped_reasons']['non_teacher_source'], 1)
        self.assertEqual(stats['dropped_reasons']['locked_holdout_company'], 1)
        self.assertEqual(stats['dropped_reasons']['company_diversity_cap'], 1)
        self.assertEqual(stats['dropped_reasons']['simhash_near_dup'], 1)

    def test_six_gate_promotion_contract(self):
        prod = {'l2_acc': 0.890, 'l2_macro_f1': 0.888, 'new18_l2_acc': 0.931, 'cjk_skill_r': 0.287, 'oot_auroc': 0.850, 'negated_leak_rate': 0.005, 'ece': 0.022}
        good = {'l2_acc': 0.895, 'l2_macro_f1': 0.897, 'new18_l2_acc': 0.945, 'cjk_skill_r': 0.310, 'oot_auroc': 0.870, 'negated_leak_rate': 0.004, 'ece': 0.021}
        bad = dict(good, negated_leak_rate=0.030)
        self.assertTrue(verify_six_gate_promotion(prod, good).passed)
        self.assertFalse(verify_six_gate_promotion(prod, bad).passed)


@unittest.skipUnless(HAS_GOLDEN_EVAL, 'requires torch, transformers, sklearn, and xdata_pipeline')
class TestGoldenScoring(unittest.TestCase):
    def test_validate_and_iaa(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_a = Path(tmp) / 'a.csv'
            p_b = Path(tmp) / 'b.csv'
            p_sk = Path(tmp) / 'sk.csv'
            for p, rows in (
                (p_a, [('GOLD-0001', 'software', 'backend_engineer', 'NO'), ('GOLD-0002', 'unknown', 'unknown', 'YES')]),
                (p_b, [('GOLD-0001', 'software', 'backend_engineer', 'NO'), ('GOLD-0002', 'unknown', 'unknown', 'YES')]),
            ):
                with p.open('w', encoding='utf-8-sig', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['golden_id', 'l1_family_gold', 'l2_role_id_gold', 'is_oot_gold'])
                    w.writerows(rows)
            iaa = compute_role_iaa(p_a, p_b)
            self.assertEqual(iaa['l2_cohens_kappa'], 1.0)
            self.assertEqual(iaa['disagreement_count'], 0)

            with p_sk.open('w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f)
                w.writerow(['golden_id', 'body', 'gold_skills_json'])
                w.writerow(['GOLD-0001', '需要 Python 與 財務報表分析', json.dumps([
                    {'term': 'Python', 'skill_category': 'programming_language', 'assertion': 'required'},
                    {'term': '財務報表分析', 'skill_category': 'finance_legal', 'assertion': 'required'},
                ], ensure_ascii=False)])
            vr = validate_annotations(p_a, p_sk)
            self.assertTrue(vr['valid'], vr)


if __name__ == '__main__':
    unittest.main()
