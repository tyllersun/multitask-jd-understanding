import gzip
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / 'src'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from active_learning.flywheel_sampler import ActiveLearningFlywheel, KgCompanyResolver
from build_v97_acl_calibration import (
    build_role_skill_pmi_matrix,
    compute_lexicon_skill_osr_features,
    fit_acl_calibration,
)


def _write_sample_kg_lookup(path: Path) -> Path:
    payload = {
        'schema_version': 1,
        'kg_version': 'v5.1-test',
        'exact_map': {
            '緯創資通股份有限公司': 'cid_wistron',
            'Wistron 緯創資通': 'cid_wistron',
            'Wiwynn': 'cid_wiwynn',
            '經緯智慧人才顧問股份有限公司': 'cid_agency',
            'Kelly Services': 'cid_agency',
        },
        'norm_map': {
            'wistron緯創資通': 'cid_wistron',
        },
        'basic_map': {},
        'company_group': {
            'cid_wistron': 'grp_wistron',
            'cid_wiwynn': 'grp_wistron',
        },
        'agency_company_ids': ['cid_agency'],
    }
    path.write_bytes(gzip.compress(json.dumps(payload, ensure_ascii=False).encode('utf-8')))
    return path


class KgAclEnhancementsTests(unittest.TestCase):
    def test_kg_resolver_fails_open_when_missing(self):
        self.assertTrue(KgCompanyResolver.from_file(None).is_empty)
        self.assertTrue(KgCompanyResolver.from_file('/tmp/does-not-exist-kg.json.gz').is_empty)

    def test_flywheel_blocks_cross_source_alias_and_group_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            lookup_path = _write_sample_kg_lookup(Path(tmp) / 'kg_acl_lookup.json.gz')
            resolver = KgCompanyResolver.from_file(lookup_path)
            flywheel = ActiveLearningFlywheel(
                locked_holdout_companies={'緯創資通股份有限公司', '經緯智慧人才顧問股份有限公司'},
                existing_train_counts=Counter({'backend_engineer': 100}),
                max_per_company_per_cycle=1,
                kg_resolver=resolver,
            )
            candidates = [
                {
                    'company_name': 'Wistron 緯創資通',
                    'title': 'Software Engineer',
                    'body': 'Python Kubernetes Docker FastAPI SQL Git ' * 10,
                    'label_source': 'human_golden_correction',
                    'supervision_tier': 'GOLD_HUMAN',
                    'teacher_role_id': 'backend_engineer',
                    'local_pred_role': 'software_engineer',
                },
                {
                    'company_name': 'Wiwynn',
                    'title': 'Cloud Engineer',
                    'body': 'AWS Terraform Linux Kubernetes Python Git ' * 10,
                    'label_source': 'human_golden_correction',
                    'supervision_tier': 'GOLD_HUMAN',
                    'teacher_role_id': 'cloud_engineer',
                    'local_pred_role': 'sre',
                },
                {
                    'company_name': 'Kelly Services',
                    'title': 'Sales Representative',
                    'body': 'B2B enterprise sales account management CRM ' * 10,
                    'label_source': 'human_golden_correction',
                    'supervision_tier': 'GOLD_HUMAN',
                    'teacher_role_id': 'sales',
                    'local_pred_role': 'marketing',
                },
                {
                    'company_name': '獨立新創公司A',
                    'title': 'Backend Engineer',
                    'body': 'Python Go PostgreSQL Redis Docker Kubernetes ' * 10,
                    'label_source': 'human_golden_correction',
                    'supervision_tier': 'GOLD_HUMAN',
                    'teacher_role_id': 'backend_engineer',
                    'local_pred_role': 'software_engineer',
                },
            ]
            selected, stats = flywheel.select_cycle_batch(candidates, budget_n=10)
            self.assertEqual([r['company_name'] for r in selected], ['獨立新創公司A'])
            self.assertEqual(stats['dropped_reasons']['locked_holdout_kg_company'], 2)
            self.assertEqual(stats['dropped_reasons']['locked_holdout_kg_group'], 1)

    def test_fit_acl_calibration_4d_and_7d_skill_pmi(self):
        rng = np.random.default_rng(7)
        n_in, n_oot, d = 30, 6, 8
        n = n_in + n_oot
        y_l2 = np.asarray([i % 2 for i in range(n_in)] + [2] * n_oot, dtype=np.int64)
        w_l2 = np.zeros((2, d), dtype=np.float64)
        w_l2[0, 0] = 1.0
        w_l2[1, 1] = 1.0
        w_oot = np.zeros((1, d), dtype=np.float64)
        w_oot[0, 2] = 1.0
        z_doc = np.zeros((n, d), dtype=np.float64)
        for i in range(n):
            if y_l2[i] == 0:
                z_doc[i, 0] = 1.0
            elif y_l2[i] == 1:
                z_doc[i, 1] = 1.0
            else:
                z_doc[i, 2] = 1.0
        z_doc += rng.normal(0.0, 0.05, size=z_doc.shape)
        l2_logits = np.zeros((n, 3), dtype=np.float64)
        l2_logits[:, :2] = (z_doc @ w_l2.T) * 5.0
        l2_logits[:, 2] = (z_doc @ w_oot.T).reshape(-1) * 5.0
        l1_logits = l2_logits.copy()
        ind_logits = rng.normal(size=(n, 18))

        # 1. Backward-compatible 4D calibration
        arr4, meta4 = fit_acl_calibration(
            l2_logits,
            l1_logits,
            z_doc,
            ind_logits,
            y_l2,
            w_l2=w_l2,
            w_oot=w_oot,
            parent_l1_idx=[0, 1],
        )
        self.assertEqual(arr4['osr_coef'].shape, (4,))
        self.assertEqual(len(meta4['osr_calibration']['feature_names']), 4)
        self.assertNotIn('osr_skill_role_pmi', arr4)

        # 2. Upgraded 7D skill-PMI calibration
        l2_labels = ['backend_engineer', 'sales']
        pmi, sk_names = build_role_skill_pmi_matrix(
            {
                'backend_engineer': {'Python': 50, 'SQL': 40},
                'sales': {'CRM': 50},
            },
            l2_labels,
        )
        titles = ['Backend' if y < 2 else 'Mystery' for y in y_l2]
        bodies = [
            'Python SQL' if y == 0 else ('CRM' if y == 1 else 'nothing relevant')
            for y in y_l2
        ]
        sk_feats = compute_lexicon_skill_osr_features(
            titles,
            bodies,
            np.argmax(l2_logits[:, :2], axis=1),
            [[0, 1] for _ in range(n)],
            {'python': {'canonical_name': 'Python'}, 'sql': {'canonical_name': 'SQL'}, 'crm': {'canonical_name': 'CRM'}},
            pmi,
            sk_names,
        )
        arr7, meta7 = fit_acl_calibration(
            l2_logits,
            l1_logits,
            z_doc,
            ind_logits,
            y_l2,
            w_l2=w_l2,
            w_oot=w_oot,
            parent_l1_idx=[0, 1],
            skill_osr_features=sk_feats,
            osr_skill_role_pmi=pmi,
            osr_skill_names=sk_names,
        )
        self.assertEqual(arr7['osr_coef'].shape, (7,))
        self.assertTrue(np.all(arr7['osr_coef'] >= 0.0))
        self.assertEqual(len(meta7['osr_calibration']['feature_names']), 7)
        self.assertEqual(arr7['osr_skill_role_pmi'].shape, (2, 3))
        self.assertEqual(list(arr7['osr_skill_names']), ['crm', 'python', 'sql'])


if __name__ == '__main__':
    unittest.main()
