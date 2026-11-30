"""Unit tests for OOF Hybrid OSR and non-negative ACL calibration in build_v97_acl_calibration.py."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / 'src'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v97_acl_calibration import (
    _fit_lw_precision,
    _l2_normalize,
    _logsumexp,
    _min_mahalanobis,
    _roc_auc_binary,
    fit_acl_calibration,
)


def _simulate_class_data(rng, prototypes, oot_protos, n_in, n_oot, noise_sd=0.22):
    num_l2, dim = prototypes.shape
    num_l1 = 3
    parent_l1_idx = [i % num_l1 for i in range(num_l2)]

    y_in = np.asarray([i % num_l2 for i in range(n_in)], dtype=np.int64)
    z_in = _l2_normalize(prototypes[y_in] + rng.normal(scale=noise_sd, size=(n_in, dim)))
    l2_in = np.full((n_in, num_l2 + 1), -3.0, dtype=np.float64)
    l2_in[:, :num_l2] = (z_in @ prototypes.T) * 7.0
    l2_in[:, num_l2] = -2.5 + rng.normal(scale=0.3, size=n_in)
    l1_in = np.full((n_in, num_l1 + 1), -2.5, dtype=np.float64)
    for idx, cls in enumerate(y_in):
        l1_in[idx, parent_l1_idx[cls]] = 4.0

    y_oot = np.full(n_oot, num_l2, dtype=np.int64)
    oot_pick = rng.integers(0, len(oot_protos), size=n_oot)
    z_oot = _l2_normalize(oot_protos[oot_pick] + rng.normal(scale=noise_sd, size=(n_oot, dim)))
    l2_oot = np.full((n_oot, num_l2 + 1), -2.0, dtype=np.float64)
    l2_oot[:, :num_l2] = (z_oot @ prototypes.T) * 3.0
    l2_oot[:, num_l2] = 2.0 + rng.normal(scale=0.5, size=n_oot)
    l1_oot = np.zeros((n_oot, num_l1 + 1), dtype=np.float64)
    l1_oot[:, num_l1] = 2.5

    z = np.vstack([z_in, z_oot]) if n_oot > 0 else z_in
    l2 = np.vstack([l2_in, l2_oot]) if n_oot > 0 else l2_in
    l1 = np.vstack([l1_in, l1_oot]) if n_oot > 0 else l1_in
    y = np.concatenate([y_in, y_oot]) if n_oot > 0 else y_in
    ind = rng.normal(size=(len(y), 18))
    return l2, l1, z, ind, y, parent_l1_idx


def _score_osr(arrays, l2_logits, z_doc, cal_t2=1.0):
    z = _l2_normalize(z_doc)
    num_l2 = arrays['w_l2'].shape[0]
    maha = _min_mahalanobis(z, arrays['centroids'].astype(np.float64), arrays['lw_precision'].astype(np.float64))
    energy = -_logsumexp(l2_logits[:, :num_l2], axis=1, keepdims=False)
    sph_margin = (z @ arrays['w_oot'].T).max(axis=1) - (z @ arrays['w_l2'].T).max(axis=1)

    s2 = l2_logits / max(0.05, float(cal_t2))
    m = s2.max(axis=1, keepdims=True)
    probs = np.exp(s2 - (m + np.log(np.exp(s2 - m).sum(axis=1, keepdims=True))))
    p_oot = probs[:, num_l2]

    feat = np.column_stack([maha, energy, sph_margin, p_oot])
    x_std = (feat - arrays['osr_mu']) / np.maximum(1e-6, arrays['osr_sd'])
    return x_std @ arrays['osr_coef'] + float(arrays['osr_intercept'][0])


class AclCalibrationTests(unittest.TestCase):
    def test_oof_calibration_enforces_nonnegative_weights_and_controls_unseen_fpr(self):
        rng = np.random.default_rng(17)
        num_l2, dim = 10, 64
        w_l2 = _l2_normalize(rng.normal(size=(num_l2, dim)))
        # Build orthogonalized OOT prototypes
        w_oot_raw = rng.normal(size=(4, dim))
        w_oot = _l2_normalize(w_oot_raw - (w_oot_raw @ w_l2.T) @ w_l2)

        l2_dev, l1_dev, z_dev, ind_dev, y_dev, parents = _simulate_class_data(
            rng, w_l2, w_oot, n_in=200, n_oot=15, noise_sd=0.22
        )
        arrays, meta = fit_acl_calibration(
            l2_dev,
            l1_dev,
            z_dev,
            ind_dev,
            y_dev,
            w_l2=w_l2,
            w_oot=w_oot,
            parent_l1_idx=parents,
        )

        expected_keys = {
            'centroids',
            'lw_precision',
            'w_l2',
            'w_oot',
            'osr_mu',
            'osr_sd',
            'osr_coef',
            'osr_intercept',
            'p_l1_given_ind',
        }
        self.assertEqual(set(arrays.keys()), expected_keys)
        for key, arr in arrays.items():
            self.assertTrue(np.all(np.isfinite(arr)), f'non-finite values in {key}')

        osr_meta = meta['osr_calibration']
        self.assertEqual(osr_meta['calibration_method'], 'oof_cv')
        self.assertEqual(osr_meta['oof_folds'], 5)
        self.assertTrue(osr_meta['coef_nonnegative'])
        self.assertTrue(np.all(arrays['osr_coef'] >= 0.0), f'negative osr_coef: {arrays["osr_coef"]}')
        self.assertGreater(osr_meta['dev_auroc'], 0.90)
        self.assertTrue(math.isfinite(osr_meta['thr_95ret']))

        # Evaluate on unseen held-out in-distribution samples from the same class distribution
        l2_test, _, z_test, _, _, _ = _simulate_class_data(rng, w_l2, w_oot, n_in=300, n_oot=0, noise_sd=0.22)
        test_scores = _score_osr(arrays, l2_test, z_test)
        unseen_fpr = float(np.mean(test_scores >= osr_meta['thr_95ret']))
        self.assertLess(unseen_fpr, 0.15, f'unseen in-distribution FPR too high: {unseen_fpr:.3f}')

        # Verify unseen OOT samples are still detected reliably
        l2_oot_t, _, z_oot_t, _, _, _ = _simulate_class_data(rng, w_l2, w_oot, n_in=0, n_oot=40, noise_sd=0.22)
        oot_scores = _score_osr(arrays, l2_oot_t, z_oot_t)
        oot_recall = float(np.mean(oot_scores >= osr_meta['thr_95ret']))
        self.assertGreater(oot_recall, 0.80)

    def test_pure_numpy_ledoit_wolf_fallback_and_roc_auc_match_without_sklearn(self):
        rng = np.random.default_rng(7)
        residuals = rng.normal(size=(120, 32))
        ref_prec = _fit_lw_precision(residuals)
        with patch.dict(sys.modules, {'sklearn': None, 'sklearn.covariance': None}):
            np_prec = _fit_lw_precision(residuals)
        self.assertEqual(np_prec.shape, (32, 32))
        self.assertTrue(np.all(np.isfinite(np_prec)))
        self.assertLess(float(np.max(np.abs(np_prec - ref_prec))), 1e-8)

        y = np.array([0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
        self.assertAlmostEqual(_roc_auc_binary(y, scores), 5.0 / 6.0, places=6)

    def test_collapsed_oot_prototype_is_masked_and_preserves_conformal_quantiles(self):
        rng = np.random.default_rng(42)
        num_l2, dim = 6, 32
        w_l2 = np.eye(num_l2, dim, dtype=np.float64)
        # Proto 0 is copied directly from class 0 (collapsed); Proto 1 is genuinely orthogonal OOT
        w_oot = np.zeros((2, dim), dtype=np.float64)
        w_oot[0] = w_l2[0]
        w_oot[1, -1] = 1.0

        num_l1 = 3
        parent_l1_idx = [i % num_l1 for i in range(num_l2)]
        n_in, n_oot = 120, 12
        y_in = np.asarray([i % num_l2 for i in range(n_in)], dtype=np.int64)
        z_in = _l2_normalize(w_l2[y_in] + rng.normal(scale=0.12, size=(n_in, dim)))
        z_oot = _l2_normalize(np.tile(w_oot[1], (n_oot, 1)) + rng.normal(scale=0.12, size=(n_oot, dim)))
        z = np.vstack([z_in, z_oot])
        y = np.concatenate([y_in, np.full(n_oot, num_l2, dtype=np.int64)])

        scale_l2, scale_l1 = 10.0, 8.0
        l2 = np.zeros((len(y), num_l2 + 1), dtype=np.float64)
        l2[:, :num_l2] = (z @ w_l2.T) * scale_l2
        l2[:, num_l2] = (z @ w_oot.T).max(axis=1) * scale_l2

        l1 = np.full((len(y), num_l1 + 1), -2.0, dtype=np.float64)
        for idx in range(n_in):
            l1[idx, parent_l1_idx[y_in[idx]]] = scale_l1
        l1[:, num_l1] = (z @ w_oot.T).max(axis=1) * scale_l1
        ind = rng.normal(size=(len(y), 18))

        arrays, meta = fit_acl_calibration(
            l2,
            l1,
            z,
            ind,
            y,
            w_l2=w_l2,
            w_oot=w_oot,
            parent_l1_idx=parent_l1_idx,
        )
        self.assertEqual(meta['osr_calibration']['collapsed_oot_proto_indices'], [0])
        self.assertEqual(arrays['w_oot'].shape, w_oot.shape)
        self.assertLess(meta['conformal']['quantiles']['0.08'], 0.25)
        self.assertGreater(meta['osr_calibration']['dev_auroc'], 0.90)


if __name__ == '__main__':
    unittest.main()
