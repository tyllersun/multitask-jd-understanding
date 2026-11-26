"""Build dev-split Zero-Gemini ACL calibration artifacts for V9.7 INT8 ONNX bundles.

Computes strictly from held-out ``dev`` predictions (never touching ``tier1_test`` or ``golden``):
  1. Finite-sample Split Conformal Prediction quantiles (alpha in {0.05, 0.08, 0.10, 0.12}).
  2. Zero-retrain Hybrid OSR (Ledoit-Wolf shrinkage Mahalanobis + Energy + Spherical OOT Margin).
  3. Cross-head Industry -> L1 Role compatibility prior ``P(L1 | Industry)``.

Stores dense matrices in ``acl_calibration.npz`` and metadata/thresholds in ``model_manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from paths import resolve_model_root, resolve_pipelines_root

ROOT = resolve_model_root(__file__)
NUM_INDUSTRY_LABELS = 18
_COLLAPSED_OOT_L2_COS_MAX = 0.90


def _valid_oot_proto_mask(w_l2_n: np.ndarray, w_oot_n: np.ndarray) -> np.ndarray:
    """Return boolean mask of OOT prototypes that have not collapsed onto an in-taxonomy role."""
    if w_oot_n.ndim != 2 or w_l2_n.ndim != 2 or w_oot_n.shape[0] == 0 or w_l2_n.shape[0] == 0:
        return np.ones((w_oot_n.shape[0],), dtype=bool) if w_oot_n.ndim == 2 else np.zeros((0,), dtype=bool)
    return (w_oot_n @ w_l2_n.T).max(axis=1) < _COLLAPSED_OOT_L2_COS_MAX


def _sanitize_collapsed_oot_logits(
    l2_arr: np.ndarray,
    l1_arr: np.ndarray,
    z_arr: np.ndarray,
    w_l2_n: np.ndarray,
    w_oot_n: np.ndarray,
    valid_oot: np.ndarray,
    num_l1: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute OOT logits from non-collapsed OOT prototypes using exact per-row spherical scale."""
    num_l2 = int(w_l2_n.shape[0])
    if valid_oot.all() or not valid_oot.any() or l2_arr.shape[1] <= num_l2:
        return l2_arr, l1_arr

    l2_eff = np.array(l2_arr, copy=True)
    l1_eff = np.array(l1_arr, copy=True)
    has_l1_oot = l1_arr.shape[1] > num_l1
    cos_l2_all = z_arr @ w_l2_n.T
    cos_oot_all = z_arr @ w_oot_n.T
    cos_oot_orig = cos_oot_all.max(axis=1)
    cos_oot_clean = cos_oot_all[:, valid_oot].max(axis=1)

    for i in range(len(l2_eff)):
        c_orig = float(cos_oot_orig[i])
        c_clean = float(cos_oot_clean[i])
        if c_clean >= c_orig - 1e-6:
            continue
        cos_l2 = cos_l2_all[i]
        denom = float(np.dot(cos_l2, cos_l2))
        if denom <= 1e-9:
            continue
        scale_l2 = float(np.dot(l2_eff[i, :num_l2], cos_l2) / denom)
        if not np.isfinite(scale_l2) or not (0.1 <= scale_l2 <= 128.0):
            continue
        if abs(float(l2_eff[i, num_l2]) - scale_l2 * c_orig) > 1.0:
            continue
        l2_eff[i, num_l2] = scale_l2 * c_clean
        if has_l1_oot:
            scale_l1 = scale_l2
            if abs(c_orig) > 0.05:
                cand_s1 = float(l1_eff[i, num_l1]) / c_orig
                if np.isfinite(cand_s1) and 0.1 <= cand_s1 <= 128.0:
                    scale_l1 = cand_s1
            l1_eff[i, num_l1] = scale_l1 * c_clean
    return l2_eff, l1_eff


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = True) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    m = arr.max(axis=axis, keepdims=True)
    lse = m + np.log(np.exp(arr - m).sum(axis=axis, keepdims=True))
    return lse if keepdims else np.squeeze(lse, axis=axis)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr - _logsumexp(arr, axis=-1, keepdims=True)


def _softmax(x: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(x))


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.maximum(1e-9, np.linalg.norm(arr, axis=-1, keepdims=True))
    return arr / norms


def _fit_lw_precision(residuals: np.ndarray) -> np.ndarray:
    """Estimate Ledoit-Wolf shrinkage precision matrix with a pure-NumPy fallback."""
    x = np.asarray(residuals, dtype=np.float64)
    try:
        from sklearn.covariance import LedoitWolf

        return np.asarray(LedoitWolf().fit(x).precision_, dtype=np.float64)
    except ImportError:
        pass
    n, p = x.shape
    xc = x - x.mean(axis=0, keepdims=True)
    sample_cov = (xc.T @ xc) / float(n)
    mu = float(np.trace(sample_cov)) / float(p)
    delta2 = float(np.sum(sample_cov * sample_cov) - 2.0 * mu * np.trace(sample_cov) + p * mu * mu) / float(p)
    row_norm2 = np.sum(xc * xc, axis=1)
    beta2 = max(0.0, (float(np.mean(row_norm2 ** 2)) - float(np.sum(sample_cov * sample_cov))) / float(n * p))
    shrinkage = 1.0 if delta2 <= 1e-18 else min(1.0, beta2 / delta2)
    cov = (1.0 - shrinkage) * sample_cov + shrinkage * mu * np.eye(p, dtype=np.float64)
    try:
        return np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(cov)


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = np.asarray(y_true, dtype=np.int64) == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = rankdata(np.asarray(scores, dtype=np.float64), method='average')
    return float((float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _fit_centroids_and_precision(
    z_in: np.ndarray,
    y_in: np.ndarray,
    w_l2_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    centroids = w_l2_n.copy()
    num_l2 = int(centroids.shape[0])
    for c in range(num_l2):
        mc = y_in == c
        if int(mc.sum()) >= 3:
            mu_c = _l2_normalize(z_in[mc].mean(axis=0))
            centroids[c] = _l2_normalize(0.5 * centroids[c] + 0.5 * mu_c)
    if len(z_in) >= 4:
        lw_precision = _fit_lw_precision(z_in - centroids[y_in])
    else:
        lw_precision = np.eye(centroids.shape[1], dtype=np.float64)
    return centroids, lw_precision


def _min_mahalanobis(z_eval: np.ndarray, centroids: np.ndarray, precision: np.ndarray) -> np.ndarray:
    z_p = z_eval @ precision
    c_p = centroids @ precision
    d2 = np.maximum(
        0.0,
        (z_p * z_eval).sum(axis=1, keepdims=True)
        + (c_p * centroids).sum(axis=1, keepdims=True).T
        - 2.0 * (z_p @ centroids.T),
    )
    return np.sqrt(d2.min(axis=1))


def build_role_skill_pmi_matrix(
    role_skill_counts: dict[str, dict[str, int]] | list[dict],
    l2_labels: list[str] | tuple[str, ...],
) -> tuple[np.ndarray, list[str]]:
    """Build smoothed PMI matrix of shape (num_l2, num_skills) from KG role-skill counts."""
    role_to_idx = {str(r): i for i, r in enumerate(l2_labels)}
    pair_counts: dict[tuple[int, str], int] = {}
    role_totals = np.zeros(len(l2_labels), dtype=np.float64)
    skill_totals: dict[str, float] = {}

    if isinstance(role_skill_counts, dict):
        items = (
            (rid, sk, cnt)
            for rid, sk_map in role_skill_counts.items()
            if isinstance(sk_map, dict)
            for sk, cnt in sk_map.items()
        )
    else:
        items = (
            (row.get('role_id'), row.get('canonical_name') or row.get('skill'), row.get('job_count', 0))
            for row in role_skill_counts
            if isinstance(row, dict)
        )

    for rid, sk_raw, cnt_raw in items:
        ridx = role_to_idx.get(str(rid or '').strip())
        sk = str(sk_raw or '').strip().lower()
        cnt = int(cnt_raw or 0)
        if ridx is None or not sk or cnt <= 0:
            continue
        pair_counts[(ridx, sk)] = pair_counts.get((ridx, sk), 0) + cnt
        role_totals[ridx] += cnt
        skill_totals[sk] = skill_totals.get(sk, 0.0) + cnt

    skill_names = sorted(skill_totals.keys())
    if not skill_names:
        return np.zeros((len(l2_labels), 0), dtype=np.float32), []

    skill_to_idx = {sk: i for i, sk in enumerate(skill_names)}
    pmi = np.zeros((len(l2_labels), len(skill_names)), dtype=np.float64)
    grand_total = max(1.0, float(sum(skill_totals.values())))
    vocab_sz = float(len(skill_names))
    for ridx in range(len(l2_labels)):
        r_denom = role_totals[ridx] + 0.5 * vocab_sz
        for sk, sidx in skill_to_idx.items():
            c = pair_counts.get((ridx, sk), 0)
            p_s_given_r = (c + 0.5) / r_denom
            p_s = (skill_totals[sk] + 0.5) / (grand_total + 0.5 * vocab_sz)
            pmi[ridx, sidx] = math.log(p_s_given_r / p_s)
    return pmi.astype(np.float32), skill_names


def compute_lexicon_skill_osr_features(
    titles: list[str | None],
    bodies: list[str | None],
    pred_l2_idx: np.ndarray | list[int],
    conformal_sets_idx: list[list[int]] | None,
    pos_lexicon: dict,
    pmi_matrix: np.ndarray,
    skill_names: list[str] | tuple[str, ...],
) -> np.ndarray:
    """Compute non-circular [skill_compat_top1, skill_compat_max_cset, n_matched_lex_skills] from JD text."""
    n = len(titles)
    out = np.zeros((n, 3), dtype=np.float64)
    if n == 0 or pmi_matrix.ndim != 2 or pmi_matrix.shape[1] == 0:
        return out

    skill_to_idx = {str(s).strip().lower(): i for i, s in enumerate(skill_names) if str(s).strip()}
    ascii_to_idx: dict[str, int] = {}
    cjk_to_idx: dict[str, int] = {}
    for term, info in (pos_lexicon or {}).items():
        cname = str((info or {}).get('canonical_name') or term).strip().lower()
        sidx = skill_to_idx.get(cname)
        if sidx is None:
            continue
        t = str(term).strip().lower()
        if len(t) < 2 and t not in ('c', 'r'):
            continue
        if re.search(r'[\u4e00-\u9fff]', t):
            cjk_to_idx[t] = sidx
        elif len(t) >= 2:
            ascii_to_idx[t] = sidx
    for cname, sidx in skill_to_idx.items():
        if re.search(r'[\u4e00-\u9fff]', cname):
            cjk_to_idx.setdefault(cname, sidx)
        elif len(cname) >= 2:
            ascii_to_idx.setdefault(cname, sidx)

    asc_re = (
        re.compile(
            r'(?<![a-z0-9_+#.])(?:'
            + '|'.join(re.escape(t) for t in sorted(ascii_to_idx, key=len, reverse=True))
            + r')(?![a-z0-9_+#.])'
        )
        if ascii_to_idx
        else None
    )
    cjk_re = (
        re.compile('|'.join(re.escape(t) for t in sorted(cjk_to_idx, key=len, reverse=True)))
        if cjk_to_idx
        else None
    )
    num_roles = int(pmi_matrix.shape[0])

    for i in range(n):
        txt = f'{titles[i] or ""}\n{bodies[i] or ""}'.lower()
        matched: set[int] = set()
        if asc_re is not None:
            for m in asc_re.finditer(txt):
                idx = ascii_to_idx.get(m.group(0))
                if idx is not None:
                    matched.add(idx)
        if cjk_re is not None:
            for m in cjk_re.finditer(txt):
                idx = cjk_to_idx.get(m.group(0))
                if idx is not None:
                    matched.add(idx)
        out[i, 2] = float(len(matched))
        if not matched:
            continue

        def _compat(ridx: int) -> float:
            if not (0 <= ridx < num_roles):
                return 0.0
            vals = sorted((float(pmi_matrix[ridx, s]) for s in matched), reverse=True)[:5]
            return float(sum(vals) / math.sqrt(len(vals))) if vals else 0.0

        r_top1 = int(pred_l2_idx[i])
        top1_score = _compat(r_top1)
        out[i, 0] = top1_score
        cset = conformal_sets_idx[i] if conformal_sets_idx is not None and i < len(conformal_sets_idx) else [r_top1]
        out[i, 1] = max((_compat(int(r)) for r in cset), default=top1_score)
    return out


def fit_acl_calibration(
    l2_logits: np.ndarray,
    l1_logits: np.ndarray,
    z_doc: np.ndarray,
    ind_logits: np.ndarray,
    y_l2: np.ndarray,
    *,
    w_l2: np.ndarray,
    w_oot: np.ndarray,
    parent_l1_idx: np.ndarray | list[int],
    num_ind: int = NUM_INDUSTRY_LABELS,
    cal_t1: float = 1.0,
    cal_t2: float = 1.0,
    cal_alpha: float = 0.0,
    alphas: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12),
    default_alpha: float = 0.08,
    ind_l1_conflict_thr: float = 0.05,
    skill_osr_features: np.ndarray | None = None,
    osr_skill_role_pmi: np.ndarray | None = None,
    osr_skill_names: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit Split Conformal quantiles, OOF Ledoit-Wolf Hybrid OSR, and P(L1|Industry) on a dev split."""
    l2_arr = np.asarray(l2_logits, dtype=np.float64)
    l1_arr = np.asarray(l1_logits, dtype=np.float64)
    z_arr = _l2_normalize(z_doc)
    ind_arr = np.asarray(ind_logits, dtype=np.float64)
    y_arr = np.asarray(y_l2, dtype=np.int64)
    parents = np.asarray(parent_l1_idx, dtype=np.int64)

    w_l2_n = _l2_normalize(w_l2)
    w_oot_n = _l2_normalize(w_oot)
    num_l2 = int(w_l2_n.shape[0])
    num_l1 = int(l1_arr.shape[1] - 1) if l1_arr.shape[1] > int(parents.max(initial=0)) + 1 else int(parents.max(initial=0)) + 1
    if len(parents) != num_l2:
        raise ValueError(f'parent_l1_idx length ({len(parents)}) != num_l2 ({num_l2})')

    valid_oot = _valid_oot_proto_mask(w_l2_n, w_oot_n)
    collapsed_idx = [int(i) for i in np.where(~valid_oot)[0]]
    w_oot_eff = w_oot_n[valid_oot] if (collapsed_idx and valid_oot.any()) else w_oot_n

    has_oot_col = l2_arr.shape[1] > num_l2
    l2_eff, l1_eff = (
        _sanitize_collapsed_oot_logits(l2_arr, l1_arr, z_arr, w_l2_n, w_oot_n, valid_oot, num_l1)
        if has_oot_col and collapsed_idx and valid_oot.any()
        else (l2_arr, l1_arr)
    )
    parents_ext = np.append(parents, num_l1) if has_oot_col else parents
    t2_safe = max(0.05, float(cal_t2))
    t1_safe = max(0.05, float(cal_t1))
    joint = _log_softmax(l2_eff / t2_safe) + float(cal_alpha) * _log_softmax(l1_eff / t1_safe)[:, parents_ext]
    probs = np.exp(_log_softmax(joint))

    in_dev = (y_arr >= 0) & (y_arr < num_l2)
    n_cal = int(in_dev.sum())
    if n_cal == 0:
        raise ValueError('Cannot calibrate ACL artifacts without in-taxonomy dev rows')

    cal_scores = 1.0 - probs[in_dev, y_arr[in_dev]]
    quantiles: dict[str, float] = {}
    for a in alphas:
        level = min(1.0, math.ceil((n_cal + 1) * (1.0 - float(a))) / n_cal)
        q_val = float(np.quantile(cal_scores, level, method='higher'))
        quantiles[f'{float(a):g}'] = round(q_val, 6)

    # Full-dev centroids & precision for serving, plus strict out-of-fold (OOF) Mahalanobis for OSR fitting
    z_in = z_arr[in_dev]
    y_in = y_arr[in_dev]
    centroids, lw_precision = _fit_centroids_and_precision(z_in, y_in, w_l2_n)

    in_indices = np.where(in_dev)[0]
    oot_indices = np.where(~in_dev)[0]
    n_folds = min(5, n_cal) if n_cal >= 8 else (min(n_cal, 3) if n_cal >= 4 else 0)
    maha_oof = np.zeros(len(y_arr), dtype=np.float64)
    if n_folds >= 2:
        sorted_in = np.asarray(sorted(in_indices.tolist(), key=lambda idx: (int(y_arr[idx]), int(idx))), dtype=np.int64)
        fold_of = {int(idx): pos % n_folds for pos, idx in enumerate(sorted_in)}
        oot_maha_acc = np.zeros(len(oot_indices), dtype=np.float64)
        for fold in range(n_folds):
            val_idx = np.asarray([idx for idx in sorted_in if fold_of[int(idx)] == fold], dtype=np.int64)
            tr_idx = np.asarray([idx for idx in sorted_in if fold_of[int(idx)] != fold], dtype=np.int64)
            c_f, prec_f = _fit_centroids_and_precision(z_arr[tr_idx], y_arr[tr_idx], w_l2_n)
            maha_oof[val_idx] = _min_mahalanobis(z_arr[val_idx], c_f, prec_f)
            if oot_indices.size > 0:
                oot_maha_acc += _min_mahalanobis(z_arr[oot_indices], c_f, prec_f)
        if oot_indices.size > 0:
            maha_oof[oot_indices] = oot_maha_acc / float(n_folds)
    else:
        maha_oof = _min_mahalanobis(z_arr, centroids, lw_precision)

    unscaled_energy = -_logsumexp(l2_eff[:, :num_l2], axis=1, keepdims=False)
    sph_oot_margin = (z_arr @ w_oot_eff.T).max(axis=1) - (z_arr @ w_l2_n.T).max(axis=1)
    p_oot = probs[:, num_l2] if has_oot_col else np.zeros(len(y_arr), dtype=np.float64)

    base_cols = [maha_oof, unscaled_energy, sph_oot_margin, p_oot]
    osr_feature_names = ['mahalanobis', 'energy', 'spherical_oot_margin', 'p_oot']
    if skill_osr_features is not None:
        sk_arr = np.asarray(skill_osr_features, dtype=np.float64)
        if sk_arr.shape != (len(y_arr), 3):
            raise ValueError(f'skill_osr_features shape {sk_arr.shape} != ({len(y_arr)}, 3)')
        # Negate compatibility/counts so higher = higher OOT risk, matching coef >= 0 gate.
        base_cols.extend([-sk_arr[:, 0], -sk_arr[:, 1], -sk_arr[:, 2]])
        osr_feature_names.extend(['neg_skill_compat_top1', 'neg_skill_compat_max_cset', 'neg_n_matched_lex_skills'])

    X_osr = np.column_stack(base_cols)
    n_osr_feat = int(X_osr.shape[1])
    osr_mu = X_osr.mean(axis=0)
    osr_sd = np.maximum(1e-6, X_osr.std(axis=0))
    X_osr_std = (X_osr - osr_mu) / osr_sd

    y_oot = (y_arr == num_l2).astype(np.int64)
    n_pos = int(y_oot.sum())
    n_neg = int((1 - y_oot).sum())
    if n_pos >= 1 and n_neg >= 1:
        n_total = float(len(y_oot))
        weights = np.where(y_oot == 1, n_total / (2.0 * n_pos), n_total / (2.0 * n_neg))
        y_signed = np.where(y_oot == 1, 1.0, -1.0)
        inv_c = 2.0  # L2 penalty matching LogisticRegression(C=0.5)

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            coef = params[:n_osr_feat]
            intercept = float(params[n_osr_feat])
            margins = X_osr_std @ coef + intercept
            loss = float(np.sum(weights * np.logaddexp(0.0, -y_signed * margins)) + 0.5 * inv_c * np.sum(coef * coef))
            factor = weights * (-y_signed) / (1.0 + np.exp(np.clip(y_signed * margins, -50.0, 50.0)))
            grad_coef = X_osr_std.T @ factor + inv_c * coef
            grad_intercept = float(np.sum(factor))
            return loss, np.concatenate([grad_coef, [grad_intercept]])

        x0 = np.asarray([0.5, 0.25, 0.25, 0.25] + [0.25] * (n_osr_feat - 4) + [0.0], dtype=np.float64)
        bounds = [(0.0, None)] * n_osr_feat + [(None, None)]
        opt = minimize(_loss_and_grad, x0, method='L-BFGS-B', jac=True, bounds=bounds)
        osr_coef = np.maximum(0.0, np.asarray(opt.x[:n_osr_feat], dtype=np.float64))
        osr_intercept = np.asarray([float(opt.x[n_osr_feat])], dtype=np.float64)
        osr_scores = X_osr_std @ osr_coef + osr_intercept[0]
        dev_auroc = _roc_auc_binary(y_oot, osr_scores)
    else:
        osr_coef = np.asarray([1.5, 0.5, 0.5, 0.25] + [0.2] * (n_osr_feat - 4), dtype=np.float64)
        osr_intercept = np.asarray([0.0], dtype=np.float64)
        osr_scores = X_osr_std @ osr_coef + osr_intercept[0]
        dev_auroc = 0.0

    osr_thr_95ret = float(np.quantile(osr_scores[in_dev], 0.95))
    osr_thr_90ret = float(np.quantile(osr_scores[in_dev], 0.90))

    # Multi-view cross-head conditional table P(L1 | Industry)
    p_l1_given_ind = np.full((int(num_ind), num_l1), 0.5, dtype=np.float64)
    ind_preds = ind_arr.argmax(axis=1)
    for idx_i in np.where(in_dev)[0]:
        ind_i = int(ind_preds[idx_i])
        l1_i = int(parents[y_arr[idx_i]])
        if 0 <= ind_i < num_ind and 0 <= l1_i < num_l1:
            p_l1_given_ind[ind_i, l1_i] += 1.0
    p_l1_given_ind /= np.maximum(1e-9, p_l1_given_ind.sum(axis=1, keepdims=True))

    arrays = {
        'centroids': centroids.astype(np.float32),
        'lw_precision': lw_precision.astype(np.float32),
        'w_l2': w_l2_n.astype(np.float32),
        'w_oot': w_oot_n.astype(np.float32),
        'osr_mu': osr_mu.astype(np.float32),
        'osr_sd': osr_sd.astype(np.float32),
        'osr_coef': osr_coef.astype(np.float32),
        'osr_intercept': osr_intercept.astype(np.float32),
        'p_l1_given_ind': p_l1_given_ind.astype(np.float32),
    }
    if osr_skill_role_pmi is not None and osr_skill_names is not None:
        arrays['osr_skill_role_pmi'] = np.asarray(osr_skill_role_pmi, dtype=np.float32)
        arrays['osr_skill_names'] = np.asarray([str(s) for s in osr_skill_names])
    meta = {
        'acl_calibration_file': 'acl_calibration.npz',
        'conformal': {
            'alpha_default': float(default_alpha),
            'n_cal': n_cal,
            'quantiles': quantiles,
        },
        'osr_calibration': {
            'thr_95ret': round(osr_thr_95ret, 6),
            'thr_90ret': round(osr_thr_90ret, 6),
            'dev_auroc': round(dev_auroc, 4),
            'n_dev_oot': int(y_oot.sum()),
            'feature_names': osr_feature_names,
            'calibration_method': 'oof_cv',
            'oof_folds': int(n_folds),
            'coef_nonnegative': True,
            'collapsed_oot_proto_indices': collapsed_idx,
        },
        'multiview_calibration': {
            'ind_l1_conflict_thr': float(ind_l1_conflict_thr),
            'num_industries': int(num_ind),
            'num_l1': int(num_l1),
        },
    }
    return arrays, meta


def _ensure_pipelines_on_path() -> None:
    pipelines_root = resolve_pipelines_root(ROOT)
    if pipelines_root.is_dir() and str(pipelines_root) not in sys.path:
        sys.path.insert(0, str(pipelines_root))


def calibrate_onnx_bundle_on_dev(
    bundle_dir: str | Path,
    dev_jsonl: str | Path,
    ckpt_path: str | Path,
    *,
    max_rows: int | None = None,
    batch_size: int = 8,
    threads: int = 4,
    split_name: str = 'dev',
    role_skill_json: str | Path | None = None,
) -> dict:
    """Run exported INT8 ONNX model over ``dev`` rows, fit ACL calibration, and write into bundle."""
    import onnxruntime as ort
    import torch
    from tokenizers import Tokenizer

    from model_v95_tier1 import INDUSTRY_LABELS
    from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, WINDOW_OVERLAP_CHARS_V9

    _ensure_pipelines_on_path()
    from xdata_pipeline.cleaning.onnx_raw_windows import pack_raw_job_windows_v9

    t0 = time.time()
    bdir = Path(bundle_dir)
    manifest_p = bdir / 'model_manifest.json'
    manifest = json.loads(manifest_p.read_text(encoding='utf-8'))
    calib = manifest.get('calibration') or {}
    vocab = manifest.get('vocab') or {}
    l2_labels = list(vocab['l2_labels'])
    l2_to_idx = {r: i for i, r in enumerate(l2_labels)}
    num_l2 = len(l2_labels)
    parent_l1_idx = np.asarray(vocab['parent_l1_idx'], dtype=np.int64)
    ind_labels = (manifest.get('tier1_vocab') or {}).get('industry_labels') or list(INDUSTRY_LABELS)

    # Extract w_l2 and w_oot prototypes from PyTorch checkpoint without loading encoder on GPU
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        sd = sd['model_state_dict']
    w_l2 = sd['role_head.w_l2'].detach().float().numpy()
    w_oot = sd['role_head.w_oot'].detach().float().numpy()

    dev_rows = []
    with Path(dev_jsonl).open(encoding='utf-8') as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get('split') == split_name:
                dev_rows.append(r)
                if max_rows and len(dev_rows) >= max_rows:
                    break
    if not dev_rows:
        raise ValueError(f'No split={split_name!r} rows found in {dev_jsonl}')

    tok = Tokenizer.from_file(str(bdir / 'tokenizer.json'))
    max_len = int(calib.get('max_window_tokens', 384))
    max_wins = int(calib.get('max_windows', MAX_WINDOWS_V9_INFER))
    overlap = int(calib.get('overlap_chars', WINDOW_OVERLAP_CHARS_V9))
    lm_meta = int(manifest.get('meta_max_tokens') or 24)
    tok.enable_truncation(max_length=max_len)
    tok.no_padding()

    def tokenize(text, **_):
        enc = tok.encode(text)
        return {'input_ids': enc.ids, 'offset_mapping': enc.offsets}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    onnx_fn = str(manifest.get('onnx_filename') or 'xdata_unified_v97_int8.onnx')
    sess = ort.InferenceSession(str(bdir / onnx_fn), sess_options=opts, providers=['CPUExecutionProvider'])
    inp_names = {i.name for i in sess.get_inputs()}
    out_names = [o.name for o in sess.get_outputs()]

    packed_all = [
        pack_raw_job_windows_v9(
            r.get('title'), r.get('body'), tokenize,
            max_windows=max_wins, max_window_tokens=max_len, overlap_chars=overlap,
        )
        for r in dev_rows
    ]
    order = sorted(
        range(len(dev_rows)),
        key=lambda i: (len(packed_all[i]['windows']), max(w['length'] for w in packed_all[i]['windows'])),
    )

    n_rows = len(dev_rows)
    l2_logits = np.zeros((n_rows, num_l2 + 1), dtype=np.float32)
    l1_logits = np.zeros((n_rows, len(vocab['l1_labels']) + 1), dtype=np.float32)
    z_doc = np.zeros((n_rows, int(w_l2.shape[1])), dtype=np.float32)
    ind_logits = np.zeros((n_rows, len(ind_labels)), dtype=np.float32)

    for b_idx in range((n_rows + batch_size - 1) // batch_size):
        idxs = order[b_idx * batch_size: (b_idx + 1) * batch_size]
        bsz = len(idxs)
        k_max = max(len(packed_all[i]['windows']) for i in idxs)
        l_max = max(w['length'] for i in idxs for w in packed_all[i]['windows'])

        feed = {
            'input_ids': np.full((bsz, k_max, l_max), 1, dtype=np.int64),
            'attention_mask': np.zeros((bsz, k_max, l_max), dtype=np.int64),
            'is_title_mask': np.zeros((bsz, k_max, l_max), dtype=np.int64),
            'is_body_mask': np.zeros((bsz, k_max, l_max), dtype=np.int64),
            'chunk_mask': np.zeros((bsz, k_max), dtype=np.int64),
            'has_title': np.asarray([packed_all[i]['has_title'] for i in idxs], dtype=np.float32),
        }
        co_ids = np.full((bsz, lm_meta), 1, dtype=np.int64)
        co_mask = np.zeros((bsz, lm_meta), dtype=np.int64)
        ind_ids = np.full((bsz, lm_meta), 1, dtype=np.int64)
        ind_mask = np.zeros((bsz, lm_meta), dtype=np.int64)
        has_co = np.zeros((bsz,), dtype=np.float32)
        has_ind = np.zeros((bsz,), dtype=np.float32)

        for bi, orig_i in enumerate(idxs):
            row_r = dev_rows[orig_i]
            for wi, win in enumerate(packed_all[orig_i]['windows']):
                wl = win['length']
                feed['input_ids'][bi, wi, :wl] = win['ids']
                feed['attention_mask'][bi, wi, :wl] = 1
                feed['is_title_mask'][bi, wi, :wl] = win['is_title']
                feed['is_body_mask'][bi, wi, :wl] = win['is_body']
                feed['chunk_mask'][bi, wi] = 1
            src = str(row_r.get('source') or '').strip().lower()
            co_s = str(row_r.get('company_name') or '').strip()[:80]
            ind_s = '' if src == 'taiwanjobs' else str(row_r.get('industry_raw') or '').strip()[:80]
            if co_s:
                has_co[bi] = 1.0
                c_enc = list(tok.encode(f'query: Company: {co_s}').ids)[:lm_meta]
                co_ids[bi, :len(c_enc)] = c_enc
                co_mask[bi, :len(c_enc)] = 1
            else:
                co_mask[bi, 0] = 1
            if ind_s:
                has_ind[bi] = 1.0
                i_enc = list(tok.encode(f'query: Industry: {ind_s}').ids)[:lm_meta]
                ind_ids[bi, :len(i_enc)] = i_enc
                ind_mask[bi, :len(i_enc)] = 1
            else:
                ind_mask[bi, 0] = 1

        if 'co_input_ids' in inp_names:
            feed.update({
                'co_input_ids': co_ids,
                'co_attention_mask': co_mask,
                'ind_input_ids': ind_ids,
                'ind_attention_mask': ind_mask,
                'has_co': has_co,
                'has_ind_raw': has_ind,
            })
        feed = {k: v for k, v in feed.items() if k in inp_names}
        outs = dict(zip(out_names, sess.run(None, feed)))
        for bi, orig_i in enumerate(idxs):
            l2_logits[orig_i] = outs['role_l2_logits'][bi]
            l1_logits[orig_i] = outs['role_l1_logits'][bi]
            z_doc[orig_i] = outs['z_doc'][bi]
            ind_logits[orig_i] = outs['industry_logits'][bi]
        if (b_idx + 1) % 25 == 0:
            print(f'  [ACL-Calibrate] {min(n_rows, (b_idx + 1) * batch_size)}/{n_rows} dev JDs ({time.time() - t0:.1f}s)', flush=True)

    y_l2 = np.asarray(
        [
            num_l2 if bool(r.get('is_oot')) else l2_to_idx.get(str(r.get('role_id') or '').strip(), num_l2)
            for r in dev_rows
        ],
        dtype=np.int64,
    )
    skill_osr_features = None
    osr_skill_role_pmi = None
    osr_skill_names = None
    if role_skill_json and Path(role_skill_json).is_file():
        rs_payload = json.loads(Path(role_skill_json).read_text(encoding='utf-8'))
        pmi_mat, sk_names = build_role_skill_pmi_matrix(rs_payload, l2_labels)
        if sk_names:
            pred_top1_idx = np.argmax(l2_logits[:, :num_l2], axis=1)
            p_l2_dev = _softmax(l2_logits[:, :num_l2] / max(0.05, float(calib.get('t2', 1.0))))
            csets_idx = [
                [int(c) for c in np.argsort(-p_l2_dev[ri])[:3] if p_l2_dev[ri, int(c)] >= 0.10]
                or [int(pred_top1_idx[ri])]
                for ri in range(n_rows)
            ]
            pos_lex = (manifest.get('lexicon') or {}).get('positive_skills') or {}
            skill_osr_features = compute_lexicon_skill_osr_features(
                [r.get('title') for r in dev_rows],
                [r.get('body') for r in dev_rows],
                pred_top1_idx,
                csets_idx,
                pos_lex,
                pmi_mat,
                sk_names,
            )
            osr_skill_role_pmi = pmi_mat
            osr_skill_names = sk_names

    arrays, meta = fit_acl_calibration(
        l2_logits, l1_logits, z_doc, ind_logits, y_l2,
        w_l2=w_l2, w_oot=w_oot, parent_l1_idx=parent_l1_idx, num_ind=len(ind_labels),
        cal_t1=float(calib.get('t1', 1.0)),
        cal_t2=float(calib.get('t2', 1.0)),
        cal_alpha=float(calib.get('alpha', 0.0)),
        skill_osr_features=skill_osr_features,
        osr_skill_role_pmi=osr_skill_role_pmi,
        osr_skill_names=osr_skill_names,
    )

    npz_path = bdir / meta['acl_calibration_file']
    np.savez(npz_path, **arrays)

    manifest['acl_calibration_file'] = meta['acl_calibration_file']
    manifest['conformal'] = meta['conformal']
    manifest['osr_calibration'] = meta['osr_calibration']
    manifest['multiview_calibration'] = meta['multiview_calibration']
    calib['conformal'] = meta['conformal']
    calib['osr_calibration'] = meta['osr_calibration']
    calib['multiview_calibration'] = meta['multiview_calibration']
    manifest['calibration'] = calib
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')

    summary = {
        'bundle_dir': str(bdir),
        'n_dev_rows': n_rows,
        'acl_npz_kb': round(npz_path.stat().st_size / 1024.0, 2),
        'elapsed_sec': round(time.time() - t0, 2),
        **meta,
    }
    (bdir / 'acl_calibration_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Calibrate V9.7 ONNX bundle with dev Split Conformal + Hybrid OSR')
    parser.add_argument('--bundle-dir', type=Path, required=True)
    parser.add_argument('--dev-jsonl', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-rows', type=int, default=None)
    parser.add_argument('--role-skill-json', type=Path, default=None)
    args = parser.parse_args()

    summary = calibrate_onnx_bundle_on_dev(
        args.bundle_dir, args.dev_jsonl, args.ckpt,
        max_rows=args.max_rows, batch_size=args.batch_size, threads=args.threads,
        role_skill_json=args.role_skill_json,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
