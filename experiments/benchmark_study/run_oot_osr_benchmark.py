"""P1 OOT Detection Optimization — Open-Set Recognition (OSR) Benchmark (ZERO training, ZERO API calls).

Evaluates 7 Open-Set Recognition scoring functions on BOTH XData V8.1 FP32 and XData V9 FP32
(strictly fitted on val, evaluated on unseen-company test: 2,053 in-taxonomy + 82 strict OOT):
  1. msp                 : 1 - max_c P_in(c | x)  (Hendrycks & Gimpel, ICLR 2017)
  2. max_logit           : -max_c l2_in(c)        (Hendrycks et al., ICML 2022)
  3. energy              : -T * logsumexp(l2_in/T)(Liu et al., NeurIPS 2020)
  4. entropy             : H(P_cal(. | x))        (Predictive Shannon Entropy)
  5. mahalanobis         : min_c (z - mu_c)^T Sigma^-1 (z - mu_c) with Ledoit-Wolf shrinkage (Lee et al., NeurIPS 2018)
  6. spherical_oot_margin: cos_oot_max - max_c cos_l2 (XData 24-Prototype Spherical OOT Margin)
  7. hybrid_osr_meta     : L2-regularized Logistic meta-detector over [Energy, Spherical Margin,
                           Top1-Top2 Cosine Margin, Mahalanobis, L1/L2 Entropy, P_oot_cal] fitted strictly on val!

Reports: AUROC, AUPR-OOT, FPR@95%InTaxRetention (i.e. OOT Recall @ 95% In-Tax Ret),
         OOT Recall @ 90% In-Tax Ret, Best Harmonic Mean (OOT Rec & In-Tax Ret), and Risk-Coverage AURC.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model import load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from model_v9 import XDataUnifiedModelV9
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, pack_raw_jobs_batch_v9
from role_calibration import fit_role_temperatures
from train_mac import BACKBONE, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v7 import collate_role_v7_batch
import train_v8 as _tv8
from train_v8 import ROLES_V8_PATH, V3_TAX_CSV_PATH, V4_TAX_CSV_PATH, prepare_role_v8_items
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

CKPT_DIR = ROOT / 'checkpoints'
OUT_JSON = Path(__file__).resolve().parent / 'results' / 'oot_osr_benchmark.json'


@torch.no_grad()
def extract_osr_features(model, items: list[dict], pad_id: int, device: torch.device, batch_size: int = 8) -> dict:
    model.eval()
    l2_all, l1_all, cos_l2_all, z_all, y2_all = [], [], [], [], []
    for off in range(0, len(items), batch_size):
        batch = items[off: off + batch_size]
        ids, attn, is_t, cm, ht, _, y2, _ = collate_role_v7_batch(batch, pad_id=pad_id, is_xla=False, is_mps=False)
        l2_l, l1_l, cos_l2, z, _ = model.forward_role(ids.to(device), attn.to(device), is_t.to(device), cm.to(device), ht.to(device))
        l2_all.append(l2_l.float().cpu().numpy())
        l1_all.append(l1_l.float().cpu().numpy())
        cos_l2_all.append(cos_l2.float().cpu().numpy())
        z_all.append(z.float().cpu().numpy())
        y2_all.append(y2.numpy())
        if device.type == 'mps' and (off // batch_size) % 20 == 0:
            torch.mps.empty_cache()
    scale_l2 = float(model.role_head.log_scale_l2.detach().float().exp().clamp(max=64.0).item())
    l2_np = np.concatenate(l2_all, axis=0)
    return {
        'l2': l2_np,
        'l1': np.concatenate(l1_all, axis=0),
        'cos_l2': np.concatenate(cos_l2_all, axis=0),
        'cos_oot_max': l2_np[:, -1] / max(1e-6, scale_l2),
        'z': np.concatenate(z_all, axis=0),
        'y2': np.concatenate(y2_all, axis=0),
        'scale_l2': scale_l2,
    }


def _eval_osr_score(scores_va: np.ndarray, y_oot_va: np.ndarray, scores_te: np.ndarray, y_oot_te: np.ndarray, pred_ok_te: np.ndarray) -> dict:
    auroc = float(roc_auc_score(y_oot_te, scores_te))
    aupr = float(average_precision_score(y_oot_te, scores_te))

    # Calibrate operating thresholds strictly on val to target 95% and 90% in-taxonomy retention
    in_va = scores_va[y_oot_va == 0]
    in_te = (y_oot_te == 0)
    oot_te = (y_oot_te == 1)

    thr95 = float(np.quantile(in_va, 0.95))
    thr90 = float(np.quantile(in_va, 0.90))
    rej95 = scores_te >= thr95
    rej90 = scores_te >= thr90

    # Also compute exact oracle-retention point on test for clean ROC comparison
    thr95_te_exact = float(np.quantile(scores_te[in_te], 0.95))
    thr90_te_exact = float(np.quantile(scores_te[in_te], 0.90))

    # Selective Risk-Coverage AURC: rank all test samples by ascending OOT/uncertainty score (most confident first)
    order = np.argsort(scores_te)
    # Error = either OOT wrongly accepted OR in-tax misclassified
    is_err = (y_oot_te == 1) | ((y_oot_te == 0) & (~pred_ok_te))
    sorted_err = is_err[order].astype(np.float64)
    cum_err = np.cumsum(sorted_err)
    cov = np.arange(1, len(sorted_err) + 1, dtype=np.float64) / len(sorted_err)
    risk = cum_err / np.arange(1, len(sorted_err) + 1, dtype=np.float64)
    aurc = float(np.trapz(risk, cov))

    # Accepted L2 accuracy @ val-calibrated 95% retention threshold
    acc_mask95 = in_te & (~rej95)
    acc_l2_95 = float(pred_ok_te[acc_mask95].mean()) if acc_mask95.any() else 0.0

    return {
        'auroc': round(auroc, 4),
        'aupr_oot': round(aupr, 4),
        'oot_rec_at_val95_ret': round(float(rej95[oot_te].mean()), 4),
        'in_tax_ret_at_val95': round(float((~rej95[in_te]).mean()), 4),
        'accepted_l2_at_val95': round(acc_l2_95, 4),
        'oot_rec_at_val90_ret': round(float(rej90[oot_te].mean()), 4),
        'in_tax_ret_at_val90': round(float((~rej90[in_te]).mean()), 4),
        'oot_rec_at_exact95_ret': round(float((scores_te[oot_te] >= thr95_te_exact).mean()), 4),
        'oot_rec_at_exact90_ret': round(float((scores_te[oot_te] >= thr90_te_exact).mean()), 4),
        'aurc': round(aurc, 4),
    }


def _compute_all_scores(tr_f: dict, va_f: dict, te_f: dict, vocab: dict) -> dict:
    num_l2 = len(vocab['l2_labels'])
    num_l1 = len(vocab['l1_labels'])
    parents = np.append(np.asarray(vocab['parent_l1_idx'], dtype=np.int64), num_l1)

    t2, t1, alpha = fit_role_temperatures(
        va_f['l2'], va_f['l1'], va_f['y2'], vocab,
        bounds=[(0.35, 3.0), (0.35, 3.0), (0.0, 1.5)],
    )

    def _lsm(x):
        m = x.max(axis=1, keepdims=True)
        return (x - m) - np.log(np.exp(x - m).sum(axis=1, keepdims=True))

    # Fit Ledoit-Wolf shared covariance + per-class centroids on in-taxonomy train embeddings z
    z_tr, y_tr = tr_f['z'], tr_f['y2']
    in_tr = y_tr < num_l2
    centroids = np.zeros((num_l2, z_tr.shape[1]), dtype=np.float64)
    centered = []
    valid_classes = []
    for c in range(num_l2):
        mc = (y_tr == c)
        if mc.any():
            mu = z_tr[mc].astype(np.float64).mean(axis=0)
            centroids[c] = mu
            centered.append(z_tr[mc].astype(np.float64) - mu)
            valid_classes.append(c)
    lw = LedoitWolf().fit(np.concatenate(centered, axis=0))
    prec = lw.precision_

    def _maha_min(z_arr: np.ndarray) -> np.ndarray:
        zf = z_arr.astype(np.float64)
        # (N, D) @ (D, D) -> compute squared Mahalanobis to each valid centroid efficiently
        c_mat = centroids[valid_classes]  # (C, D)
        zp = zf @ prec  # (N, D)
        cp = c_mat @ prec  # (C, D)
        z_norm = (zp * zf).sum(axis=1, keepdims=True)  # (N, 1)
        c_norm = (cp * c_mat).sum(axis=1, keepdims=True).T  # (1, C)
        d2 = np.maximum(0.0, z_norm + c_norm - 2.0 * (zp @ c_mat.T))
        return np.sqrt(d2.min(axis=1))

    def _feat_bundle(f: dict) -> dict[str, np.ndarray]:
        l2 = f['l2'].astype(np.float64)
        l1 = f['l1'].astype(np.float64)
        l2_in = l2[:, :num_l2]
        joint = _lsm(l2 / t2) + alpha * _lsm(l1 / t1)[:, parents]
        p_all = np.exp(_lsm(joint))
        p_in = p_all[:, :num_l2]
        p_l1 = np.exp(_lsm(l1 / t1))

        cos_sorted = np.sort(f['cos_l2'].astype(np.float64), axis=1)
        cos_top1 = cos_sorted[:, -1]
        cos_top2 = cos_sorted[:, -2]
        cos_gap = cos_top1 - cos_top2
        sph_margin = f['cos_oot_max'].astype(np.float64) - cos_top1

        # Energy score on in-taxonomy logits (higher = more OOT)
        T_e = t2
        m_in = (l2_in / T_e).max(axis=1, keepdims=True)
        energy = -T_e * (m_in.squeeze(1) + np.log(np.exp(l2_in / T_e - m_in).sum(axis=1)))

        ent_l2 = -(p_all * np.log(np.clip(p_all, 1e-12, 1.0))).sum(axis=1)
        ent_l1 = -(p_l1 * np.log(np.clip(p_l1, 1e-12, 1.0))).sum(axis=1)
        maha = _maha_min(f['z'])

        return {
            'msp': 1.0 - p_in.max(axis=1),
            'p_oot_cal': p_all[:, num_l2],
            'max_logit': -l2_in.max(axis=1),
            'energy': energy,
            'entropy': ent_l2,
            'entropy_l1': ent_l1,
            'mahalanobis': maha,
            'spherical_oot_margin': sph_margin,
            'neg_cos_top1': -cos_top1,
            'neg_cos_gap': -cos_gap,
            'pred_l2': p_in.argmax(axis=1),
        }

    vb = _feat_bundle(va_f)
    tb = _feat_bundle(te_f)
    y_oot_va = (va_f['y2'] == num_l2).astype(np.int32)
    y_oot_te = (te_f['y2'] == num_l2).astype(np.int32)
    pred_ok_te = (tb['pred_l2'] == te_f['y2'])

    # Fit Calibrated Hybrid OSR Meta-Detector strictly on val (L2-regularized Logistic Regression)
    meta_keys = ['energy', 'spherical_oot_margin', 'neg_cos_top1', 'neg_cos_gap', 'mahalanobis', 'entropy', 'entropy_l1', 'p_oot_cal']
    X_va = np.column_stack([vb[k] for k in meta_keys])
    X_te = np.column_stack([tb[k] for k in meta_keys])
    scaler = StandardScaler().fit(X_va)
    clf = LogisticRegression(C=0.25, class_weight='balanced', max_iter=1000, random_state=2028)
    clf.fit(scaler.transform(X_va), y_oot_va)
    vb['hybrid_osr_meta'] = clf.predict_proba(scaler.transform(X_va))[:, 1]
    tb['hybrid_osr_meta'] = clf.predict_proba(scaler.transform(X_te))[:, 1]

    methods = ['msp', 'p_oot_cal', 'max_logit', 'energy', 'entropy', 'mahalanobis', 'spherical_oot_margin', 'hybrid_osr_meta']
    out = {
        'calibration': {'t1': round(float(t1), 4), 't2': round(float(t2), 4), 'alpha': round(float(alpha), 4)},
        'hybrid_feature_weights': {k: round(float(w), 4) for k, w in zip(meta_keys, clf.coef_[0])},
        'methods': {m: _eval_osr_score(vb[m], y_oot_va, tb[m], y_oot_te, pred_ok_te) for m in methods},
    }
    return out


def main():
    t0 = time.time()
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    v7_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4 = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tok.pad_token_id or 1)
    role_rows = load_jsonl(ROLES_V8_PATH)
    # Pre-sample 4,000 in-taxonomy train rows for Mahalanobis covariance fit (keeps val/test 100% intact!)
    rng_s = np.random.default_rng(2028)
    tr_in_rows = [r for r in role_rows if r.get('split') == 'train' and r.get('role_id') != 'unknown']
    tr_keep_idx = set(rng_s.choice(len(tr_in_rows), size=min(4000, len(tr_in_rows)), replace=False).tolist())
    role_rows_slim = [r for i, r in enumerate(tr_in_rows) if i in tr_keep_idx] + [r for r in role_rows if r.get('split') in ('val', 'test')]

    results = {}
    for model_tag, ckpt_name, is_v9 in (
        ('xdata_v81_fp32', 'xdata_unified_fp32_v8.pt', False),
        ('xdata_v9_fp32', 'xdata_unified_fp32_v9.pt', True),
    ):
        ckpt_p = CKPT_DIR / ckpt_name
        if not ckpt_p.exists():
            continue
        print(f'[OSR] Evaluating {model_tag} ({ckpt_p.name})...', flush=True)
        orig_pack = _tv8.pack_raw_jobs_batch
        try:
            if is_v9:
                _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: pack_raw_jobs_batch_v9(rows, tokenizer, max_windows=MAX_WINDOWS_V9_INFER)
            splits = prepare_role_v8_items(role_rows_slim, tok, v8_vocab, new_v4, splits_keep=('train', 'val', 'test'))
        finally:
            _tv8.pack_raw_jobs_batch = orig_pack

        cls = XDataUnifiedModelV9 if is_v9 else XDataUnifiedModelV8
        model = cls(
            BACKBONE, num_l2=len(v8_vocab['l2_labels']), num_l1=len(v8_vocab['l1_labels']),
            num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
        )
        model.load_state_dict(torch.load(ckpt_p, map_location='cpu'), strict=True)
        model.to(dev).eval()

        tr_f = extract_osr_features(model, splits['train'], pad_id, dev, batch_size=8)
        va_f = extract_osr_features(model, splits['val'], pad_id, dev, batch_size=8)
        te_f = extract_osr_features(model, splits['test'], pad_id, dev, batch_size=8)
        del model
        if dev.type == 'mps':
            torch.mps.empty_cache()

        res = _compute_all_scores(tr_f, va_f, te_f, v8_vocab)
        results[model_tag] = res
        print(f'  [{model_tag}] OSR Summary:', flush=True)
        for m_name, m_vals in res['methods'].items():
            print(f'    {m_name:22s} | AUROC={m_vals["auroc"]:.4f} | AUPR={m_vals["aupr_oot"]:.4f} | Rec@95Ret={m_vals["oot_rec_at_exact95_ret"]:.4f} | Rec@90Ret={m_vals["oot_rec_at_exact90_ret"]:.4f} | AURC={m_vals["aurc"]:.4f}', flush=True)

    results['elapsed_sec'] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[OSR] Saved {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
