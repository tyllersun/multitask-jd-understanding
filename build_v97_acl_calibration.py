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
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from model_v95_tier1 import INDUSTRY_LABELS
from paths import resolve_model_root, resolve_pipelines_root
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, WINDOW_OVERLAP_CHARS_V9

ROOT = resolve_model_root(__file__)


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
    num_ind: int = len(INDUSTRY_LABELS),
    cal_t1: float = 1.0,
    cal_t2: float = 1.0,
    cal_alpha: float = 0.0,
    alphas: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12),
    default_alpha: float = 0.08,
    ind_l1_conflict_thr: float = 0.05,
) -> tuple[dict[str, np.ndarray], dict]:
    """Fit Split Conformal quantiles, Ledoit-Wolf Hybrid OSR, and P(L1|Industry) on a dev split."""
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

    has_oot_col = l2_arr.shape[1] > num_l2
    parents_ext = np.append(parents, num_l1) if has_oot_col else parents
    t2_safe = max(0.05, float(cal_t2))
    t1_safe = max(0.05, float(cal_t1))
    joint = _log_softmax(l2_arr / t2_safe) + float(cal_alpha) * _log_softmax(l1_arr / t1_safe)[:, parents_ext]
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

    # Zero-retrain Hybrid OSR: shrunk L2 centroids + Ledoit-Wolf precision + Energy + Spherical margin
    centroids = w_l2_n.copy()
    z_in = z_arr[in_dev]
    y_in = y_arr[in_dev]
    for c in range(num_l2):
        mc = y_in == c
        if int(mc.sum()) >= 3:
            mu_c = _l2_normalize(z_in[mc].mean(axis=0))
            centroids[c] = _l2_normalize(0.5 * centroids[c] + 0.5 * mu_c)

    if n_cal >= 4:
        lw_precision = LedoitWolf().fit(z_in - centroids[y_in]).precision_
    else:
        lw_precision = np.eye(centroids.shape[1], dtype=np.float64)

    z_p = z_arr @ lw_precision
    c_p = centroids @ lw_precision
    d2 = np.maximum(
        0.0,
        (z_p * z_arr).sum(axis=1, keepdims=True)
        + (c_p * centroids).sum(axis=1, keepdims=True).T
        - 2.0 * (z_p @ centroids.T),
    )
    maha_min = np.sqrt(d2.min(axis=1))
    unscaled_energy = -_logsumexp(l2_arr[:, :num_l2], axis=1, keepdims=False)
    sph_oot_margin = (z_arr @ w_oot_n.T).max(axis=1) - (z_arr @ w_l2_n.T).max(axis=1)
    p_oot = probs[:, num_l2] if has_oot_col else np.zeros(len(y_arr), dtype=np.float64)

    X_osr = np.column_stack([maha_min, unscaled_energy, sph_oot_margin, p_oot])
    osr_mu = X_osr.mean(axis=0)
    osr_sd = np.maximum(1e-6, X_osr.std(axis=0))
    X_osr_std = (X_osr - osr_mu) / osr_sd

    y_oot = (y_arr == num_l2).astype(np.int64)
    if int(y_oot.sum()) >= 1 and int((1 - y_oot).sum()) >= 1:
        clf_osr = LogisticRegression(C=0.5, class_weight='balanced', max_iter=500)
        clf_osr.fit(X_osr_std, y_oot)
        osr_coef = clf_osr.coef_[0].astype(np.float64)
        osr_intercept = np.asarray([float(clf_osr.intercept_[0])], dtype=np.float64)
        osr_scores = clf_osr.decision_function(X_osr_std)
        dev_auroc = float(roc_auc_score(y_oot, osr_scores))
    else:
        osr_coef = np.asarray([1.5, 0.5, 0.5, 0.25], dtype=np.float64)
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
            'feature_names': ['mahalanobis', 'energy', 'spherical_oot_margin', 'p_oot'],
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
) -> dict:
    """Run exported INT8 ONNX model over ``dev`` rows, fit ACL calibration, and write into bundle."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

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
    arrays, meta = fit_acl_calibration(
        l2_logits, l1_logits, z_doc, ind_logits, y_l2,
        w_l2=w_l2, w_oot=w_oot, parent_l1_idx=parent_l1_idx, num_ind=len(ind_labels),
        cal_t1=float(calib.get('t1', 1.0)),
        cal_t2=float(calib.get('t2', 1.0)),
        cal_alpha=float(calib.get('alpha', 0.0)),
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
    args = parser.parse_args()

    summary = calibrate_onnx_bundle_on_dev(
        args.bundle_dir, args.dev_jsonl, args.ckpt,
        max_rows=args.max_rows, batch_size=args.batch_size, threads=args.threads,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
