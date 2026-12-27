#!/usr/bin/env python3
"""Package, export span_heads.npz, calibrate acl_calibration.npz, and verify the V11 Arm 3 INT8 ONNX bundle."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from build_v97_acl_calibration import (  # noqa: E402
    _softmax,
    build_role_skill_pmi_matrix,
    compute_lexicon_skill_osr_features,
    fit_acl_calibration,
)
from export_onnx_v97 import _export_span_heads_v97_npz, _numpy_span_details_v97  # noqa: E402
from model_v11_fast import V11ModelConfig, XDataUnifiedModelV11Fast, attach_v11_ffn_qat  # noqa: E402
from raw_chunker_v11 import collate_active_windows_v11, pack_raw_jobs_batch_v11  # noqa: E402
from role_calibration import fit_role_temperatures  # noqa: E402


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _binary_f1_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> float:
    if labels is None:
        labels = [int(c) for c in np.unique(y_true)]
    scores = []
    for c in labels:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            scores.append(2.0 * tp / denom)
        elif int(np.sum(y_true == c)) > 0:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0


def _coral_cls_probs(sen_cls_logits: np.ndarray, sen_coral_logits: np.ndarray) -> np.ndarray:
    p_ce = _softmax(sen_cls_logits.astype(np.float64))
    n, num_cls = p_ce.shape
    if sen_coral_logits.shape != (n, num_cls - 1):
        return p_ce
    cum = _sigmoid_np(sen_coral_logits.astype(np.float64))
    p_coral = np.empty_like(p_ce)
    p_coral[:, 0] = np.maximum(0.0, 1.0 - cum[:, 0])
    for ci in range(1, num_cls - 1):
        p_coral[:, ci] = np.maximum(0.0, cum[:, ci - 1] - cum[:, ci])
    p_coral[:, -1] = np.maximum(0.0, cum[:, -1])
    p_coral /= np.maximum(1e-9, p_coral.sum(axis=1, keepdims=True))
    return 0.5 * p_ce + 0.5 * p_coral


def _calibrate_ai_bias(
    ai_logits: np.ndarray,
    dev_rows: list[dict],
    ai_labels: list[str],
    *,
    max_hn_fpr: float = 0.08,
) -> tuple[list[float], float, float, float | None, int]:
    ai_to_i = {k: i for i, k in enumerate(ai_labels)}
    valid = [i for i, r in enumerate(dev_rows) if r.get('ai_adoption_level') in ai_to_i]
    if not valid:
        return [0.0] * len(ai_labels), 0.0, 0.0, None, 0
    logits = ai_logits[valid].astype(np.float64)
    y_ai = np.asarray([ai_to_i[dev_rows[i]['ai_adoption_level']] for i in valid], dtype=np.int64)
    present_cls = [int(c) for c in np.unique(y_ai)]
    hn_mask = np.asarray([bool(dev_rows[i].get('ai_has_kw')) and y_ai[k] == 0 for k, i in enumerate(valid)], dtype=bool)
    n_hn = int(hn_mask.sum())

    raw_pred = np.argmax(logits, axis=1)
    mf1_raw = _macro_f1_np(y_ai, raw_pred, present_cls)
    raw_hn_fpr = float(np.mean(raw_pred[hn_mask] > 0)) if n_hn > 0 else None

    grid = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5)
    best_constrained: tuple[float, float, list[float], float | None] | None = None
    best_any: tuple[float, float, list[float], float | None] | None = None
    for b1 in grid:
        for b2 in grid:
            for b3 in grid:
                bias = np.asarray([0.0, b1, b2, b3], dtype=np.float64)
                pred = np.argmax(logits + bias[None, :], axis=1)
                mf1 = _macro_f1_np(y_ai, pred, present_cls)
                l1_norm = abs(b1) + abs(b2) + abs(b3)
                hn_fpr = float(np.mean(pred[hn_mask] > 0)) if n_hn > 0 else None
                key = (mf1, -l1_norm)
                if best_any is None or key > (best_any[0], best_any[1]):
                    best_any = (mf1, -l1_norm, [0.0, float(b1), float(b2), float(b3)], hn_fpr)
                if n_hn == 0 or (hn_fpr is not None and hn_fpr <= max_hn_fpr):
                    if best_constrained is None or key > (best_constrained[0], best_constrained[1]):
                        best_constrained = (mf1, -l1_norm, [0.0, float(b1), float(b2), float(b3)], hn_fpr)
    chosen = best_constrained if best_constrained is not None else best_any
    assert chosen is not None
    return chosen[2], mf1_raw, chosen[0], chosen[3] if n_hn > 0 else raw_hn_fpr, n_hn


def _calibrate_hybrid_thr(hybrid_logits: np.ndarray, dev_rows: list[dict]) -> tuple[float, float]:
    valid = [i for i, r in enumerate(dev_rows) if not r.get('is_oot') and r.get('role_id')]
    if not valid:
        return 0.50, 0.0
    probs = _sigmoid_np(hybrid_logits[valid].astype(np.float64))
    y_hyb = np.asarray([1 if dev_rows[i].get('secondary_l2_role') else 0 for i in valid], dtype=np.int64)
    best_thr, best_f1 = 0.50, -1.0
    for thr in np.linspace(0.25, 0.90, 27):
        f1 = _binary_f1_np(y_hyb, (probs >= thr).astype(np.int64))
        if (f1 > best_f1 + 1e-12) or (abs(f1 - best_f1) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)):
            best_thr, best_f1 = float(round(thr, 3)), f1
    return best_thr, best_f1


def _calibrate_sen_has_thr(
    sen_has_logits: np.ndarray,
    sen_cls_logits: np.ndarray,
    sen_coral_logits: np.ndarray,
    dev_rows: list[dict],
    sen_spec_labels: list[str],
) -> tuple[float, float]:
    sen_all = ['unspecified'] + list(sen_spec_labels)
    sen_to_i = {k: i for i, k in enumerate(sen_all)}
    valid = [
        i
        for i, r in enumerate(dev_rows)
        if r.get('sen_supervise', True) and r.get('seniority_level') in sen_to_i
    ]
    if not valid:
        return 0.50, 0.0
    y_sen = np.asarray([sen_to_i[dev_rows[i]['seniority_level']] for i in valid], dtype=np.int64)
    has_p = _sigmoid_np(sen_has_logits[valid].astype(np.float64))
    p_sen = _coral_cls_probs(sen_cls_logits[valid], sen_coral_logits[valid])
    cls_p = np.argmax(p_sen, axis=1) + 1
    present_cls = [int(c) for c in np.unique(y_sen)]
    best_thr, best_mf1 = 0.50, -1.0
    for thr in np.linspace(0.25, 0.85, 25):
        pred = np.where(has_p >= thr, cls_p, 0)
        mf1 = _macro_f1_np(y_sen, pred, present_cls)
        if (mf1 > best_mf1 + 1e-12) or (abs(mf1 - best_mf1) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)):
            best_thr, best_mf1 = float(round(thr, 3)), mf1
    return best_thr, best_mf1


def _calibrate_mgr_bias(
    mgr_logits: np.ndarray,
    dev_rows: list[dict],
    mgr_labels: list[str],
    *,
    min_gain: float = 0.003,
) -> tuple[list[float], float, float]:
    mgr_to_i = {k: i for i, k in enumerate(mgr_labels)}
    valid = [
        i
        for i, r in enumerate(dev_rows)
        if r.get('mgr_supervise', True) and str(r.get('is_people_manager') or '').lower() in mgr_to_i
    ]
    if not valid:
        return [0.0] * len(mgr_labels), 0.0, 0.0
    logits = mgr_logits[valid].astype(np.float64)
    y_mgr = np.asarray([mgr_to_i[str(dev_rows[i]['is_people_manager']).lower()] for i in valid], dtype=np.int64)
    present_cls = [int(c) for c in np.unique(y_mgr)]
    true_idx = mgr_to_i.get('true', 1)

    raw_pred = np.argmax(logits, axis=1)
    mf1_raw = _macro_f1_np(y_mgr, raw_pred, present_cls)
    best_mf1 = mf1_raw
    best_true_f1 = _binary_f1_np((y_mgr == true_idx).astype(np.int64), (raw_pred == true_idx).astype(np.int64))
    best_l1 = 0.0
    best_bias = [0.0] * len(mgr_labels)

    b_true_grid = (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
    b_unspec_grid = (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
    for bt in b_true_grid:
        for bu in b_unspec_grid:
            bias_vec = np.zeros((len(mgr_labels),), dtype=np.float64)
            if true_idx < len(bias_vec):
                bias_vec[true_idx] = bt
            if 'unspecified' in mgr_to_i:
                bias_vec[mgr_to_i['unspecified']] = bu
            pred = np.argmax(logits + bias_vec[None, :], axis=1)
            mf1 = _macro_f1_np(y_mgr, pred, present_cls)
            tf1 = _binary_f1_np((y_mgr == true_idx).astype(np.int64), (pred == true_idx).astype(np.int64))
            l1 = abs(bt) + abs(bu)
            if (mf1, tf1, -l1) > (best_mf1, best_true_f1, -best_l1):
                best_mf1, best_true_f1, best_l1 = mf1, tf1, l1
                best_bias = [float(x) for x in bias_vec.tolist()]

    if best_mf1 >= mf1_raw + min_gain:
        return best_bias, mf1_raw, best_mf1
    return [0.0] * len(mgr_labels), mf1_raw, mf1_raw


def _calibrate_qf_thresholds(
    qf_logits: np.ndarray,
    dev_rows: list[dict],
    *,
    min_body_chars: int = 30,
) -> tuple[float, float]:
    valid = [
        i
        for i, r in enumerate(dev_rows)
        if str(r.get('quality_flag') or 'clean') == 'clean'
        and len(str(r.get('body') or '').strip()) >= min_body_chars
    ]
    if len(valid) < 50:
        return 0.78, 0.70
    probs = _softmax(qf_logits[valid].astype(np.float64))
    p_mismatch = probs[:, 1]
    p_non_jd = probs[:, 2]
    qf_mismatch_min = round(float(np.clip(np.quantile(p_mismatch, 0.998) + 0.05, 0.35, 0.78)), 3)
    qf_non_jd_min = round(float(np.clip(np.quantile(p_non_jd, 0.998) + 0.05, 0.45, 0.70)), 3)
    return qf_mismatch_min, qf_non_jd_min


def _encode_raw_meta(
    texts: list[str], tok: Tokenizer, vocab_size: int, max_length: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    encs = [tok.encode(t) for t in texts]
    ml = max(4, min(max_length, max((len(e.ids) for e in encs), default=4)))
    ids = np.ones((len(texts), ml), dtype=np.int64)
    att = np.zeros((len(texts), ml), dtype=np.int64)
    for bi, enc in enumerate(encs):
        sl = min(ml, len(enc.ids))
        if sl > 0:
            arr = np.clip(np.asarray(enc.ids[:sl], dtype=np.int64), 0, vocab_size - 1)
            ids[bi, :sl] = arr
            att[bi, :sl] = (arr != 1).astype(np.int64)
    return ids, att


def build_v110_prod_bundle(
    *,
    arm3_dir: Path,
    v100_manifest: Path,
    dev_jsonl: Path,
    out_dir: Path,
    version: str = 'v110',
    excluded_non_skills_json: Path | None = None,
    threads: int = 4,
    batch_size: int = 8,
    thr_ascii: float = 0.25,
    thr_cjk: float = 0.50,
    min_dev_l2_acc: float = 0.80,
    enable_skill_pmi_osr: bool = False,
    pmi_min_skill_count: int = 15,
    pmi_max_skills: int = 3000,
) -> dict:
    """Assemble a production-ready V11 INT8 ONNX bundle with calibrated Stage-2 and ACL artifacts."""
    t0 = time.time()
    src_onnx_dir = arm3_dir / 'onnx_bundle'
    src_ckpt = arm3_dir / 'arm3_6l_ffn2048_qat.pt'
    if not src_ckpt.is_file():
        pts = sorted(arm3_dir.glob('*.pt'))
        if pts:
            src_ckpt = pts[0]
    out_dir.mkdir(parents=True, exist_ok=True)

    for fn in ('xdata_v11_main_int8.onnx', 'xdata_v11_meta_encoder_int8.onnx', 'tokenizer.json'):
        shutil.copy2(src_onnx_dir / fn, out_dir / fn)

    ckpt = torch.load(str(src_ckpt), map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    zero_emb = int((sd['encoder.embeddings.word_embeddings.weight'].float().norm(dim=1) < 1e-6).sum().item())
    if zero_emb > 100:
        raise RuntimeError(f'Corrupted checkpoint: {zero_emb} zero embedding rows!')

    tok = Tokenizer.from_file(str(out_dir / 'tokenizer.json'))
    vocab_size = int(tok.get_vocab_size())
    cfg_d = dict(ckpt.get('config') or {})
    cfg_d['backbone_from_config'] = True
    cfg_d['vocab_size'] = vocab_size
    cfg_d['enable_ffn_qat'] = False
    cfg_d.setdefault('span_refiner_mode', 'hybrid_conv_attn')
    cfg = V11ModelConfig.from_dict(cfg_d)
    model = XDataUnifiedModelV11Fast(cfg)
    if any('.linear.weight' in k for k in sd.keys()):
        attach_v11_ffn_qat(
            model,
            clip_val=float(cfg.ffn_outlier_clip_val or 6.0),
            qat_enabled=False,
            keep_clip_on_export=bool(cfg.ffn_keep_clip_on_export),
            skip_last_n_layers=int(cfg.fp32_last_n_ffn_output),
            skip_ffn_layers=cfg.fp32_ffn_output_layers,
            wrap_attn_output=bool(cfg.wrap_attn_output_qat),
            skip_attn_output_layers=cfg.fp32_attn_output_layers,
        )
    model.load_state_dict(sd, strict=True)
    model.eval()

    w_l2 = sd['role_head.w_l2'].detach().float().numpy()
    w_oot = sd['role_head.w_oot'].detach().float().numpy()

    span_npz_path = out_dir / 'span_heads.npz'
    _export_span_heads_v97_npz(model, span_npz_path)

    # Stage-2 NumPy vs PyTorch numerical parity check
    rng = np.random.default_rng(42)
    h_np = rng.normal(0.0, 0.5, size=(16, cfg.hidden_size)).astype(np.float32)
    z_np = rng.normal(0.0, 1.0, size=(16, 5)).astype(np.float32)
    s_np = np.array([1, 2, 4, 7, 10], dtype=np.int64)
    e_np = np.array([1, 4, 6, 9, 13], dtype=np.int64)
    with np.load(span_npz_path) as sp_npz:
        sp_w = {k: sp_npz[k] for k in sp_npz.files}
    cat_np, asrt_np = _numpy_span_details_v97(h_np, z_np, s_np, e_np, sp_w)
    with torch.no_grad():
        h_t = torch.from_numpy(h_np).unsqueeze(0)
        z_t = torch.from_numpy(z_np).unsqueeze(0)
        b_t = torch.zeros(len(s_np), dtype=torch.long)
        cat_t, asrt_t = model.span_head.forward_span_details(
            h_t, z_t, b_t, torch.from_numpy(s_np), torch.from_numpy(e_np)
        )
    cat_diff = float(np.max(np.abs(cat_np - cat_t.numpy())))
    asrt_diff = float(np.max(np.abs(asrt_np - asrt_t.numpy())))
    if cat_diff >= 1e-4 or asrt_diff >= 1e-4:
        raise AssertionError(f'Stage-2 span parity failed: cat={cat_diff}, assert={asrt_diff}')
    del model, sd, ckpt

    manifest = json.loads(v100_manifest.read_text(encoding='utf-8'))
    manifest['model_name'] = 'xdata-unified-onnx-v97'
    manifest['version'] = str(version)
    manifest['arch_variant'] = 'xdata_v11_fast'
    manifest['chunker_version'] = 'v11_sentence_aligned'
    manifest['onnx_filename'] = 'xdata_v11_main_int8.onnx'
    manifest['meta_onnx_filename'] = 'xdata_v11_meta_encoder_int8.onnx'
    manifest['meta_max_tokens'] = 24
    manifest['window_overlap_chars'] = 0

    excluded_non_skills_count = len((manifest.get('lexicon') or {}).get('excluded_non_skills') or ())
    positive_skills_pruned_count = 0
    if excluded_non_skills_json is not None and excluded_non_skills_json.is_file():
        ex_raw = json.loads(excluded_non_skills_json.read_text(encoding='utf-8'))
        ex_in = ex_raw.get('excluded_non_skills', []) if isinstance(ex_raw, dict) else (ex_raw if isinstance(ex_raw, list) else [])
        lex = dict(manifest.get('lexicon') or {})
        existing_ex = list(lex.get('excluded_non_skills') or [])
        merged_map: dict[str, str] = {}
        for t in existing_ex + list(ex_in):
            ts = str(t or '').strip()
            if ts:
                merged_map.setdefault(ts.lower(), ts)
        merged_ex = sorted(merged_map.values(), key=lambda s: s.lower())
        lex['excluded_non_skills'] = merged_ex
        excluded_low = set(merged_map.keys())
        pos_map = dict(lex.get('positive_skills') or {})
        pruned_pos_map = {
            k: v for k, v in pos_map.items()
            if str(k).strip().lower() not in excluded_low
            and str((v or {}).get('canonical_name') or k).strip().lower() not in excluded_low
        }
        positive_skills_pruned_count = len(pos_map) - len(pruned_pos_map)
        lex['positive_skills'] = pruned_pos_map
        manifest['lexicon'] = lex
        excluded_non_skills_count = len(merged_ex)

    calib = dict(manifest.get('calibration') or {})
    calib['backbone'] = (
        f'intfloat/multilingual-e5-base ({str(version).upper()} {cfg.num_layers}L '
        f'FFN{cfg.intermediate_size} Outlier-QAT {vocab_size // 1000}K pruned)'
    )
    calib['max_windows'] = 6
    calib['max_window_tokens'] = 384
    calib['overlap_chars'] = 0
    calib['t2'] = 1.0
    calib['t1'] = 1.0
    calib['alpha'] = 0.0
    calib['thr_ascii'] = float(thr_ascii)
    calib['thr_cjk'] = float(thr_cjk)
    calib['span_thresholds'] = {
        'ascii_settle_min_prob': round(1.0 / (1.0 + math.exp(-float(thr_ascii))), 4),
        'cjk_settle_min_prob': round(1.0 / (1.0 + math.exp(-float(thr_cjk))), 4),
    }
    manifest['calibration'] = calib

    l2_labels = list(manifest['vocab']['l2_labels'])
    l1_labels = list(manifest['vocab']['l1_labels'])
    parent_l1_idx = list(manifest['vocab']['parent_l1_idx'])
    ind_labels = list(manifest['tier1_vocab']['industry_labels'])
    sen_spec_labels = list(manifest['tier1_vocab']['seniority_spec_labels'])
    mgr_labels = list(manifest['tier1_vocab'].get('manager_labels') or ('false', 'true', 'unspecified'))
    ai_labels = list(manifest['tier1_vocab']['ai_adoption_labels'])
    pos_lex = (manifest.get('lexicon') or {}).get('positive_skills') or {}
    pos_lex_lower = {
        str(k).strip().lower(): str((v or {}).get('canonical_name') or k).strip().lower()
        for k, v in pos_lex.items()
        if str(k).strip()
    }
    num_l2 = len(l2_labels)
    l2_to_idx = {k: i for i, k in enumerate(l2_labels)}

    dev_rows = []
    role_skill_counts: dict[str, dict[str, int]] = {}
    global_skill_counts: Counter[str] = Counter()
    with dev_jsonl.open(encoding='utf-8') as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            sp = r.get('split')
            if sp == 'dev':
                dev_rows.append(r)
            elif enable_skill_pmi_osr and sp == 'train' and not r.get('is_oot'):
                rid = str(r.get('role_id') or '').strip()
                if rid not in l2_to_idx:
                    continue
                sk_list = r.get('skills') or []
                if not sk_list:
                    continue
                rmap = role_skill_counts.setdefault(rid, {})
                seen_doc: set[str] = set()
                for sk in sk_list:
                    raw_term = str((sk or {}).get('term') or '').strip().lower() if isinstance(sk, dict) else ''
                    if not raw_term:
                        continue
                    cname = pos_lex_lower.get(raw_term, raw_term)
                    if len(cname) < 2 and cname not in ('c', 'r'):
                        continue
                    if cname in seen_doc:
                        continue
                    seen_doc.add(cname)
                    rmap[cname] = rmap.get(cname, 0) + 1
                    global_skill_counts[cname] += 1
    if not dev_rows:
        raise ValueError(f'No split="dev" rows found in {dev_jsonl}')

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False

    meta_sess = ort.InferenceSession(
        str(out_dir / 'xdata_v11_meta_encoder_int8.onnx'),
        sess_options=opts,
        providers=['CPUExecutionProvider'],
    )
    main_sess = ort.InferenceSession(
        str(out_dir / 'xdata_v11_main_int8.onnx'),
        sess_options=opts,
        providers=['CPUExecutionProvider'],
    )
    role_fetches = [
        'role_l2_logits',
        'role_l1_logits',
        'industry_logits',
        'z_doc',
        'manager_logits',
        'ai_logits',
        'hybrid_logit',
        'seniority_has_logit',
        'seniority_cls_logits',
        'seniority_coral_logits',
        'quality_flag_logits',
    ]
    ro = ort.RunOptions()
    ro.only_execute_path_to_fetches = True

    tok.enable_truncation(max_length=384)
    tok.no_padding()

    def _tok_call(texts, *, truncation: bool = True, max_length: int = 384, return_offsets_mapping: bool = True):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if truncation:
            tok.enable_truncation(max_length=max_length)
        encs = tok.encode_batch(items)
        ids = [list(e.ids) for e in encs]
        offs = [list(e.offsets) for e in encs]
        if single:
            return {'input_ids': ids[0], 'offset_mapping': offs[0]} if return_offsets_mapping else {'input_ids': ids[0]}
        return {'input_ids': ids, 'offset_mapping': offs} if return_offsets_mapping else {'input_ids': ids}

    packed_all = pack_raw_jobs_batch_v11(dev_rows, _tok_call, max_windows=6, max_window_tokens=384)
    order = sorted(
        range(len(dev_rows)),
        key=lambda i: (len(packed_all[i]['windows']), max(w['length'] for w in packed_all[i]['windows'])),
    )

    n_rows = len(dev_rows)
    l2_logits = np.zeros((n_rows, num_l2 + 1), dtype=np.float32)
    l1_logits = np.zeros((n_rows, len(l1_labels) + 1), dtype=np.float32)
    z_doc = np.zeros((n_rows, int(w_l2.shape[1])), dtype=np.float32)
    ind_logits = np.zeros((n_rows, len(ind_labels)), dtype=np.float32)
    mgr_logits = np.zeros((n_rows, len(mgr_labels)), dtype=np.float32)
    ai_logits = np.zeros((n_rows, len(ai_labels)), dtype=np.float32)
    hybrid_logit = np.zeros((n_rows,), dtype=np.float32)
    sen_has_logit = np.zeros((n_rows,), dtype=np.float32)
    sen_cls_logits = np.zeros((n_rows, len(sen_spec_labels)), dtype=np.float32)
    sen_coral_logits = np.zeros((n_rows, len(sen_spec_labels) - 1), dtype=np.float32)
    qf_logits = np.zeros((n_rows, 3), dtype=np.float32)

    bs = max(1, int(batch_size))
    for b_idx in range((n_rows + bs - 1) // bs):
        idxs = order[b_idx * bs : (b_idx + 1) * bs]
        sub_rows = [dev_rows[i] for i in idxs]
        sub_packed = [packed_all[i] for i in idxs]
        col = collate_active_windows_v11(sub_packed, pad_id=1)

        co_texts = [str(r.get('company_name') or '').strip()[:80] for r in sub_rows]
        ind_texts = [
            '' if str(r.get('source') or '').strip().lower() == 'taiwanjobs' else str(r.get('industry_raw') or '').strip()[:80]
            for r in sub_rows
        ]
        co_ids, co_att = _encode_raw_meta(co_texts, tok, vocab_size, max_length=24)
        ind_ids, ind_att = _encode_raw_meta(ind_texts, tok, vocab_size, max_length=24)
        hco = np.asarray([1.0 if s else 0.0 for s in co_texts], dtype=np.float32)
        hind = np.asarray([1.0 if s else 0.0 for s in ind_texts], dtype=np.float32)

        v_co = meta_sess.run(None, {'input_ids': co_ids, 'attention_mask': co_att})[0].astype(np.float32) * hco[:, None]
        v_ind = meta_sess.run(None, {'input_ids': ind_ids, 'attention_mask': ind_att})[0].astype(np.float32) * hind[:, None]

        feed = {
            'input_ids': np.clip(col['input_ids'].numpy(), 0, vocab_size - 1).astype(np.int64),
            'attention_mask': col['attention_mask'].numpy().astype(np.int64),
            'is_title_mask': col['is_title_mask'].numpy().astype(np.int64),
            'is_body_mask': col['is_body_mask'].numpy().astype(np.int64),
            'doc_ids': col['doc_ids'].numpy().astype(np.int64),
            'win_pos_ids': col['win_pos_ids'].numpy().astype(np.int64),
            'has_title': col['has_title'].numpy().astype(np.float32),
            'v_co': v_co,
            'v_ind_raw': v_ind,
            'has_co': hco,
            'has_ind_raw': hind,
        }
        outs = dict(zip(role_fetches, main_sess.run(role_fetches, feed, ro), strict=True))
        for bi, orig_i in enumerate(idxs):
            l2_logits[orig_i] = outs['role_l2_logits'][bi]
            l1_logits[orig_i] = outs['role_l1_logits'][bi]
            ind_logits[orig_i] = outs['industry_logits'][bi]
            z_doc[orig_i] = outs['z_doc'][bi]
            mgr_logits[orig_i] = outs['manager_logits'][bi]
            ai_logits[orig_i] = outs['ai_logits'][bi]
            hybrid_logit[orig_i] = float(np.asarray(outs['hybrid_logit'][bi]).reshape(-1)[0])
            sen_has_logit[orig_i] = float(np.asarray(outs['seniority_has_logit'][bi]).reshape(-1)[0])
            sen_cls_logits[orig_i] = outs['seniority_cls_logits'][bi]
            sen_coral_logits[orig_i] = outs['seniority_coral_logits'][bi]
            qf_logits[orig_i] = outs['quality_flag_logits'][bi]

    y_l2 = np.asarray(
        [
            num_l2 if bool(r.get('is_oot')) else l2_to_idx.get(str(r.get('role_id') or '').strip(), num_l2)
            for r in dev_rows
        ],
        dtype=np.int64,
    )
    in_mask = y_l2 < num_l2
    dev_l2_acc = float(np.mean(np.argmax(l2_logits[in_mask, :num_l2], axis=1) == y_l2[in_mask]))
    if dev_l2_acc < min_dev_l2_acc:
        raise RuntimeError(f'Dev L2 accuracy {dev_l2_acc:.4f} dropped below {min_dev_l2_acc:.2f}!')

    # 1. Float64 Role temperature & hierarchy calibration (return order: t2, t1, alpha)
    cal_t2, cal_t1, cal_alpha = fit_role_temperatures(
        l2_logits,
        l1_logits,
        y_l2,
        manifest['vocab'],
        bounds=((0.3, 3.0), (0.3, 3.0), (0.0, 1.0)),
    )
    calib['t2'] = round(float(cal_t2), 4)
    calib['t1'] = round(float(cal_t1), 4)
    calib['alpha'] = round(float(cal_alpha), 4)

    # 2. Tier-1 head threshold/bias calibration strictly on V11 dev
    ai_bias, ai_dev_mf1_raw, ai_dev_mf1_cal, ai_dev_hn_fpr, ai_dev_n_hn = _calibrate_ai_bias(
        ai_logits, dev_rows, ai_labels, max_hn_fpr=0.08
    )
    mgr_bias, mgr_dev_mf1_raw, mgr_dev_mf1_cal = _calibrate_mgr_bias(mgr_logits, dev_rows, mgr_labels)
    qf_mismatch_min, qf_non_jd_min = _calibrate_qf_thresholds(qf_logits, dev_rows, min_body_chars=30)
    hybrid_gate_thr, hybrid_dev_f1 = _calibrate_hybrid_thr(hybrid_logit, dev_rows)
    sen_has_thr, sen_dev_mf1 = _calibrate_sen_has_thr(
        sen_has_logit, sen_cls_logits, sen_coral_logits, dev_rows, sen_spec_labels
    )
    calib['ai_bias'] = ai_bias
    calib['mgr_bias'] = mgr_bias
    calib['hybrid_gate_thr'] = hybrid_gate_thr
    calib['sen_has_thr'] = sen_has_thr
    t1_thr = dict(calib.get('tier1_thresholds') or {})
    t1_thr['hybrid_min_prob'] = hybrid_gate_thr
    t1_thr['sen_has_signal_min'] = sen_has_thr
    t1_thr['qf_mismatch_min'] = qf_mismatch_min
    t1_thr['qf_non_jd_min'] = qf_non_jd_min
    t1_thr.setdefault('qf_min_body_chars', 30)
    calib['tier1_thresholds'] = t1_thr

    # 3. Fit 4D ACL calibration baseline
    arrays_4d, meta_4d = fit_acl_calibration(
        l2_logits,
        l1_logits,
        z_doc,
        ind_logits,
        y_l2,
        w_l2=w_l2,
        w_oot=w_oot,
        parent_l1_idx=parent_l1_idx,
        num_ind=len(ind_labels),
        cal_t1=cal_t1,
        cal_t2=cal_t2,
        cal_alpha=cal_alpha,
    )
    osr_4d_auroc = float(meta_4d['osr_calibration']['dev_auroc'])
    osr_7d_auroc: float | None = None
    arrays, meta = arrays_4d, meta_4d
    osr_selected_dim = 4
    pmi_n_skills = 0

    # 4. Fit 7D KG Skill-PMI OSR (strictly from split == 'train', zero leakage)
    if enable_skill_pmi_osr and role_skill_counts:
        lex_cnames = set(pos_lex_lower.values())
        eligible_skills = [
            (cnt, sk)
            for sk, cnt in global_skill_counts.items()
            if sk in lex_cnames or cnt >= int(pmi_min_skill_count)
        ]
        eligible_skills.sort(key=lambda pair: (-pair[0], pair[1]))
        kept_skills = {sk for _, sk in eligible_skills[: max(0, int(pmi_max_skills))]}
        filtered_counts = {
            rid: {sk: cnt for sk, cnt in rmap.items() if sk in kept_skills}
            for rid, rmap in role_skill_counts.items()
        }
        pmi_mat, sk_names = build_role_skill_pmi_matrix(filtered_counts, l2_labels)
        pmi_n_skills = len(sk_names)
        if sk_names:
            pred_top1_idx = np.argmax(l2_logits[:, :num_l2], axis=1)
            p_l2_dev = _softmax(l2_logits[:, :num_l2] / max(0.05, float(cal_t2)))
            csets_idx = [
                [int(c) for c in np.argsort(-p_l2_dev[ri])[:3] if p_l2_dev[ri, int(c)] >= 0.10]
                or [int(pred_top1_idx[ri])]
                for ri in range(n_rows)
            ]
            skill_osr_features = compute_lexicon_skill_osr_features(
                [r.get('title') for r in dev_rows],
                [r.get('body') for r in dev_rows],
                pred_top1_idx,
                csets_idx,
                pos_lex,
                pmi_mat,
                sk_names,
            )
            arrays_7d, meta_7d = fit_acl_calibration(
                l2_logits,
                l1_logits,
                z_doc,
                ind_logits,
                y_l2,
                w_l2=w_l2,
                w_oot=w_oot,
                parent_l1_idx=parent_l1_idx,
                num_ind=len(ind_labels),
                cal_t1=cal_t1,
                cal_t2=cal_t2,
                cal_alpha=cal_alpha,
                skill_osr_features=skill_osr_features,
                osr_skill_role_pmi=pmi_mat,
                osr_skill_names=sk_names,
            )
            osr_7d_auroc = float(meta_7d['osr_calibration']['dev_auroc'])
            if osr_7d_auroc >= osr_4d_auroc - 0.005:
                arrays, meta = arrays_7d, meta_7d
                osr_selected_dim = 7

    np.savez(out_dir / meta['acl_calibration_file'], **arrays)

    manifest['acl_calibration_file'] = meta['acl_calibration_file']
    manifest['conformal'] = meta['conformal']
    manifest['osr_calibration'] = meta['osr_calibration']
    manifest['multiview_calibration'] = meta['multiview_calibration']
    calib['conformal'] = meta['conformal']
    calib['osr_calibration'] = meta['osr_calibration']
    calib['multiview_calibration'] = meta['multiview_calibration']
    manifest['calibration'] = calib
    (out_dir / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')

    tier1_dev_calibration = {
        't1': round(float(cal_t1), 4),
        't2': round(float(cal_t2), 4),
        'alpha': round(float(cal_alpha), 4),
        'ai_bias': ai_bias,
        'ai_dev_mf1_raw': round(float(ai_dev_mf1_raw), 4),
        'ai_dev_mf1_cal': round(float(ai_dev_mf1_cal), 4),
        'ai_dev_hn_fpr': round(float(ai_dev_hn_fpr), 4) if ai_dev_hn_fpr is not None else None,
        'ai_dev_n_hn': ai_dev_n_hn,
        'mgr_bias': mgr_bias,
        'mgr_dev_mf1_raw': round(float(mgr_dev_mf1_raw), 4),
        'mgr_dev_mf1_cal': round(float(mgr_dev_mf1_cal), 4),
        'qf_mismatch_min': qf_mismatch_min,
        'qf_non_jd_min': qf_non_jd_min,
        'hybrid_gate_thr': hybrid_gate_thr,
        'hybrid_dev_f1': round(float(hybrid_dev_f1), 4),
        'sen_has_thr': sen_has_thr,
        'sen_dev_mf1': round(float(sen_dev_mf1), 4),
        'osr_4d_dev_auroc': round(float(osr_4d_auroc), 4),
        'osr_7d_dev_auroc': round(float(osr_7d_auroc), 4) if osr_7d_auroc is not None else None,
        'osr_selected_dim': osr_selected_dim,
        'osr_pmi_n_skills': pmi_n_skills,
    }

    total_mb = round(
        sum(
            (out_dir / fn).stat().st_size
            for fn in (
                'model_manifest.json',
                'xdata_v11_main_int8.onnx',
                'xdata_v11_meta_encoder_int8.onnx',
                'span_heads.npz',
                'tokenizer.json',
                meta['acl_calibration_file'],
            )
        )
        / (1024 * 1024),
        2,
    )
    summary = {
        'bundle_dir': out_dir.name,
        'version': str(version),
        'arch_variant': 'xdata_v11_fast',
        'excluded_non_skills_count': excluded_non_skills_count,
        'positive_skills_pruned_count': positive_skills_pruned_count,
        'n_dev_rows': n_rows,
        'n_dev_in_tax': int(in_mask.sum()),
        'n_dev_oot': int((~in_mask).sum()),
        'dev_l2_acc': round(dev_l2_acc, 4),
        'span_parity_cat_max_abs_diff': round(cat_diff, 7),
        'span_parity_assert_max_abs_diff': round(asrt_diff, 7),
        'total_bundle_mb': total_mb,
        'elapsed_sec': round(time.time() - t0, 2),
        'tier1_dev_calibration': tier1_dev_calibration,
        **meta,
    }
    (out_dir / 'acl_calibration_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Build and calibrate the V11 INT8 ONNX production bundle')
    parser.add_argument('--arm3-dir', type=Path, required=True, help='Dir containing arm3_6l_ffn2048_qat.pt and onnx_bundle/')
    parser.add_argument('--v100-manifest', type=Path, required=True, help='Template model_manifest.json preserving taxonomy/lexicon')
    parser.add_argument('--dev-jsonl', type=Path, required=True, help='Full splits JSONL containing held-out split="dev" rows')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output directory for the assembled V110 bundle')
    parser.add_argument('--version', type=str, default='v110', help='Bundle version label (e.g. v110, v111_p1, v111_p2)')
    parser.add_argument('--excluded-non-skills-json', type=Path, default=None, help='Optional JSON with excluded_non_skills list to merge')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--thr-ascii', type=float, default=0.25)
    parser.add_argument('--thr-cjk', type=float, default=0.50)
    parser.add_argument('--enable-skill-pmi-osr', action='store_true')
    parser.add_argument('--pmi-min-skill-count', type=int, default=15)
    args = parser.parse_args()

    summary = build_v110_prod_bundle(
        arm3_dir=args.arm3_dir,
        v100_manifest=args.v100_manifest,
        dev_jsonl=args.dev_jsonl,
        out_dir=args.out_dir,
        version=args.version,
        excluded_non_skills_json=args.excluded_non_skills_json,
        threads=args.threads,
        batch_size=args.batch_size,
        thr_ascii=args.thr_ascii,
        thr_cjk=args.thr_cjk,
        enable_skill_pmi_osr=args.enable_skill_pmi_osr,
        pmi_min_skill_count=args.pmi_min_skill_count,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
