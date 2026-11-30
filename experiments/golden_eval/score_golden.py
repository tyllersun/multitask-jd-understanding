"""Validate annotations, compute Human IAA, and evaluate ALL XData models on Golden Dataset v1.

Evaluates on the 300 strictly zero-leakage human-annotated unseen-company JDs:
  - Baseline A (Lexicon + Regex Rules for skills)
  - XData V8.1 Per-Tensor INT8 ONNX (legacy export, 115.2 MB)
  - XData V8.1 Per-Channel Mixed INT8 ONNX (outlier-fixed winner, 137.8 MB)
  - XData V8.1 FP32 (uniform & script-aware dual threshold)
  - XData V9 SP-DyChunk FP32 (Dynamic-K<=8, uniform & script-aware dual threshold)

Reports per-stratum Role L1/L2/Macro-F1, OOT AUROC, Strict & Relaxed (IoU>=0.5) Skill F1,
ASCII vs CJK breakdown, 4 Weak-Domain recalls, Ultra-Long (>=1800c) slice, Assertion Acc,
Verbatim Hallucination rate, and Negated-Span Leak count.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

from export_onnx_v7 import _ort_predict_role_v7_logits
from export_onnx_v8 import OnnxBundleEvaluatorV8, _collect_ort_body_cache_v8, _decode_and_audit_v8_bodies
from infer import _trim_raw_span
from model import SKILL_ASSERTIONS, load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from model_v9 import XDataUnifiedModelV9
from raw_chunker import NUM_LATENT_ZONES
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, pack_raw_jobs_batch_v9
from role_calibration import fit_role_temperatures
from train_mac import BACKBONE, eval_oot_rejection, eval_roles_metrics, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v7 import collate_body_v7_batch, predict_role_v7_logits
import train_v8 as _tv8
from train_v8 import (
    LEXICON_V8_PATH,
    ROLES_V8_PATH,
    V3_TAX_CSV_PATH,
    V4_TAX_CSV_PATH,
    prepare_body_v8_items,
    prepare_role_v8_items,
)
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8, SKILL_CAT_V8_TO_IDX

CKPT_DIR = ROOT / 'checkpoints'
BUNDLE_DIR = ROOT / 'onnx_bundle_v8'
WEAK_CATS = ('finance_legal', 'healthcare_clinical', 'construction_mep', 'business')


def _is_ascii(s: str) -> bool:
    return all(ord(ch) < 128 for ch in s)


def _char_iou(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b))
    ca, cb = Counter(a), Counter(b)
    return sum((ca & cb).values()) / max(1, sum((ca | cb).values()))


def compute_role_iaa(csv_a: Path, csv_b: Path) -> dict:
    def _load(p: Path) -> dict[str, dict]:
        out = {}
        with p.open('r', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                gid = row['golden_id'].strip()
                role = (row.get('l2_role_id_gold') or '').strip()
                fam = (row.get('l1_family_gold') or '').strip()
                is_oot = (row.get('is_oot_gold') or '').strip().upper() in ('YES', 'TRUE', '1', 'OOT')
                if role or is_oot:
                    out[gid] = {'l2': 'unknown' if is_oot else role, 'l1': 'unknown' if is_oot else fam, 'is_oot': is_oot}
        return out

    a, b = _load(csv_a), _load(csv_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        return {'error': 'No overlapping annotated golden_ids found'}
    y_l2_a = [a[g]['l2'] for g in shared]
    y_l2_b = [b[g]['l2'] for g in shared]
    y_l1_a = [a[g]['l1'] for g in shared]
    y_l1_b = [b[g]['l1'] for g in shared]
    y_oot_a = [int(a[g]['is_oot']) for g in shared]
    y_oot_b = [int(b[g]['is_oot']) for g in shared]
    disagreements = [{'golden_id': g, 'annotator_a': a[g], 'annotator_b': b[g]} for g in shared if a[g]['l2'] != b[g]['l2']]
    return {
        'shared_n': len(shared),
        'l2_exact_agreement': round(float(np.mean([x == y for x, y in zip(y_l2_a, y_l2_b)])), 4),
        'l2_cohens_kappa': round(float(cohen_kappa_score(y_l2_a, y_l2_b)), 4),
        'l1_cohens_kappa': round(float(cohen_kappa_score(y_l1_a, y_l1_b)), 4),
        'oot_cohens_kappa': round(float(cohen_kappa_score(y_oot_a, y_oot_b)), 4),
        'disagreement_count': len(disagreements),
        'disagreements': disagreements,
    }


def validate_annotations(roles_csv: Path | None, skills_csv: Path | None) -> dict:
    vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    valid_l2 = set(vocab['l2_labels']) | {'unknown'}
    valid_l1 = set(vocab['l1_labels']) | {'unknown'}
    valid_cats = set(SKILL_CATEGORIES_V8)
    valid_asrt = set(SKILL_ASSERTIONS) | {'negated'}
    errors = []

    if roles_csv and roles_csv.exists():
        with roles_csv.open('r', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                gid = row['golden_id']
                l2 = (row.get('l2_role_id_gold') or '').strip()
                l1 = (row.get('l1_family_gold') or '').strip()
                if l2 and l2 not in valid_l2:
                    errors.append(f'{gid}: invalid l2_role_id_gold={l2!r}')
                if l1 and l1 not in valid_l1:
                    errors.append(f'{gid}: invalid l1_family_gold={l1!r}')

    if skills_csv and skills_csv.exists():
        with skills_csv.open('r', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                gid = row['golden_id']
                body = row.get('body') or ''
                raw = (row.get('gold_skills_json') or '[]').strip()
                try:
                    items = json.loads(raw)
                except json.JSONDecodeError as exc:
                    errors.append(f'{gid}: invalid JSON ({exc})')
                    continue
                if not isinstance(items, list):
                    errors.append(f'{gid}: gold_skills_json must be a JSON list')
                    continue
                for sp in items:
                    term = (sp.get('term') or '').strip()
                    cat = (sp.get('skill_category') or '').strip()
                    asrt = (sp.get('assertion') or '').strip()
                    if not term:
                        errors.append(f'{gid}: empty term')
                    elif term.lower() not in body.lower():
                        errors.append(f'{gid}: non-verbatim term {term!r} not found in body')
                    if cat not in valid_cats:
                        errors.append(f'{gid}: invalid skill_category={cat!r}')
                    if asrt not in valid_asrt:
                        errors.append(f'{gid}: invalid assertion={asrt!r}')

    return {'valid': len(errors) == 0, 'error_count': len(errors), 'errors': errors[:50]}


def _load_golden_records(roles_csv: Path, skills_csv: Path, locked_meta: Path | None) -> tuple[list[dict], list[dict]]:
    meta_map = {}
    if locked_meta and locked_meta.exists():
        for m in json.loads(locked_meta.read_text(encoding='utf-8')):
            meta_map[m['golden_id']] = m

    role_records = []
    with roles_csv.open('r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            gid = row['golden_id'].strip()
            is_oot = (row.get('is_oot_gold') or '').strip().upper() in ('YES', 'TRUE', '1') or (row.get('l2_role_id_gold') or '').strip() == 'unknown'
            l2 = 'unknown' if is_oot else (row.get('l2_role_id_gold') or '').strip()
            l1 = 'unknown' if is_oot else (row.get('l1_family_gold') or '').strip()
            m = meta_map.get(gid, {})
            role_records.append({
                'job_id': gid,
                'golden_id': gid,
                'split': 'test',
                'source': row.get('source', ''),
                'company_name': row.get('company_name', ''),
                'title': row.get('title', ''),
                'body': row.get('body', ''),
                'role_id': l2,
                'role_family': l1,
                'stratum': m.get('stratum', 'unknown'),
                'ambiguity_flag': (row.get('ambiguity_flag') or '').strip(),
            })

    skill_records = []
    with skills_csv.open('r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            gid = row['golden_id'].strip()
            m = meta_map.get(gid, {})
            skills = json.loads((row.get('gold_skills_json') or '[]').strip() or '[]')
            skill_records.append({
                'job_id': gid,
                'golden_id': gid,
                'split': 'test',
                'source': row.get('source', ''),
                'title': row.get('title', ''),
                'body': row.get('body', ''),
                'skills': skills,
                'stratum': m.get('stratum', 'unknown'),
            })
    return role_records, skill_records


def _score_role_logits(
    l2_logits: np.ndarray,
    l1_logits: np.ndarray,
    y2: np.ndarray,
    y1: np.ndarray,
    role_records: list[dict],
    v8_vocab: dict,
    new_v4_roles: set[str],
    t2: float,
    t1: float,
    alpha: float,
) -> dict:
    num_l2 = len(v8_vocab['l2_labels'])
    num_l1 = len(v8_vocab['l1_labels'])
    parents = np.append(np.asarray(v8_vocab['parent_l1_idx'], dtype=np.int64), num_l1)

    def _lsm(x):
        m = x.max(axis=1, keepdims=True)
        return (x - m) - np.log(np.exp(x - m).sum(axis=1, keepdims=True))

    joint = _lsm(l2_logits.astype(np.float64) / t2) + alpha * _lsm(l1_logits.astype(np.float64) / t1)[:, parents]
    p = np.exp(_lsm(joint))
    p_in = p[:, :num_l2]
    pred_l2 = p_in.argmax(axis=1)
    y_oot = (y2 == num_l2).astype(np.int32)
    oot_auroc_p = float(roc_auc_score(y_oot, p[:, num_l2])) if y_oot.any() else 0.0
    # Energy OSR score on in-taxonomy logits
    l2_in = l2_logits[:, :num_l2].astype(np.float64)
    m_in = (l2_in / t2).max(axis=1, keepdims=True)
    energy = -t2 * (m_in.squeeze(1) + np.log(np.exp(l2_in / t2 - m_in).sum(axis=1)))
    oot_auroc_energy = float(roc_auc_score(y_oot, energy)) if y_oot.any() else 0.0

    overall = eval_roles_metrics(l2_logits, l1_logits, y2, y1, v8_vocab, t2=t2, t1=t1, alpha=alpha)
    oot_m = eval_oot_rejection(l2_logits, l1_logits, y2, v8_vocab, t2=t2, t1=t1, alpha=alpha)

    # Per-stratum & special slices
    strata = sorted({r['stratum'] for r in role_records})
    by_stratum = {}
    for st in strata:
        idxs = [i for i, r in enumerate(role_records) if r['stratum'] == st and y2[i] < num_l2]
        if idxs:
            arr = np.asarray(idxs, dtype=np.int64)
            m_s = eval_roles_metrics(l2_logits[arr], l1_logits[arr], y2[arr], y1[arr], v8_vocab, t2=t2, t1=t1, alpha=alpha)
            by_stratum[st] = {'n_in_tax': len(idxs), 'l1_acc': m_s['l1_acc'], 'l2_acc': m_s['l2_acc']}

    ultra_idx = [i for i, r in enumerate(role_records) if len(r['body']) >= 1800 and y2[i] < num_l2]
    new18_idx = [i for i, r in enumerate(role_records) if r['role_id'] in new_v4_roles and y2[i] < num_l2]
    clear_idx = [i for i, r in enumerate(role_records) if r.get('ambiguity_flag') == 'CLEAR' and y2[i] < num_l2]
    hybrid_idx = [i for i, r in enumerate(role_records) if r.get('ambiguity_flag') == 'HYBRID' and y2[i] < num_l2]

    def _sub(idxs):
        if not idxs:
            return {'n': 0, 'l1_acc': 0.0, 'l2_acc': 0.0}
        arr = np.asarray(idxs, dtype=np.int64)
        ms = eval_roles_metrics(l2_logits[arr], l1_logits[arr], y2[arr], y1[arr], v8_vocab, t2=t2, t1=t1, alpha=alpha)
        return {'n': len(idxs), 'l1_acc': ms['l1_acc'], 'l2_acc': ms['l2_acc']}

    # Collect sample errors for qualitative inspection
    errors = []
    for i, r in enumerate(role_records):
        if y2[i] < num_l2 and int(pred_l2[i]) != int(y2[i]):
            errors.append({
                'golden_id': r['golden_id'],
                'stratum': r['stratum'],
                'ambiguity': r.get('ambiguity_flag', ''),
                'title': r['title'],
                'gold_l2': r['role_id'],
                'pred_l2': v8_vocab['l2_labels'][int(pred_l2[i])],
                'conf': round(float(p_in[i, pred_l2[i]]), 3),
            })

    return {
        'overall': overall,
        'oot': {
            **oot_m,
            'oot_auroc_p_oot': round(oot_auroc_p, 4),
            'oot_auroc_energy': round(oot_auroc_energy, 4),
        },
        'slices': {
            'new18_v4': _sub(new18_idx),
            'ultra_long_ge1800c': _sub(ultra_idx),
            'clear_only': _sub(clear_idx),
            'hybrid_only': _sub(hybrid_idx),
        },
        'by_stratum': by_stratum,
        'error_count': len(errors),
        'sample_errors': errors[:15],
    }


def _score_skill_predictions(skill_records: list[dict], pred_maps: list[dict[str, tuple[str, str]]]) -> dict:
    """Evaluate predicted {norm_term: (cat, asrt)} per doc against human golden annotations."""
    tp = fp = fn = tp_cat = 0
    s_tp = Counter(); s_fp = Counter(); s_fn = Counter()
    r_tp = Counter(); r_fp = Counter(); r_fn = Counter()
    c_tp = Counter(); c_fp = Counter(); c_fn = Counter()
    asrt_hit = asrt_tot = 0
    neg_total = neg_leaked = 0
    halluc = total_preds = 0
    ul_tp = ul_fp = ul_fn = 0

    for rec, pmap in zip(skill_records, pred_maps):
        body_low = (rec['body'] or '').lower()
        is_ul = len(rec['body'] or '') >= 1800
        gold_pos = {}
        gold_neg = set()
        for sp in rec['skills']:
            nt = normalize(sp.get('term') or '')
            if not nt:
                continue
            if sp.get('assertion') == 'negated':
                gold_neg.add(nt)
            else:
                gold_pos[nt] = (sp.get('skill_category', 'other'), sp.get('assertion', 'mentioned'))

        neg_total += len(gold_neg)
        for nk in gold_neg:
            if nk in pmap:
                neg_leaked += 1

        for pk in pmap:
            total_preds += 1
            if pk not in normalize(body_low) and pk not in body_low:
                halluc += 1

        g_set, p_set = set(gold_pos.keys()), set(pmap.keys())
        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
        if is_ul:
            ul_tp += len(g_set & p_set)
            ul_fp += len(p_set - g_set)
            ul_fn += len(g_set - p_set)

        for k in g_set:
            gc_, ga_ = gold_pos[k]
            sc = 'ascii' if _is_ascii(k) else 'cjk'
            if k in p_set:
                pc_, pa_ = pmap[k]
                s_tp[sc] += 1; r_tp[sc] += 1
                if pc_ == gc_:
                    tp_cat += 1; c_tp[gc_] += 1
                else:
                    c_fn[gc_] += 1
                asrt_tot += 1
                if pa_ == ga_:
                    asrt_hit += 1
            else:
                s_fn[sc] += 1; c_fn[gc_] += 1
                if any(_char_iou(k, pk) >= 0.5 for pk in p_set):
                    r_tp[sc] += 1
                else:
                    r_fn[sc] += 1

        for pk in (p_set - g_set):
            sc = 'ascii' if _is_ascii(pk) else 'cjk'
            s_fp[sc] += 1
            c_fp[pmap[pk][0]] += 1
            if not any(_char_iou(pk, gk) >= 0.5 for gk in g_set):
                r_fp[sc] += 1

    def _prf(a, b, c):
        p = a / max(1, a + b); r = a / max(1, a + c)
        return {'p': round(p, 4), 'r': round(r, 4), 'f1': round(2 * p * r / max(1e-9, p + r), 4)}

    ov = _prf(tp, fp, fn)
    cat_f1 = round(2 * tp_cat / max(1, 2 * tp_cat + (tp - tp_cat) + fp + fn), 4)
    rel_all = _prf(r_tp['ascii'] + r_tp['cjk'], r_fp['ascii'] + r_fp['cjk'], r_fn['ascii'] + r_fn['cjk'])
    return {
        'overall_strict': {**ov, 'exact_term_cat_f1': cat_f1},
        'overall_relaxed_iou50': rel_all,
        'ascii_strict': _prf(s_tp['ascii'], s_fp['ascii'], s_fn['ascii']),
        'cjk_strict': _prf(s_tp['cjk'], s_fp['cjk'], s_fn['cjk']),
        'ascii_relaxed_iou50': _prf(r_tp['ascii'], r_fp['ascii'], r_fn['ascii']),
        'cjk_relaxed_iou50': _prf(r_tp['cjk'], r_fp['cjk'], r_fn['cjk']),
        'ultra_long_strict': _prf(ul_tp, ul_fp, ul_fn),
        'matched_assert_acc': round(asrt_hit / max(1, asrt_tot), 4),
        'weak_domains': {c: _prf(c_tp[c], c_fp[c], c_fn[c]) for c in WEAK_CATS},
        'audit': {
            'total_extracted': total_preds,
            'verbatim_hallucinations': halluc,
            'negated_gold_total': neg_total,
            'negated_leaked': neg_leaked,
            'negated_leak_rate': round(neg_leaked / max(1, neg_total), 4),
        },
    }


@torch.no_grad()
def _predict_pytorch_skills(
    model,
    body_items: list[dict],
    pad_id: int,
    device: torch.device,
    lexicon: dict,
    *,
    thr_ascii: float,
    thr_cjk: float,
    max_inv: float = 0.45,
) -> list[dict[str, tuple[str, str]]]:
    model.eval()
    excluded = set(lexicon.get('excluded_non_skills') or ())
    pos_lex = lexicon.get('positive_skills') or {}
    out_maps: list[dict[str, tuple[str, str]]] = []

    for off in range(0, len(body_items), 8):
        batch = body_items[off: off + 8]
        ids, attn, is_t, is_b, cm, ht, _, _, _, _, _, _ = collate_body_v7_batch(batch, pad_id=pad_id, is_xla=False, is_mps=False)
        h, z_l, band_sc, _, _, _, _, _, _ = model.forward_all(
            ids.to(device), attn.to(device), is_t.to(device), is_b.to(device), cm.to(device), ht.to(device),
        )
        B, K, L, W = band_sc.shape
        h_flat = h.float().reshape(B * K, L, -1)
        z_flat = z_l.float().reshape(B * K, L, NUM_LATENT_ZONES)
        zp_np = torch.softmax(z_l.float(), dim=-1).cpu().numpy()
        band_np = band_sc.float().cpu().numpy()

        c_b, c_s, c_e = [], [], []
        doc_cands = [[] for _ in range(len(batch))]
        for bi, ex in enumerate(batch):
            raw_body = ex['raw_body']
            for ki, win in enumerate(ex['windows']):
                wl = win['length']; offs = win['raw_offsets']; ib = win['is_body']; zp_row = zp_np[bi, ki, :wl]
                flat_n = bi * K + ki
                cand = []
                for ts in range(wl):
                    if not ib[ts]:
                        continue
                    rs_ts, _ = offs[ts]
                    if rs_ts < 0:
                        continue
                    for wd in range(W):
                        te = ts + wd
                        if te >= wl or not ib[te]:
                            break
                        sc = float(band_np[bi, ki, ts, wd])
                        if sc < min(thr_ascii, thr_cjk):
                            continue
                        _, re_te = offs[te]
                        if re_te <= rs_ts:
                            continue
                        rs_t, re_t = _trim_raw_span(raw_body, rs_ts, re_te)
                        if re_t <= rs_t or not (2 <= re_t - rs_t <= 80):
                            continue
                        term = raw_body[rs_t:re_t]
                        nt = normalize(term)
                        if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                            continue
                        thr = thr_ascii if _is_ascii(nt) else thr_cjk
                        if sc < thr:
                            continue
                        p_inv = float(zp_row[ts: te + 1, :2].sum(axis=-1).max())
                        if p_inv >= max_inv:
                            continue
                        cand.append((sc, ts, te, rs_t, re_t, nt))
                cand.sort(key=lambda x: -x[0])
                chosen = []
                for item_c in cand[:80]:
                    _, _, _, rs_t, re_t, _ = item_c
                    if any(not (re_t <= cs or rs_t >= ce) for _, _, _, cs, ce, _ in chosen):
                        continue
                    chosen.append(item_c)
                    if len(chosen) >= 20:
                        break
                for sc, ts, te, rs_t, re_t, nt in chosen:
                    doc_cands[bi].append((len(c_b), nt))
                    c_b.append(flat_n); c_s.append(ts); c_e.append(te)

        if c_b:
            cat_l, asrt_l = model.span_head.forward_span_details(
                h_flat, z_flat,
                torch.tensor(c_b, dtype=torch.long, device=device),
                torch.tensor(c_s, dtype=torch.long, device=device),
                torch.tensor(c_e, dtype=torch.long, device=device),
            )
            cat_idx = cat_l.argmax(dim=-1).cpu().numpy()
            asrt_idx = asrt_l.argmax(dim=-1).cpu().numpy()
        else:
            cat_idx = np.zeros((0,), dtype=np.int64)
            asrt_idx = np.zeros((0,), dtype=np.int64)

        for bi in range(len(batch)):
            pmap = {}
            for g_pos, nt in doc_cands[bi]:
                if nt not in pmap:
                    cat = SKILL_CATEGORIES_V8[int(cat_idx[g_pos])]
                    if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CAT_V8_TO_IDX:
                        cat = pos_lex[nt]['skill_category']
                    asrt = SKILL_ASSERTIONS[int(asrt_idx[g_pos])]
                    pmap[nt] = (cat, asrt)
            out_maps.append(pmap)
    return out_maps


def _predict_baseline_a_rules_skills(skill_records: list[dict], lexicon: dict) -> list[dict[str, tuple[str, str]]]:
    pos_lex = lexicon.get('positive_skills') or {}
    excluded = set(lexicon.get('excluded_non_skills') or ())
    # Build fast trie-like exact match via body_rules + lexicon
    out = []
    for rec in skill_records:
        body = rec['body'] or ''
        body_low = body.lower()
        pmap = {}
        for term_k, meta in pos_lex.items():
            if len(term_k) < 2 or term_k in excluded:
                continue
            if _is_ascii(term_k):
                import re
                if re.search(rf'(?<![a-z0-9]){re.escape(term_k)}(?![a-z0-9])', body_low):
                    cat = meta.get('skill_category', 'other')
                    pmap[term_k] = (cat if cat in SKILL_CAT_V8_TO_IDX else 'other', 'mentioned')
            else:
                if term_k in body_low:
                    cat = meta.get('skill_category', 'other')
                    pmap[term_k] = (cat if cat in SKILL_CAT_V8_TO_IDX else 'other', 'mentioned')
        out.append(pmap)
    return out


def run_full_golden_eval(roles_csv: Path, skills_csv: Path, locked_meta: Path | None, out_json: Path):
    t0 = time.time()
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    v3_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4 = set(v8_vocab['l2_labels']) - set(v3_vocab['l2_labels'])
    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))
    calib = json.loads((CKPT_DIR / 'calibration_v8.json').read_text(encoding='utf-8'))
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tok.pad_token_id or 1)

    role_records, skill_records = _load_golden_records(roles_csv, skills_csv, locked_meta)
    report = {
        'golden_stats': {
            'total_jds': len(role_records),
            'in_taxonomy_jds': sum(1 for r in role_records if r['role_id'] != 'unknown'),
            'oot_jds': sum(1 for r in role_records if r['role_id'] == 'unknown'),
            'total_skill_spans': sum(len(r['skills']) for r in skill_records),
            'non_negated_skill_spans': sum(1 for r in skill_records for s in r['skills'] if s.get('assertion') != 'negated'),
            'negated_skill_spans': sum(1 for r in skill_records for s in r['skills'] if s.get('assertion') == 'negated'),
        },
        'models': {},
    }

    # 0. Baseline A Rules Skills
    print('[GoldenEval] Scoring Baseline A (Lexicon + Rules Skills)...', flush=True)
    ba_preds = _predict_baseline_a_rules_skills(skill_records, lexicon)
    report['models']['baseline_a_rules'] = {'skills': _score_skill_predictions(skill_records, ba_preds)}

    # 1. XData V8.1 ONNX Variants (Per-Tensor Legacy INT8 vs Per-Channel Mixed INT8 Winner)
    role_items_v8 = prepare_role_v8_items(role_records, tok, v8_vocab, new_v4, splits_keep=('test',))['test']
    t2_v8, t1_v8, a_v8 = float(calib['t2']), float(calib['t1']), float(calib['alpha'])
    for onnx_key, onnx_file in (
        ('xdata_v81_int8_legacy_pertensor', BUNDLE_DIR / 'xdata_unified_v8_int8.onnx'),
        ('xdata_v81_int8_perchannel_mixed', BUNDLE_DIR / 'xdata_unified_v8_best_mixed_int8.onnx'),
    ):
        if not onnx_file.exists():
            continue
        print(f'[GoldenEval] Scoring {onnx_key} ({onnx_file.name})...', flush=True)
        ev = OnnxBundleEvaluatorV8(BUNDLE_DIR, model_path=onnx_file, num_threads=4)
        l2, l1, y2, y1 = _ort_predict_role_v7_logits(ev, role_items_v8, pad_id=pad_id)
        r_res = _score_role_logits(l2, l1, y2, y1, role_records, v8_vocab, new_v4, t2_v8, t1_v8, a_v8)
        cache = _collect_ort_body_cache_v8(ev, skill_records, tok, pad_id=pad_id, lexicon=lexicon, min_score_cache=-0.45)
        sp_m, sp_aud, sp_bias = _decode_and_audit_v8_bodies(cache, lexicon, span_threshold=-0.45, max_invalid_zone_prob=0.45, use_lexicon_hybrid=False)
        del ev, cache
        report['models'][onnx_key] = {
            'onnx_mb': round(onnx_file.stat().st_size / (1024 * 1024), 2),
            'roles': r_res,
            'skills_ort_strict': {
                **sp_m,
                'ascii_f1': sp_bias['by_script']['ascii']['f1'],
                'ascii_r': sp_bias['by_script']['ascii']['r'],
                'cjk_f1': sp_bias['by_script']['cjk_mixed']['f1'],
                'cjk_r': sp_bias['by_script']['cjk_mixed']['r'],
                'weak_domains': {c: sp_bias['by_category'][c] for c in WEAK_CATS},
                'audit': sp_aud,
            },
        }

    # 2. XData V8.1 FP32 & XData V9 SP-DyChunk FP32 (with Uniform AND Script-Aware Dual Thresholding!)
    # Calibrate V9 temperature strictly on roles_v8 val split (never touch golden!)
    val_rows_v8 = [r for r in load_jsonl(ROLES_V8_PATH) if r.get('split') == 'val']
    for tag, ckpt_name, is_v9 in (
        ('xdata_v81_fp32', 'xdata_unified_fp32_v8.pt', False),
        ('xdata_v9_sp_dychunk_fp32', 'xdata_unified_fp32_v9.pt', True),
    ):
        ckpt_p = CKPT_DIR / ckpt_name
        if not ckpt_p.exists():
            continue
        print(f'[GoldenEval] Scoring {tag}...', flush=True)
        orig_pack = _tv8.pack_raw_jobs_batch
        try:
            if is_v9:
                _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: pack_raw_jobs_batch_v9(rows, tokenizer, max_windows=MAX_WINDOWS_V9_INFER)
            r_it = prepare_role_v8_items(role_records, tok, v8_vocab, new_v4, splits_keep=('test',))['test']
            b_it = prepare_body_v8_items(skill_records, tok, splits_keep=('test',), lexicon=lexicon)['test']
            va_it = prepare_role_v8_items(val_rows_v8, tok, v8_vocab, new_v4, splits_keep=('val',))['val'] if is_v9 else None
        finally:
            _tv8.pack_raw_jobs_batch = orig_pack

        cls = XDataUnifiedModelV9 if is_v9 else XDataUnifiedModelV8
        model = cls(
            BACKBONE, num_l2=len(v8_vocab['l2_labels']), num_l1=len(v8_vocab['l1_labels']),
            num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
        )
        model.load_state_dict(torch.load(ckpt_p, map_location='cpu'), strict=True)
        model.to(dev).eval()

        if is_v9:
            va_l2, va_l1, va_y2, _ = predict_role_v7_logits(model, va_it, pad_id, dev, batch_size=8, is_xla=False)
            t2, t1, alpha = fit_role_temperatures(va_l2, va_l1, va_y2, v8_vocab, bounds=[(0.35, 3.0), (0.35, 3.0), (0.0, 1.5)])
        else:
            t2, t1, alpha = t2_v8, t1_v8, a_v8

        l2, l1, y2, y1 = predict_role_v7_logits(model, r_it, pad_id, dev, batch_size=8, is_xla=False)
        r_res = _score_role_logits(l2, l1, y2, y1, role_records, v8_vocab, new_v4, t2, t1, alpha)

        pm_uni = _predict_pytorch_skills(model, b_it, pad_id, dev, lexicon, thr_ascii=-0.45, thr_cjk=-0.45)
        pm_dual = _predict_pytorch_skills(model, b_it, pad_id, dev, lexicon, thr_ascii=-0.25, thr_cjk=-0.70)
        del model
        if dev.type == 'mps':
            torch.mps.empty_cache()

        report['models'][tag] = {
            'roles': r_res,
            'skills_uniform_m045': _score_skill_predictions(skill_records, pm_uni),
            'skills_script_aware_dual': _score_skill_predictions(skill_records, pm_dual),
        }

    report['elapsed_sec'] = round(time.time() - t0, 1)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n[GoldenEval] COMPLETE! Saved {out_json}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Validate, compute IAA, and score all models on Golden Dataset v1')
    parser.add_argument('--iaa-a', type=Path)
    parser.add_argument('--iaa-b', type=Path)
    _here = Path(__file__).resolve().parent
    parser.add_argument('--roles-csv', type=Path, default=_here / 'data' / 'golden_v1_roles_annotated.csv')
    parser.add_argument('--skills-csv', type=Path, default=_here / 'data' / 'golden_v1_skills_annotated.csv')
    parser.add_argument('--locked-meta', type=Path, default=_here / 'data' / 'golden_v1_sampling_meta_LOCKED.json')
    parser.add_argument('--out-json', type=Path, default=_here.parent / 'benchmark_study' / 'results' / 'golden_v1_human_eval.json')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()

    if args.iaa_a and args.iaa_b:
        print(json.dumps(compute_role_iaa(args.iaa_a, args.iaa_b), ensure_ascii=False, indent=2))
        return

    val_res = validate_annotations(args.roles_csv, args.skills_csv)
    print('VALIDATION:', json.dumps(val_res, ensure_ascii=False, indent=2))
    if not val_res['valid'] or args.validate_only:
        sys.exit(0 if val_res['valid'] else 1)

    run_full_golden_eval(args.roles_csv, args.skills_csv, args.locked_meta, args.out_json)


if __name__ == '__main__':
    main()
