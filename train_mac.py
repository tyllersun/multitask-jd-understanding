"""Mac M2 Pro MPS v2 training: Multi-chunk spans, lexicon anchor, sibling margin, QAT + qnnpack INT8."""
from __future__ import annotations

from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from condenser import (
    ZONE_DUTIES,
    ZONE_PREFIX,
    ZONE_REQ,
    ZONE_TITLE,
    align_body_skills_to_condensed,
    build_condensed_chunks,
    char_zones_for_tokens,
    condense_job,
    extract_all_valid_body_segments,
)
from infer import DEFAULT_LEXICON_JSON, DEFAULT_TAXONOMY_CSV, XDataLocalPredictor, decode_hierarchical_role, decode_spans_from_outputs
from model import (
    MAX_SPAN_WIDTH,
    SKILL_ASSERTIONS,
    SKILL_ASSERT_TO_IDX,
    SKILL_CAT_TO_IDX,
    SKILL_CATEGORIES,
    XDataMacUnifiedModel,
    build_oot_prototype_texts,
    build_role_prototype_texts,
    build_sibling_mask,
    global_pointer_binary_loss,
    load_taxonomy_vocab,
    oot_orthogonality_loss,
    sibling_margin_loss,
)
from qat_quantize import (
    attach_mps_qat,
    convert_qat_to_qnnpack_int8,
    extract_qnnpack_metadata,
    set_qat_mode,
)
from xdata_pipeline.cleaning import role_classification

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
CKPT_DIR = ROOT / 'checkpoints'
BACKBONE = 'intfloat/multilingual-e5-small'
MAX_LEN = 256


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare_role_features(rows: list[dict], tokenizer, vocab: dict, max_len: int = MAX_LEN) -> dict[str, list[dict]]:
    by_split: dict[str, list[dict]] = {'train': [], 'val': [], 'test': []}
    l2_map, l1_map = vocab['l2_to_idx'], vocab['l1_to_idx']
    num_l2, num_l1 = len(vocab['l2_labels']), len(vocab['l1_labels'])

    texts, meta = [], []
    for r in rows:
        is_oot = (r['role_id'] == 'unknown' and r['role_family'] == 'unknown')
        if not is_oot and (r['role_id'] not in l2_map or r['role_family'] not in l1_map):
            continue
        cond = condense_job(r.get('title'), r.get('body'), max_body_chars=2400)
        texts.append(cond['condensed_text'])
        meta.append((r, cond, is_oot))

    for off in range(0, len(texts), 512):
        enc = tokenizer(texts[off:off + 512], truncation=True, max_length=max_len, return_offsets_mapping=True)
        for i, (r, cond, is_oot) in enumerate(meta[off:off + 512]):
            ids = enc['input_ids'][i]
            offsets = enc['offset_mapping'][i]
            zones = char_zones_for_tokens(offsets, cond['segments'], has_title=cond['has_title'])
            body_toks = sum(1 for z in zones if z in (ZONE_DUTIES, ZONE_REQ))
            by_split[r['split']].append({
                'ids': ids,
                'zones': zones,
                'has_title': cond['has_title'],
                'body_toks': body_toks,
                'y_l2': num_l2 if is_oot else l2_map[r['role_id']],
                'y_l1': num_l1 if is_oot else l1_map[r['role_family']],
                'role_id': r['role_id'],
                'is_synthetic': bool(r.get('is_synthetic', False)),
                'length': len(ids),
            })
    return by_split


def prepare_body_chunks(rows: list[dict], tokenizer, max_len: int = MAX_LEN) -> dict[str, list[dict]]:
    by_split: dict[str, list[dict]] = {'train': [], 'val': [], 'test': []}
    chunk_meta = []
    texts = []

    for r in rows:
        chunks = build_condensed_chunks(
            r.get('title'), r['body'], r.get('company_name'),
            max_body_chars=7200, chunk_char_limit=520, max_chunks=9,
        )
        for c in chunks:
            texts.append(c['condensed_text'])
            chunk_meta.append((r, c))

    for off in range(0, len(texts), 512):
        enc = tokenizer(texts[off:off + 512], truncation=True, max_length=max_len, return_offsets_mapping=True)
        for i, (r, cond) in enumerate(chunk_meta[off:off + 512]):
            ids = enc['input_ids'][i]
            offsets = enc['offset_mapping'][i]
            zones = char_zones_for_tokens(offsets, cond['segments'], has_title=cond['has_title'])
            aligned = align_body_skills_to_condensed(r['body'], r['skills'], cond['segments'])

            spans = []  # (tok_s, tok_e, cat_idx, assert_idx, zone_s, clause_assert_idx, raw_s, raw_e)
            for sp in aligned:
                cs, ce = sp['cond_start'], sp['cond_end']
                toks = [
                    ti for ti, ((ts, te), z) in enumerate(zip(offsets, zones))
                    if te > ts and z in (ZONE_DUTIES, ZONE_REQ) and ts < ce and te > cs
                ]
                if not toks or (toks[-1] - toks[0]) >= MAX_SPAN_WIDTH:
                    continue
                cat_idx = SKILL_CAT_TO_IDX.get(sp['skill_category'], SKILL_CAT_TO_IDX['other'])
                assert_idx = SKILL_ASSERT_TO_IDX.get(sp['assertion'], 2)
                ca_idx = SKILL_ASSERT_TO_IDX.get(sp.get('clause_assertion', 'mentioned'), 2)
                mapped = None
                for seg in cond['segments']:
                    if seg.raw_start >= 0 and cs >= seg.cond_start and ce <= seg.cond_end:
                        mapped = (seg.raw_start + (cs - seg.cond_start), seg.raw_start + (ce - seg.cond_start))
                        break
                if mapped is None:
                    continue
                spans.append((toks[0], toks[-1], cat_idx, assert_idx, zones[toks[0]], ca_idx, mapped[0], mapped[1]))

            by_split[r['split']].append({
                'ids': ids,
                'offsets': offsets,
                'zones': zones,
                'segments': cond['segments'],
                'has_title': cond['has_title'],
                'raw_body': r['body'],
                'spans': spans,
                'gold_eval': [(s[6], s[7], SKILL_CATEGORIES[s[2]], s[3]) for s in spans],
                'length': len(ids),
            })
    return by_split


def prepare_lexicon_items(lexicon: dict, tokenizer) -> list[dict]:
    pos = lexicon.get('positive_skills') or {}
    terms = sorted(pos.keys())
    items = []
    texts = [f'query: {t}' for t in terms]
    for off in range(0, len(texts), 512):
        enc = tokenizer(texts[off:off + 512], truncation=True, max_length=24)
        for i, t in enumerate(terms[off:off + 512]):
            ids = enc['input_ids'][i]
            if len(ids) < 3:
                continue
            # Tokens inside the term span [2 .. len-2] when prefix 'query:' takes tokens 1..2; keep safe bounds
            s_tok = min(2, len(ids) - 2)
            e_tok = len(ids) - 2
            if e_tok < s_tok or (e_tok - s_tok) >= MAX_SPAN_WIDTH:
                continue
            cat = pos[t].get('skill_category', 'other')
            if cat not in SKILL_CAT_TO_IDX:
                continue
            items.append({
                'ids': ids,
                's_tok': s_tok,
                'e_tok': e_tok,
                'cat_idx': SKILL_CAT_TO_IDX[cat],
                'length': len(ids),
            })
    return items


def collate_lexicon_batch(items: list[dict], *, pad_id: int = 1):
    max_l = max(x['length'] for x in items)
    B = len(items)
    ids = torch.full((B, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_l), dtype=torch.long)
    b_idx = torch.arange(B, dtype=torch.long)
    s_idx = torch.tensor([x['s_tok'] for x in items], dtype=torch.long)
    e_idx = torch.tensor([x['e_tok'] for x in items], dtype=torch.long)
    zones = torch.full((B,), ZONE_REQ, dtype=torch.long)
    y_cat = torch.tensor([x['cat_idx'] for x in items], dtype=torch.long)
    for b, x in enumerate(items):
        L = x['length']
        ids[b, :L] = torch.tensor(x['ids'], dtype=torch.long)
        mask[b, :L] = 1
    return ids, mask, b_idx, s_idx, e_idx, zones, y_cat


def make_bucketed_batches(indices: list[int], lengths: list[int], batch_size: int, rng: random.Random, *, shuffle_order: bool = True) -> list[list[int]]:
    noisy = sorted(indices, key=lambda idx: lengths[idx] + rng.randint(-12, 12))
    batches = [noisy[i:i + batch_size] for i in range(0, len(noisy), batch_size)]
    if shuffle_order:
        rng.shuffle(batches)
    return batches


def collate_role_batch(items: list[dict], *, pad_id: int = 1, title_dropout_p: float = 0.0, force_blind_title: bool = False, rng: random.Random | None = None):
    max_l = max(x['length'] for x in items)
    B = len(items)
    ids = torch.full((B, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_l), dtype=torch.long)
    zones = torch.zeros((B, max_l), dtype=torch.long)
    has_title = torch.zeros(B, dtype=torch.float32)
    y_l2 = torch.tensor([x['y_l2'] for x in items], dtype=torch.long)
    y_l1 = torch.tensor([x['y_l1'] for x in items], dtype=torch.long)

    for b, x in enumerate(items):
        L = x['length']
        id_row = x['ids']
        z_row = list(x['zones'])
        ht = x['has_title']
        mask_row = [1] * L
        should_drop = (force_blind_title and x['body_toks'] >= 8) or (
            title_dropout_p > 0 and x['body_toks'] >= 8 and ht == 1 and rng is not None and rng.random() < title_dropout_p
        )
        if should_drop:
            for ti, z in enumerate(z_row):
                if z == ZONE_TITLE:
                    mask_row[ti] = 0
                    z_row[ti] = ZONE_PREFIX
            ht = 0
        ids[b, :L] = torch.tensor(id_row, dtype=torch.long)
        mask[b, :L] = torch.tensor(mask_row, dtype=torch.long)
        zones[b, :L] = torch.tensor(z_row, dtype=torch.long)
        has_title[b] = float(ht)
    return ids, mask, zones, has_title, y_l2, y_l1


def collate_body_batch(items: list[dict], *, pad_id: int = 1):
    max_l = max(x['length'] for x in items)
    B = len(items)
    ids = torch.full((B, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_l), dtype=torch.long)
    zones = torch.zeros((B, max_l), dtype=torch.long)
    body_mask = torch.zeros((B, max_l), dtype=torch.bool)
    has_title = torch.tensor([float(x['has_title']) for x in items], dtype=torch.float32)
    y_span_bin = torch.zeros((B, max_l, max_l), dtype=torch.float32)
    y_bio = torch.full((B, max_l), -100, dtype=torch.long)

    b_idx, s_idx, e_idx, s_zones, c_asserts, y_cat, y_assert = [], [], [], [], [], [], []
    for b, x in enumerate(items):
        L = x['length']
        ids[b, :L] = torch.tensor(x['ids'], dtype=torch.long)
        mask[b, :L] = 1
        zt = torch.tensor(x['zones'], dtype=torch.long)
        zones[b, :L] = zt
        bm = (zt == ZONE_DUTIES) | (zt == ZONE_REQ)
        body_mask[b, :L] = bm
        y_bio[b, :L] = torch.where(bm, torch.zeros(L, dtype=torch.long), torch.full((L,), -100, dtype=torch.long))
        for ts, te, cat_i, asrt_i, z_s, ca_i, _, _ in x['spans'][:48]:
            y_span_bin[b, ts, te] = 1.0
            y_bio[b, ts] = 1
            for k in range(ts + 1, te + 1):
                if y_bio[b, k] == 0:
                    y_bio[b, k] = 2
            b_idx.append(b); s_idx.append(ts); e_idx.append(te)
            s_zones.append(z_s); c_asserts.append(ca_i)
            y_cat.append(cat_i); y_assert.append(asrt_i)

    span_tensors = (
        torch.tensor(b_idx, dtype=torch.long),
        torch.tensor(s_idx, dtype=torch.long),
        torch.tensor(e_idx, dtype=torch.long),
        torch.tensor(s_zones, dtype=torch.long),
        torch.tensor(c_asserts, dtype=torch.long),
        torch.tensor(y_cat, dtype=torch.long),
        torch.tensor(y_assert, dtype=torch.long),
    )
    return ids, mask, zones, body_mask, has_title, y_span_bin, y_bio, span_tensors


def compute_priors(role_train: list[dict], body_train: list[dict], num_l2: int, num_l1: int):
    # Role logits have num_l2 + 1 (64) and num_l1 + 1 (13), where last index is OOT `unknown`
    c2 = Counter(x['y_l2'] for x in role_train)
    c1 = Counter(x['y_l1'] for x in role_train)
    n2_all = np.array([c2.get(i, 0) for i in range(num_l2 + 1)], dtype=np.float32)
    n1_all = np.array([c1.get(i, 0) for i in range(num_l1 + 1)], dtype=np.float32)
    p2 = np.maximum(n2_all, 1.0) / np.maximum(n2_all.sum(), 1.0)
    p1 = np.maximum(n1_all, 1.0) / np.maximum(n1_all.sum(), 1.0)

    c_cat = Counter(sp[2] for x in body_train for sp in x['spans'])
    arr_cat = np.array([max(1, c_cat.get(i, 0)) for i in range(len(SKILL_CATEGORIES))], dtype=np.float32)
    c_asrt = Counter(sp[3] for x in body_train for sp in x['spans'])
    arr_asrt = np.array([max(1, c_asrt.get(i, 0)) for i in range(len(SKILL_ASSERTIONS))], dtype=np.float32)

    return (
        n2_all,
        torch.tensor(np.log(p2), dtype=torch.float32),
        torch.tensor(np.log(p1), dtype=torch.float32),
        torch.tensor(np.log(arr_cat / arr_cat.sum()), dtype=torch.float32),
        torch.tensor(np.log(arr_asrt / arr_asrt.sum()), dtype=torch.float32),
    )


@torch.no_grad()
def encode_prototypes(model: XDataMacUnifiedModel, tokenizer, vocab: dict, device: torch.device):
    l2_texts, l1_texts = build_role_prototype_texts(vocab, criteria=role_classification.ROLE_CRITERIA)
    oot_texts = build_oot_prototype_texts()
    model.eval()
    def _enc(texts):
        outs = []
        for off in range(0, len(texts), 32):
            enc = tokenizer(texts[off:off + 32], padding=True, truncation=True, max_length=96, return_tensors='pt')
            ids, mask = enc['input_ids'].to(device), enc['attention_mask'].to(device)
            h = model.encode(ids, mask).float()
            mf = mask.unsqueeze(-1).float()
            pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9)
            outs.append(F.normalize(pooled, dim=-1).cpu())
        return torch.cat(outs, dim=0)
    return _enc(l2_texts), _enc(l1_texts), _enc(oot_texts)


@torch.no_grad()
def predict_role_logits(model: XDataMacUnifiedModel, items: list[dict], pad_id: int, device: torch.device, *, force_blind_title: bool = False):
    model.eval()
    l2_list, l1_list, y2_list, y1_list = [], [], [], []
    for off in range(0, len(items), 32):
        ids, mask, zones, ht, y2, y1 = collate_role_batch(items[off:off + 32], pad_id=pad_id, force_blind_title=force_blind_title)
        l2_out, l1_out, _ = model.forward_role(ids.to(device), mask.to(device), zones.to(device), ht.to(device))
        l2_list.append(l2_out.cpu().numpy()); l1_list.append(l1_out.cpu().numpy())
        y2_list.append(y2.numpy()); y1_list.append(y1.numpy())
    return np.concatenate(l2_list), np.concatenate(l1_list), np.concatenate(y2_list), np.concatenate(y1_list)


def eval_roles_metrics(l2_logits, l1_logits, y2, y1, vocab, *, t2=1.0, t1=1.0, alpha=0.5, tail_indices=()) -> dict:
    """Evaluate 63-class in-taxonomy accuracy & consistency strictly on in-taxonomy items (y2 < num_l2)."""
    num_l2 = len(vocab['l2_labels'])
    in_tax = np.asarray(y2) < num_l2
    l2_sub, l1_sub, y2_sub, y1_sub = l2_logits[in_tax], l1_logits[in_tax], y2[in_tax], y1[in_tax]

    preds_l2, preds_l1, confs_l2 = [], [], []
    consistent = 0
    parent_arr = vocab['parent_l1_idx']
    for row2, row1 in zip(l2_sub, l1_sub):
        # Set abstain_threshold=0.0 so we measure pure 63-class classification accuracy apples-to-apples with v2
        info = decode_hierarchical_role(row2[:num_l2], row1[:len(vocab['l1_labels'])], vocab, t2=t2, t1=t1, alpha=alpha, abstain_threshold=0.0)
        p2 = vocab['l2_to_idx'][info['role_id']]
        p1 = vocab['l1_to_idx'][info['role_family']]
        preds_l2.append(p2)
        preds_l1.append(p1)
        confs_l2.append(info['l2_confidence'])
        if parent_arr[p2] == p1:
            consistent += 1
    p2_arr = np.asarray(preds_l2)
    p1_arr = np.asarray(preds_l1)
    c2_arr = np.asarray(confs_l2)
    hi = c2_arr >= 0.70

    res = {
        'l1_acc': round(float(accuracy_score(y1_sub, p1_arr)), 4),
        'l2_acc': round(float(accuracy_score(y2_sub, p2_arr)), 4),
        'l2_macro_f1': round(float(f1_score(y2_sub, p2_arr, average='macro', zero_division=0)), 4),
        'tree_consistency': round(consistent / max(1, len(y2_sub)), 4),
        'conf70_cov': round(float(hi.mean()), 4),
        'conf70_acc': round(float(accuracy_score(y2_sub[hi], p2_arr[hi])) if hi.any() else 0.0, 4),
    }
    if tail_indices:
        tail_set = set(tail_indices)
        mask_tail = np.array([int(y) in tail_set for y in y2_sub], dtype=bool)
        if mask_tail.any():
            res['tail_l2_acc'] = round(float(accuracy_score(y2_sub[mask_tail], p2_arr[mask_tail])), 4)
            res['tail_n'] = int(mask_tail.sum())
    return res


def eval_oot_rejection(
    l2_logits,
    l1_logits,
    y2,
    vocab,
    *,
    t2: float = 1.0,
    t1: float = 1.0,
    alpha: float = 0.5,
    default_abstain_l2: float = 0.32,
    default_abstain_l1: float = 0.65,
    hard_floor_l2: float = 0.22,
) -> dict:
    """Measure OOT (`unknown`) rejection recall alongside in-taxonomy retention & accepted L2 accuracy."""
    num_l2 = len(vocab['l2_labels'])
    oot_total = oot_rejected = 0
    in_total = in_kept = in_kept_ok = 0
    for row2, row1, yt in zip(l2_logits, l1_logits, y2):
        info = decode_hierarchical_role(
            row2, row1, vocab,
            t2=t2, t1=t1, alpha=alpha,
            abstain_threshold=None,
            default_abstain_l2=default_abstain_l2,
            default_abstain_l1=default_abstain_l1,
            hard_floor_l2=hard_floor_l2,
        )
        pred_id = info['role_id']
        if int(yt) == num_l2:
            oot_total += 1
            if pred_id == 'unknown':
                oot_rejected += 1
        else:
            in_total += 1
            if pred_id != 'unknown':
                in_kept += 1
                if pred_id == vocab['l2_labels'][int(yt)]:
                    in_kept_ok += 1
    return {
        'oot_n': oot_total,
        'oot_rejection_recall': round(oot_rejected / max(1, oot_total), 4),
        'in_taxonomy_n': in_total,
        'in_taxonomy_retention': round(in_kept / max(1, in_total), 4),
        'accepted_l2_acc': round(in_kept_ok / max(1, in_kept), 4),
    }


@torch.no_grad()
def eval_chunks_fast(model: XDataMacUnifiedModel, items: list[dict], pad_id: int, device: torch.device, *, span_threshold: float = 0.0, lexicon: dict | None = None) -> dict:
    model.eval()
    tp_bin = fp_bin = fn_bin = 0
    tp_cat = fp_cat = fn_cat = 0
    cat_hits = cat_total = asrt_hits = asrt_total = 0

    for off in range(0, len(items), 16):
        batch = items[off:off + 16]
        ids, mask, _, bmask, _, _, _, _ = collate_body_batch(batch, pad_id=pad_id)
        h, sp_scores, _ = model.forward_span(ids.to(device), mask.to(device), bmask.to(device))
        sp_np = sp_scores.cpu().numpy()

        for bi, ex in enumerate(batch):
            L = ex['length']
            preds = decode_spans_from_outputs(
                ex['raw_body'], ex['offsets'], ex['zones'], ex['segments'],
                sp_np[bi, :L, :L], h[bi:bi + 1, :L], model, span_threshold=span_threshold, lexicon=lexicon,
            )
            gold_set = {(rs, re_i): (cat_name, asrt_i) for rs, re_i, cat_name, asrt_i in ex['gold_eval']}
            pred_bin = {(p['start'], p['end']) for p in preds}
            gold_bin = set(gold_set.keys())
            tp_bin += len(pred_bin & gold_bin); fp_bin += len(pred_bin - gold_bin); fn_bin += len(gold_bin - pred_bin)

            pred_cat = {(p['start'], p['end'], p['skill_category']) for p in preds}
            gold_cat = {(rs, re_i, cn) for (rs, re_i), (cn, _) in gold_set.items()}
            tp_cat += len(pred_cat & gold_cat); fp_cat += len(pred_cat - gold_cat); fn_cat += len(gold_cat - pred_cat)

            for p in preds:
                span_k = (p['start'], p['end'])
                if span_k in gold_set:
                    g_cat, g_asrt = gold_set[span_k]
                    cat_total += 1; cat_hits += int(p['skill_category'] == g_cat)
                    asrt_total += 1; asrt_hits += int(SKILL_ASSERT_TO_IDX[p['assertion']] == g_asrt)

    def _f1(tp, fp, fn):
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        return (2 * p * r / max(1e-9, p + r)), p, r

    bf1, bp, br = _f1(tp_bin, fp_bin, fn_bin)
    cf1, cp, cr = _f1(tp_cat, fp_cat, fn_cat)
    return {
        'proposal_p': round(bp, 4), 'proposal_r': round(br, 4), 'proposal_f1': round(bf1, 4),
        'exact_cat_p': round(cp, 4), 'exact_cat_r': round(cr, 4), 'exact_cat_f1': round(cf1, 4),
        'matched_cat_acc': round(cat_hits / max(1, cat_total), 4),
        'matched_assert_acc': round(asrt_hits / max(1, asrt_total), 4),
    }


def eval_end_to_end_raw_bodies(
    predictor: XDataLocalPredictor,
    raw_bodies: list[dict],
    *,
    merge_dictionary_rules: bool,
    span_threshold_override: float | None = None,
) -> dict:
    """Evaluate un-truncated full-job unique skill term precision/recall/F1, 13-class F1 & assertion acc."""
    if span_threshold_override is not None:
        predictor.calib['span_threshold'] = span_threshold_override

    tp_t = fp_t = fn_t = 0
    tp_c = fp_c = fn_c = 0
    cat_tp, cat_fp, cat_fn = Counter(), Counter(), Counter()
    asrt_gold, asrt_pred = [], []
    hallucinations = 0
    total_preds = 0

    for row in raw_bodies:
        body = row['body']
        out = predictor.predict(row.get('title'), body, row.get('company_name'), merge_dictionary_rules=merge_dictionary_rules)
        pred_skills = out['skills']
        gold_skills = [s for s in row['skills'] if s.get('assertion') != 'negated' and (s.get('term') or '').strip()]

        for ps in pred_skills:
            total_preds += 1
            if body[ps['start']:ps['end']] != ps['term']:
                hallucinations += 1

        p_terms = {ps['term'].strip().lower(): ps for ps in pred_skills}
        g_terms = {gs['term'].strip().lower(): gs for gs in gold_skills}

        p_set, g_set = set(p_terms), set(g_terms)
        tp_t += len(p_set & g_set); fp_t += len(p_set - g_set); fn_t += len(g_set - p_set)

        p_cat_set = {(k, v['skill_category']) for k, v in p_terms.items()}
        g_cat_set = {(k, v.get('skill_category', 'other')) for k, v in g_terms.items()}
        tp_c += len(p_cat_set & g_cat_set); fp_c += len(p_cat_set - g_cat_set); fn_c += len(g_cat_set - p_cat_set)

        for k in p_set | g_set:
            if k in p_terms and k in g_terms:
                pc, gc_name = p_terms[k]['skill_category'], g_terms[k].get('skill_category', 'other')
                if pc == gc_name:
                    cat_tp[gc_name] += 1
                else:
                    cat_fp[pc] += 1; cat_fn[gc_name] += 1
                asrt_gold.append(g_terms[k].get('assertion', 'mentioned'))
                asrt_pred.append(p_terms[k]['assertion'])
            elif k in p_terms:
                cat_fp[p_terms[k]['skill_category']] += 1
            else:
                cat_fn[g_terms[k].get('skill_category', 'other')] += 1

    def _f1(tp, fp, fn):
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        return (2 * p * r / max(1e-9, p + r)), p, r

    tf1, tp_val, tr_val = _f1(tp_t, fp_t, fn_t)
    cf1, cp_val, cr_val = _f1(tp_c, fp_c, fn_c)
    per_cat = {}
    for c in SKILL_CATEGORIES:
        f1_c, pc, rc = _f1(cat_tp[c], cat_fp[c], cat_fn[c])
        per_cat[c] = {'p': round(pc, 4), 'r': round(rc, 4), 'f1': round(f1_c, 4), 'support': cat_tp[c] + cat_fn[c]}

    asrt_acc = float(accuracy_score(asrt_gold, asrt_pred)) if asrt_gold else 0.0
    asrt_mac = float(f1_score(asrt_gold, asrt_pred, labels=list(SKILL_ASSERTIONS), average='macro', zero_division=0)) if asrt_gold else 0.0
    return {
        'term_p': round(tp_val, 4), 'term_r': round(tr_val, 4), 'term_f1': round(tf1, 4),
        'exact_term_cat_p': round(cp_val, 4), 'exact_term_cat_r': round(cr_val, 4), 'exact_term_cat_f1': round(cf1, 4),
        'matched_assertion_acc': round(asrt_acc, 4),
        'matched_assertion_macro_f1': round(asrt_mac, 4),
        'hallucination_rate': round(hallucinations / max(1, total_preds), 6),
        'per_category': per_cat,
    }


def _merge_rule_skills(raw_body: str, title: str | None, neural_skills: list[dict], company_name: str | None) -> list[dict]:
    from infer import _EXTRA_NEGATION_RE, body_rules, extract_domain_skills, normalize

    skills = list(neural_skills)
    seen_terms = {(normalize(s['term']), s['assertion']) for s in skills}
    all_body_segs = extract_all_valid_body_segments(title, raw_body)

    plan = body_rules.plan(raw_body, company_name=company_name)
    for ks in plan['known']:
        if ks.get('assertion') == 'negated' or _EXTRA_NEGATION_RE.search(ks.get('evidence_quote') or ''):
            continue
        term = ks['term']
        assertion = ks.get('assertion', 'mentioned')
        key = (normalize(term), assertion)
        if key in seen_terms:
            continue
        for seg in all_body_segs:
            seg_txt = raw_body[seg.raw_start:seg.raw_end]
            idx = seg_txt.find(term)
            if idx < 0:
                idx = seg_txt.lower().find(term.lower())
            if idx >= 0:
                rs = seg.raw_start + idx
                re_i = rs + len(term)
                if not any(not (re_i <= ex['start'] or rs >= ex['end']) for ex in skills):
                    skills.append({
                        'term': raw_body[rs:re_i],
                        'skill_category': ks.get('skill_category', 'other'),
                        'assertion': assertion,
                        'start': rs,
                        'end': re_i,
                        'confidence': 1.0,
                    })
                    seen_terms.add(key)
                    break

    for ds in extract_domain_skills(raw_body, all_body_segs, company_name=company_name):
        key = (normalize(ds['term']), ds['assertion'])
        if key in seen_terms:
            continue
        if any(not (ds['end'] <= ex['start'] or ds['start'] >= ex['end']) for ex in skills):
            continue
        skills.append(ds)
        seen_terms.add(key)
    return skills


@torch.no_grad()
def collect_body_neural_cache(predictor: XDataLocalPredictor, raw_bodies: list[dict], *, min_score_for_cache: float = -1.2, max_spans: int = 40) -> list[dict]:
    """Run INT8 neural encoder ONCE per body and cache chunks + candidate decoded spans above min_score_for_cache."""
    from infer import normalize

    cached = []
    for row in raw_bodies:
        body = row['body']
        chunks = build_condensed_chunks(row.get('title'), body, row.get('company_name'), max_body_chars=7200, chunk_char_limit=520, max_chunks=9)
        enc = predictor.tokenizer(
            [c['condensed_text'] for c in chunks],
            padding=True, truncation=True, max_length=predictor.max_len,
            return_offsets_mapping=True, return_tensors='pt',
        )
        offsets_batch = enc.pop('offset_mapping').tolist()
        zones_list = [char_zones_for_tokens(offsets_batch[idx], chunks[idx]['segments'], has_title=chunks[idx]['has_title']) for idx in range(len(chunks))]
        zone_t = torch.tensor(zones_list, dtype=torch.long)
        body_mask = (zone_t == ZONE_DUTIES) | (zone_t == ZONE_REQ)
        h = predictor.model.encode(enc['input_ids'], enc['attention_mask'])
        sp_scores, _ = predictor.model.span_head.forward_proposal(h, enc['attention_mask'], body_mask)

        chunk_preds = []
        for ci, c in enumerate(chunks):
            chunk_preds.append(decode_spans_from_outputs(
                body, offsets_batch[ci], zones_list[ci], c['segments'],
                sp_scores[ci].numpy(), h[ci:ci + 1], predictor.model,
                span_threshold=min_score_for_cache, lexicon=predictor.lexicon, max_spans=max_spans,
            ))
        cached.append({'row': row, 'chunks': chunks, 'chunk_preds': chunk_preds})
    return cached


def eval_from_body_cache(cached: list[dict], *, span_threshold: float, merge_dictionary_rules: bool) -> dict:
    """Fast exact evaluation of end-to-end raw body metrics from cached neural span proposals."""
    from infer import normalize

    min_conf = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, span_threshold)))))
    tp_t = fp_t = fn_t = 0
    tp_c = fp_c = fn_c = 0
    cat_tp, cat_fp, cat_fn = Counter(), Counter(), Counter()
    asrt_gold, asrt_pred = [], []
    hallucinations = total_preds = 0

    for item in cached:
        row = item['row']
        body = row['body']
        skills: list[dict] = []
        seen_terms: set[tuple[str, str]] = set()
        for chunk_sp in item['chunk_preds']:
            for s in chunk_sp:
                if s['confidence'] < min_conf:
                    continue
                key = (normalize(s['term']), s['assertion'])
                if key in seen_terms:
                    continue
                if any(not (s['end'] <= ex['start'] or s['start'] >= ex['end']) for ex in skills):
                    continue
                seen_terms.add(key)
                skills.append(s)
        if merge_dictionary_rules:
            skills = _merge_rule_skills(body, row.get('title'), skills, row.get('company_name'))

        gold_skills = [s for s in row['skills'] if s.get('assertion') != 'negated' and (s.get('term') or '').strip()]
        for ps in skills:
            total_preds += 1
            if body[ps['start']:ps['end']] != ps['term']:
                hallucinations += 1

        p_terms = {ps['term'].strip().lower(): ps for ps in skills}
        g_terms = {gs['term'].strip().lower(): gs for gs in gold_skills}
        p_set, g_set = set(p_terms), set(g_terms)
        tp_t += len(p_set & g_set); fp_t += len(p_set - g_set); fn_t += len(g_set - p_set)

        p_cat_set = {(k, v['skill_category']) for k, v in p_terms.items()}
        g_cat_set = {(k, v.get('skill_category', 'other')) for k, v in g_terms.items()}
        tp_c += len(p_cat_set & g_cat_set); fp_c += len(p_cat_set - g_cat_set); fn_c += len(g_cat_set - p_cat_set)

        for k in p_set | g_set:
            if k in p_terms and k in g_terms:
                pc, gc_name = p_terms[k]['skill_category'], g_terms[k].get('skill_category', 'other')
                if pc == gc_name:
                    cat_tp[gc_name] += 1
                else:
                    cat_fp[pc] += 1; cat_fn[gc_name] += 1
                asrt_gold.append(g_terms[k].get('assertion', 'mentioned'))
                asrt_pred.append(p_terms[k]['assertion'])
            elif k in p_terms:
                cat_fp[p_terms[k]['skill_category']] += 1
            else:
                cat_fn[g_terms[k].get('skill_category', 'other')] += 1

    def _f1(tp, fp, fn):
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        return (2 * p * r / max(1e-9, p + r)), p, r

    tf1, tp_val, tr_val = _f1(tp_t, fp_t, fn_t)
    cf1, cp_val, cr_val = _f1(tp_c, fp_c, fn_c)
    per_cat = {
        c: {'p': round(_f1(cat_tp[c], cat_fp[c], cat_fn[c])[1], 4),
            'r': round(_f1(cat_tp[c], cat_fp[c], cat_fn[c])[2], 4),
            'f1': round(_f1(cat_tp[c], cat_fp[c], cat_fn[c])[0], 4),
            'support': cat_tp[c] + cat_fn[c]}
        for c in SKILL_CATEGORIES
    }
    asrt_acc = float(accuracy_score(asrt_gold, asrt_pred)) if asrt_gold else 0.0
    asrt_mac = float(f1_score(asrt_gold, asrt_pred, labels=list(SKILL_ASSERTIONS), average='macro', zero_division=0)) if asrt_gold else 0.0
    return {
        'term_p': round(tp_val, 4), 'term_r': round(tr_val, 4), 'term_f1': round(tf1, 4),
        'exact_term_cat_p': round(cp_val, 4), 'exact_term_cat_r': round(cr_val, 4), 'exact_term_cat_f1': round(cf1, 4),
        'matched_assertion_acc': round(asrt_acc, 4),
        'matched_assertion_macro_f1': round(asrt_mac, 4),
        'hallucination_rate': round(hallucinations / max(1, total_preds), 6),
        'per_category': per_cat,
    }


def calibrate_role_params(l2_val, l1_val, y2_val, vocab) -> tuple[float, float, float, float, float, float]:
    """Calibrate temperatures (t2, t1, alpha) on valid taxonomy + sweep OOT gate thresholds."""
    num_l2 = len(vocab['l2_labels'])
    in_tax = np.asarray(y2_val) < num_l2
    l2_in, l1_in, y2_in = l2_val[in_tax, :num_l2], l1_val[in_tax, :len(vocab['l1_labels'])], y2_val[in_tax]
    parent_idx = np.asarray(vocab['parent_l1_idx'], dtype=np.int64)

    def nll(params):
        t2, t1, alpha = params
        if t2 <= 0.1 or t1 <= 0.1 or alpha < 0.0 or alpha > 2.0:
            return 1e6
        s2 = l2_in / t2; s1 = l1_in / t1
        lp2 = s2 - np.log(np.exp(s2 - s2.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s2.max(axis=1, keepdims=True)
        lp1 = s1 - np.log(np.exp(s1 - s1.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s1.max(axis=1, keepdims=True)
        joint = lp2 + alpha * lp1[:, parent_idx]
        joint = joint - np.log(np.exp(joint - joint.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - joint.max(axis=1, keepdims=True)
        return float(-joint[np.arange(len(y2_in)), y2_in].mean())

    res = minimize(nll, x0=[1.0, 1.0, 0.45], bounds=[(0.25, 3.0), (0.25, 3.0), (0.0, 1.5)], method='L-BFGS-B')
    t2, t1, alpha = float(res.x[0]), float(res.x[1]), float(res.x[2])

    # Sweep OOT threshold defaults on role_va so in_taxonomy_retention >= 0.96 and OOT recall is maximized
    best_cfg = (0.28, 0.55, 0.18)
    best_obj = -1.0
    for dl2 in (0.24, 0.28, 0.32, 0.36):
        for dl1 in (0.50, 0.60, 0.70):
            for fl2 in (0.16, 0.20, 0.24):
                m = eval_oot_rejection(l2_val, l1_val, y2_val, vocab, t2=t2, t1=t1, alpha=alpha,
                                       default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2)
                if m['in_taxonomy_retention'] >= 0.96:
                    obj = m['oot_rejection_recall'] + 0.5 * m['in_taxonomy_retention']
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (dl2, dl1, fl2)
    return t2, t1, alpha, best_cfg[0], best_cfg[1], best_cfg[2]


def run_training():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    rng = random.Random(42)
    torch.manual_seed(42)
    np.random.seed(42)

    print(f'Using device={device}, backbone={BACKBONE}, max_len={MAX_LEN}', flush=True)
    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    t0 = time.time()
    role_rows = load_jsonl(DATA_DIR / 'roles_stratified.jsonl')
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    role_splits = prepare_role_features(role_rows, tokenizer, vocab, max_len=MAX_LEN)
    body_chunks = prepare_body_chunks(body_rows, tokenizer, max_len=MAX_LEN)
    lex_items = prepare_lexicon_items(lexicon, tokenizer)

    body_va_raw = [r for r in body_rows if r['split'] == 'val']
    body_te_raw = [r for r in body_rows if r['split'] == 'test']

    print(
        f'Prepared v4 datasets in {time.time()-t0:.1f}s | '
        f'Roles(tr={len(role_splits["train"])}, va={len(role_splits["val"])}, te={len(role_splits["test"])}) | '
        f'BodyChunks(tr={len(body_chunks["train"])}, va={len(body_chunks["val"])}, te={len(body_chunks["test"])}) | '
        f'LexiconTerms={len(lex_items)}',
        flush=True,
    )

    role_tr, role_va, role_te = role_splits['train'], role_splits['val'], role_splits['test']
    # Keep ALL positive-span train chunks + 35% of zero-span negative train chunks for efficient MPS cycles; keep val/test 100% full
    body_tr_full, body_va, body_te = body_chunks['train'], body_chunks['val'], body_chunks['test']
    pos_tr = [c for c in body_tr_full if c['spans']]
    neg_tr = [c for c in body_tr_full if not c['spans']]
    neg_keep = rng.sample(neg_tr, k=min(len(neg_tr), max(400, int(0.35 * len(neg_tr)))))
    body_tr = pos_tr + neg_keep
    rng.shuffle(body_tr)

    num_l2_tax = len(vocab['l2_labels'])
    role_counts_arr, log_prior_l2, log_prior_l1, log_prior_cat, log_prior_asrt = compute_priors(
        role_tr, body_tr, num_l2_tax, len(vocab['l1_labels'])
    )
    tail_indices = sorted(range(num_l2_tax), key=lambda i: role_counts_arr[i])[:15]
    sibling_mask = build_sibling_mask(vocab['parent_l1_idx'], device=device)

    model = XDataMacUnifiedModel(BACKBONE, num_l2=num_l2_tax, num_l1=len(vocab['l1_labels'])).to(device)
    p2_init, p1_init, p_oot_init = encode_prototypes(model, tokenizer, vocab, device)
    model.role_head.init_from_prototypes(p2_init, p1_init)
    model.role_head.init_oot_prototypes(p_oot_init)

    # Warm-start from v3 FP32 checkpoint (fallback to v2 if v3 backup absent)
    warm_ckpt = CKPT_DIR / 'xdata_unified_fp32_v3.pt'
    if not warm_ckpt.exists():
        warm_ckpt = CKPT_DIR / 'xdata_unified_fp32_v2.pt'
    if warm_ckpt.exists():
        v_sd = torch.load(warm_ckpt, map_location='cpu', weights_only=True)
        cur_sd = model.state_dict()
        loaded_keys = 0
        for k, v in v_sd.items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v
                loaded_keys += 1
            elif k == 'span_head.width_emb.weight' and v.shape[0] < cur_sd[k].shape[0]:
                cur_sd[k][:v.shape[0]] = v
                loaded_keys += 1
        model.load_state_dict(cur_sd, strict=True)
        print(f'[Warm-Start] Loaded {loaded_keys} tensors from {warm_ckpt.name}', flush=True)

    p2_anchor = p2_init.to(device)
    anchor_weights = torch.tensor([0.05 / math.sqrt(n + 1.0) for n in role_counts_arr[:num_l2_tax]], dtype=torch.float32, device=device)

    lp2_dev = log_prior_l2.to(device)
    lp1_dev = log_prior_l1.to(device)
    lpc_dev = log_prior_cat.to(device)
    lpa_dev = log_prior_asrt.to(device)

    role_sample_probs = np.array([1.0 / math.sqrt(max(1.0, role_counts_arr[x['y_l2']])) for x in role_tr], dtype=np.float64)
    role_sample_probs /= role_sample_probs.sum()

    EPOCHS = 2 if warm_ckpt.exists() else 3
    BATCH_BODY = 14
    BATCH_ROLE = 14
    model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.span_head.parameters()) + list(model.role_head.parameters())
    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': 2.5e-5 if warm_ckpt.exists() else 4.0e-5, 'weight_decay': 0.01},
        {'params': head_params, 'lr': 1.0e-4 if warm_ckpt.exists() else 1.5e-4, 'weight_decay': 0.01},
    ])
    total_steps = EPOCHS * math.ceil(len(body_tr) / BATCH_BODY)
    warmup = max(20, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.10, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    body_lengths = [x['length'] for x in body_tr]
    role_lengths = [x['length'] for x in role_tr]
    best_score = -1.0
    fp32_path = CKPT_DIR / 'xdata_unified_fp32.pt'

    print('\n=== Stage A: MPS bfloat16 v4 Multi-Task Training (Long-JD Fixed + Shadow Replay + OOT Guard) ===', flush=True)
    for ep in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        body_batches = make_bucketed_batches(list(range(len(body_tr))), body_lengths, BATCH_BODY, rng)
        sampled_role_idx = np.random.choice(len(role_tr), size=len(body_tr), replace=True, p=role_sample_probs).tolist()
        role_batches = make_bucketed_batches(sampled_role_idx, role_lengths, BATCH_ROLE, rng)

        running_s, running_r = [], []
        for step_i, (b_idx_list, r_idx_list) in enumerate(zip(body_batches, role_batches), 1):
            optimizer.zero_grad(set_to_none=True)

            # 1) Body Span Loss + Context-Aware Cat/Assertion + Lexicon Anchor
            b_items = [body_tr[i] for i in b_idx_list]
            ids, mask, _, bmask, _, y_sb, y_bio, span_t = collate_body_batch(b_items, pad_id=pad_id)
            sb_idx, ss_idx, se_idx, sz_idx, ca_idx, y_cat, y_asrt = span_t
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'mps')):
                h_b = model.encode(ids.to(device), mask.to(device))
            sp_scores, bio_logits = model.span_head.forward_proposal(h_b, mask.to(device), bmask.to(device))
            loss_span = global_pointer_binary_loss(y_sb.to(device), sp_scores) + 0.5 * F.cross_entropy(bio_logits.view(-1, 3), y_bio.to(device).view(-1), ignore_index=-100)
            if sb_idx.numel() > 0:
                cat_l, asrt_l = model.span_head.forward_span_details(
                    h_b, sb_idx.to(device), ss_idx.to(device), se_idx.to(device), sz_idx.to(device), ca_idx.to(device),
                )
                loss_cat = F.cross_entropy(cat_l + 0.35 * lpc_dev, y_cat.to(device), label_smoothing=0.05)
                loss_asrt = 0.7 * F.cross_entropy(asrt_l + 0.50 * lpa_dev, y_asrt.to(device), label_smoothing=0.03)
                loss_span = loss_span + loss_cat + loss_asrt

            # Lexicon category auxiliary batch (supervises 13 categories on all 4.3k+ verified canonical terms)
            if lex_items and step_i % 2 == 1:
                l_sample = rng.sample(lex_items, k=min(48, len(lex_items)))
                l_ids, l_mask, lb, ls, le, lz, ly = collate_lexicon_batch(l_sample, pad_id=pad_id)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'mps')):
                    h_lex = model.encode(l_ids.to(device), l_mask.to(device))
                lex_cat_l, _ = model.span_head.forward_span_details(h_lex, lb.to(device), ls.to(device), le.to(device), lz.to(device))
                loss_span = loss_span + 0.25 * F.cross_entropy(lex_cat_l + 0.35 * lpc_dev, ly.to(device), label_smoothing=0.05)

            loss_span.backward()
            running_s.append(float(loss_span.item()))

            # 2) Role Loss (Title Dropout p=0.40 + Sibling Hard-Negative Margin + Anchor Reg + OOT Orthogonality)
            r_items = [role_tr[i] for i in r_idx_list]
            r_ids, r_mask, r_zones, r_ht, y2, y1 = collate_role_batch(r_items, pad_id=pad_id, title_dropout_p=0.40, rng=rng)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'mps')):
                h_r = model.encode(r_ids.to(device), r_mask.to(device))
            y2_dev, y1_dev = y2.to(device), y1.to(device)
            l2_l, l1_l, cos_l2 = model.role_head(h_r, r_mask.to(device), r_zones.to(device), r_ht.to(device))
            loss_r2 = F.cross_entropy(l2_l + 0.45 * lp2_dev, y2_dev, label_smoothing=0.03)
            loss_r1 = 0.5 * F.cross_entropy(l1_l + 0.25 * lp1_dev, y1_dev, label_smoothing=0.02)
            loss_sib = 0.5 * sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
            w2_norm = F.normalize(model.role_head.w_l2.float(), dim=-1)
            loss_anchor = (anchor_weights * (w2_norm - p2_anchor).pow(2).sum(dim=-1)).sum()
            loss_oot_orth = 0.1 * oot_orthogonality_loss(model.role_head.w_oot)
            loss_role = loss_r2 + loss_r1 + loss_sib + loss_anchor + loss_oot_orth
            loss_role.backward()
            running_r.append(float(loss_role.item()))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step_i % 200 == 0:
                print(f'  Epoch {ep} step {step_i}/{len(body_batches)} | loss_s={np.mean(running_s[-50:]):.3f} loss_r={np.mean(running_r[-50:]):.3f}', flush=True)

        va_l2, va_l1, va_y2, va_y1 = predict_role_logits(model, role_va, pad_id, device)
        r_metrics = eval_roles_metrics(va_l2, va_l1, va_y2, va_y1, vocab, tail_indices=tail_indices)
        oot_va = eval_oot_rejection(va_l2, va_l1, va_y2, vocab)
        sp_metrics = eval_chunks_fast(model, body_va[:400], pad_id, device, span_threshold=0.0, lexicon=lexicon)
        combo = 0.40 * r_metrics['l2_acc'] + 0.15 * oot_va['oot_rejection_recall'] + 0.45 * sp_metrics['exact_cat_f1']
        print(
            f'Epoch {ep}/{EPOCHS} ({time.time()-ep_t0:.1f}s) | val_role(L2={r_metrics["l2_acc"]:.4f}, macF1={r_metrics["l2_macro_f1"]:.4f}, '
            f'ootRec={oot_va["oot_rejection_recall"]:.4f}, inRet={oot_va["in_taxonomy_retention"]:.4f}) '
            f'| val_span(propF1={sp_metrics["proposal_f1"]:.4f}, exactCatF1={sp_metrics["exact_cat_f1"]:.4f}, asrtAcc={sp_metrics["matched_assert_acc"]:.4f})',
            flush=True,
        )
        if combo > best_score:
            best_score = combo
            torch.save({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, fp32_path)

    best_sd = torch.load(fp32_path, map_location='cpu', weights_only=True)
    model.load_state_dict(best_sd)
    del optimizer, scheduler
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()

    print('\n=== Stage B: MPS Range-Controlled QAT + qnnpack INT8 Conversion ===', flush=True)
    qat_t0 = time.time()
    qat_model = attach_mps_qat(model, sigma_clip=6.0, percentile=0.9995).to(device)
    model.cpu()

    set_qat_mode(qat_model, calibrating=True, qat_enabled=False)
    qat_model.eval()
    with torch.no_grad():
        for b_idx_list in make_bucketed_batches(list(range(len(body_tr))), body_lengths, BATCH_BODY, rng)[:90]:
            ids, mask, _, bmask, _, _, _, _ = collate_body_batch([body_tr[i] for i in b_idx_list], pad_id=pad_id)
            qat_model.forward_span(ids.to(device), mask.to(device), bmask.to(device))
        for r_idx_list in make_bucketed_batches(list(range(len(role_tr))), role_lengths, BATCH_ROLE, rng)[:60]:
            r_ids, r_mask, r_zones, r_ht, _, _ = collate_role_batch([role_tr[i] for i in r_idx_list], pad_id=pad_id)
            qat_model.forward_role(r_ids.to(device), r_mask.to(device), r_zones.to(device), r_ht.to(device))
    print(f'[QAT B1] Calibrated 150 batches in {time.time()-qat_t0:.1f}s', flush=True)

    set_qat_mode(qat_model, calibrating=False, qat_enabled=True)
    qat_model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
    qat_model.train()
    qat_opt = torch.optim.AdamW([p for p in qat_model.parameters() if p.requires_grad], lr=8e-6, weight_decay=0.01)
    b_qat_batches = make_bucketed_batches(list(range(len(body_tr))), body_lengths, BATCH_BODY, rng)[:400]
    r_qat_idx = np.random.choice(len(role_tr), size=len(b_qat_batches) * BATCH_ROLE, replace=True, p=role_sample_probs).tolist()
    r_qat_batches = make_bucketed_batches(r_qat_idx, role_lengths, BATCH_ROLE, rng)

    for b_idx_list, r_idx_list in zip(b_qat_batches, r_qat_batches):
        qat_opt.zero_grad(set_to_none=True)
        b_items = [body_tr[i] for i in b_idx_list]
        ids, mask, _, bmask, _, y_sb, y_bio, span_t = collate_body_batch(b_items, pad_id=pad_id)
        sb_idx, ss_idx, se_idx, sz_idx, ca_idx, y_cat, y_asrt = span_t
        h_b = qat_model.encode(ids.to(device), mask.to(device))
        sp_scores, bio_logits = qat_model.span_head.forward_proposal(h_b, mask.to(device), bmask.to(device))
        loss_s = global_pointer_binary_loss(y_sb.to(device), sp_scores) + 0.5 * F.cross_entropy(bio_logits.view(-1, 3), y_bio.to(device).view(-1), ignore_index=-100)
        if sb_idx.numel() > 0:
            cat_l, asrt_l = qat_model.span_head.forward_span_details(h_b, sb_idx.to(device), ss_idx.to(device), se_idx.to(device), sz_idx.to(device), ca_idx.to(device))
            loss_s = loss_s + F.cross_entropy(cat_l + 0.35 * lpc_dev, y_cat.to(device), label_smoothing=0.05) + 0.7 * F.cross_entropy(asrt_l + 0.50 * lpa_dev, y_asrt.to(device), label_smoothing=0.03)
        loss_s.backward()

        r_items = [role_tr[i] for i in r_idx_list]
        r_ids, r_mask, r_zones, r_ht, y2, y1 = collate_role_batch(r_items, pad_id=pad_id, title_dropout_p=0.35, rng=rng)
        y2_dev, y1_dev = y2.to(device), y1.to(device)
        l2_l, l1_l, cos_l2 = qat_model.forward_role(r_ids.to(device), r_mask.to(device), r_zones.to(device), r_ht.to(device))
        loss_r = (
            F.cross_entropy(l2_l + 0.45 * lp2_dev, y2_dev, label_smoothing=0.03)
            + 0.5 * F.cross_entropy(l1_l + 0.25 * lp1_dev, y1_dev, label_smoothing=0.02)
            + 0.5 * sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
            + 0.1 * oot_orthogonality_loss(qat_model.role_head.w_oot)
        )
        loss_r.backward()

        torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 0.5)
        qat_opt.step()
    print(f'[QAT B2] Range-locked QAT fine-tuning finished ({len(b_qat_batches)} steps, total {time.time()-qat_t0:.1f}s)', flush=True)

    del qat_opt
    int8_model = convert_qat_to_qnnpack_int8(qat_model)
    del qat_model
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()

    int8_path = CKPT_DIR / 'xdata_unified_int8_qnnpack.pt'
    torch.save({
        'state_dict': int8_model.state_dict(),
        'qmeta': extract_qnnpack_metadata(int8_model),
        'backbone': BACKBONE,
    }, int8_path)
    tokenizer.save_pretrained(str(CKPT_DIR / 'tokenizer'))

    print('\n=== Stage C: Post-QAT End-to-End Calibration & Lockbox Test Evaluation ===', flush=True)
    cpu_dev = torch.device('cpu')
    va_l2_int8, va_l1_int8, va_y2, _ = predict_role_logits(int8_model, role_va, pad_id, cpu_dev)
    t2, t1, alpha, dl2, dl1, fl2 = calibrate_role_params(va_l2_int8, va_l1_int8, va_y2, vocab)

    (CKPT_DIR / 'calibration.json').write_text(json.dumps({
        'backbone': BACKBONE, 'max_len': MAX_LEN, 't2': round(t2, 4), 't1': round(t1, 4), 'alpha': round(alpha, 4),
        'default_abstain_l2': dl2, 'default_abstain_l1': dl1, 'hard_floor_l2': fl2, 'span_threshold': 0.0,
    }, indent=2), encoding='utf-8')

    # Single-pass neural cache on validation bodies for fast span_threshold sweep
    int8_pred = XDataLocalPredictor(CKPT_DIR, use_int8=True)
    va_cache = collect_body_neural_cache(int8_pred, body_va_raw[:400], min_score_for_cache=-1.05)
    best_thr, best_va_f1 = 0.0, -1.0
    for thr in (-0.90, -0.75, -0.60, -0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45, 0.60):
        res_va = eval_from_body_cache(va_cache, span_threshold=thr, merge_dictionary_rules=False)
        if res_va['exact_term_cat_f1'] > best_va_f1:
            best_va_f1 = res_va['exact_term_cat_f1']
            best_thr = thr

    calib_cfg = {
        'backbone': BACKBONE,
        'max_len': MAX_LEN,
        't2': round(t2, 4),
        't1': round(t1, 4),
        'alpha': round(alpha, 4),
        'default_abstain_l2': dl2,
        'default_abstain_l1': dl1,
        'hard_floor_l2': fl2,
        'span_threshold': round(best_thr, 2),
    }
    (CKPT_DIR / 'calibration.json').write_text(json.dumps(calib_cfg, indent=2), encoding='utf-8')
    int8_pred.calib = calib_cfg
    print('Calibrated params on INT8 val:', calib_cfg, '| val exact_term_cat_f1:', best_va_f1, flush=True)

    # Full Lockbox Eval
    fp32_model = XDataMacUnifiedModel(BACKBONE, num_l2=num_l2_tax, num_l1=len(vocab['l1_labels']))
    fp32_model.load_state_dict(best_sd)

    fp_l2, fp_l1, te_y2, te_y1 = predict_role_logits(fp32_model, role_te, pad_id, cpu_dev)
    q8_l2, q8_l1, _, _ = predict_role_logits(int8_model, role_te, pad_id, cpu_dev)
    q8_blind_l2, q8_blind_l1, blind_y2, blind_y1 = predict_role_logits(
        int8_model, [x for x in role_te if x['body_toks'] >= 8 and x['y_l2'] < num_l2_tax], pad_id, cpu_dev, force_blind_title=True,
    )

    role_fp32_metrics = eval_roles_metrics(fp_l2, fp_l1, te_y2, te_y1, vocab, t2=t2, t1=t1, alpha=alpha, tail_indices=tail_indices)
    role_int8_metrics = eval_roles_metrics(q8_l2, q8_l1, te_y2, te_y1, vocab, t2=t2, t1=t1, alpha=alpha, tail_indices=tail_indices)
    role_blind_metrics = eval_roles_metrics(q8_blind_l2, q8_blind_l1, blind_y2, blind_y1, vocab, t2=t2, t1=t1, alpha=alpha)
    oot_eval_int8 = eval_oot_rejection(
        q8_l2, q8_l1, te_y2, vocab, t2=t2, t1=t1, alpha=alpha,
        default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
    )

    chunk_span_fp32 = eval_chunks_fast(fp32_model, body_te, pad_id, cpu_dev, span_threshold=best_thr, lexicon=lexicon)
    chunk_span_int8 = eval_chunks_fast(int8_model, body_te, pad_id, cpu_dev, span_threshold=best_thr, lexicon=lexicon)

    te_cache = collect_body_neural_cache(int8_pred, body_te_raw, min_score_for_cache=best_thr, max_spans=28)
    e2e_neural_int8 = eval_from_body_cache(te_cache, span_threshold=best_thr, merge_dictionary_rules=False)
    e2e_hybrid_int8 = eval_from_body_cache(te_cache, span_threshold=best_thr, merge_dictionary_rules=True)

    lat_t0 = time.time()
    for ex in body_te_raw[:50]:
        int8_pred.predict(ex.get('title'), ex['body'], ex.get('company_name'), merge_dictionary_rules=True)
    lat_ms = (time.time() - lat_t0) * 1000.0 / max(1, len(body_te_raw[:50]))

    report = {
        'model_sizes_mb': {
            'fp32_mb': round(fp32_path.stat().st_size / 1e6, 2),
            'int8_qnnpack_mb': round(int8_path.stat().st_size / 1e6, 2),
        },
        'calibration': calib_cfg,
        'lockbox_test': {
            'role_fp32': role_fp32_metrics,
            'role_int8_qnnpack': role_int8_metrics,
            'role_blind_title_body_only_int8': role_blind_metrics,
            'oot_eval_int8': oot_eval_int8,
            'chunk_span_fp32': chunk_span_fp32,
            'chunk_span_int8_qnnpack': chunk_span_int8,
            'e2e_full_body_neural_int8': e2e_neural_int8,
            'e2e_full_body_hybrid_int8': e2e_hybrid_int8,
        },
        'cpu_end_to_end_latency_ms_per_job': round(lat_ms, 2),
        'total_wall_seconds': round(time.time() - t0, 1),
    }
    (CKPT_DIR / 'metrics_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== FINAL V4 LOCKBOX REPORT ===', flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run_training()
