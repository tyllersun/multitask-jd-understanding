"""V8 Unified Model Training:
- Expanded job-role-v4 (16 L1 / 81 L2 + 24 OOT protos)
- Clean 17-class Skill Extraction (programming_language / natural_language split + non-tech domains + Chinese 104 augmentation)
- Leakage-free Company-Grouped Datasets (roles_v8.jsonl, bodies_v8.jsonl)
- Multi-task Gradient Conflict Monitoring & PCGrad on shared encoder parameters
- Apple Silicon MPS FP32 length-bucketed micro-batching (safe <4.5GB RAM on 16GB Mac) + CUDA / TPU XLA support.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from infer import DEFAULT_TAXONOMY_CSV, _trim_raw_span
from model import SKILL_ASSERTIONS, build_sibling_mask, load_taxonomy_vocab, oot_orthogonality_loss
from model_v7 import banded_pu_global_pointer_loss
from model_v8 import XDataUnifiedModelV8, warm_start_v8_from_v7
from raw_chunker import (
    LZONE_NEGATED,
    MAX_SPAN_WIDTH_V7,
    MAX_WINDOW_TOKENS_V7,
    MAX_WINDOWS_V7,
    NUM_LATENT_ZONES,
    build_silver_role_supervision,
    build_training_body_supervision,
    pack_raw_jobs_batch,
)
from train_mac import BACKBONE, CKPT_DIR, DATA_DIR, eval_oot_rejection, eval_roles_metrics, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6, OnlineSphericalEMeansOOT, _harmonic
from train_v7 import (
    CONFUSION_ROLES,
    _autocast_ctx,
    _split_mps_microbatches,
    collate_body_v7_batch,
    collate_lexicon_v7_batch,
    collate_role_v7_batch,
    extract_oot_z_v7,
    get_v7_device,
    make_v7_bucketed_batches,
    predict_role_v7_logits,
    static_bidirectional_oot_margin_loss,
    static_hard_confusion_margin_loss,
    static_sibling_margin_loss,
)
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8, SKILL_CAT_V8_TO_IDX
from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

ROLES_V8_PATH = DATA_DIR / 'roles_v8.jsonl'
BODIES_V8_PATH = DATA_DIR / 'bodies_v8.jsonl'
LEXICON_V8_PATH = DATA_DIR / 'approved_skill_lexicon_v8.json'
V3_TAX_CSV_PATH = DATA_DIR / 'job_role_taxonomy_v3.csv'
V4_TAX_JSON_PATH = DATA_DIR / 'job-role-taxonomy-v4.json'
V4_TAX_CSV_PATH = DATA_DIR / 'job_role_taxonomy_v4.csv'


def prepare_lexicon_v8_items(lexicon: dict, tokenizer) -> list[dict]:
    items = []
    pos_lex = lexicon.get('positive_skills') or {}
    for term, meta in pos_lex.items():
        cat = meta.get('skill_category') or 'other'
        if cat not in SKILL_CAT_V8_TO_IDX:
            continue
        enc = tokenizer(f'query: {term}', truncation=True, max_length=24, return_offsets_mapping=True)
        ids = enc['input_ids']
        offs = enc['offset_mapping']
        toks = [i for i, (s, e) in enumerate(offs) if e > s and s >= 7]
        if not toks:
            continue
        items.append({
            'ids': ids,
            'length': len(ids),
            's_tok': toks[0],
            'e_tok': toks[-1],
            'cat_idx': SKILL_CAT_V8_TO_IDX[cat],
        })
    return items


def prepare_body_v8_items(
    body_rows: list[dict],
    tokenizer,
    *,
    splits_keep: tuple[str, ...] = ('train', 'val'),
) -> dict[str, list[dict]]:
    """Pack full raw job descriptions into multi-window 17-class skill items with PU-lexicon & silver zone supervision."""
    import raw_chunker as rc
    # Temporarily point raw_chunker's SKILL_CAT_TO_IDX to V8 17-class map
    orig_c2i = rc.SKILL_CAT_TO_IDX
    rc.SKILL_CAT_TO_IDX = SKILL_CAT_V8_TO_IDX
    try:
        _, lex_matcher = body_rules.dictionary()
        kept_rows = [r for r in body_rows if r.get('split') in splits_keep]
        packed_all = pack_raw_jobs_batch(
            kept_rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7,
        )
        by_split: dict[str, list[dict]] = {sp: [] for sp in splits_keep}
        t0 = time.time()
        for idx, (r, packed) in enumerate(zip(kept_rows, packed_all)):
            split = r['split']
            raw_body = r.get('body') or ''
            sup_wins = build_training_body_supervision(
                r.get('title'), raw_body, r.get('skills') or (), packed['windows'], lex_matcher,
                max_width=MAX_SPAN_WIDTH_V7,
            )
            max_l = max((w['length'] for w in sup_wins), default=1)
            is_eval = (split != 'train')
            slim_wins = []
            has_cjk_skill = False
            cats_present = set()
            for w in sup_wins:
                for sp in w['spans']:
                    cats_present.add(sp[2])
                entry = {
                    'ids': w['ids'],
                    'is_title': w['is_title'],
                    'is_body': w['is_body'],
                    'zone_labels': w['zone_labels'],
                    'header_mask': w['header_mask'],
                    'spans': w['spans'],
                    'pu_ignores': w['pu_ignores'],
                    'length': w['length'],
                }
                if is_eval:
                    entry['raw_offsets'] = w['raw_offsets']
                slim_wins.append(entry)

            for sp in (r.get('skills') or ()):
                t = sp.get('term') or ''
                if any(ord(ch) > 127 for ch in t):
                    has_cjk_skill = True
                    break

            item = {
                'windows': slim_wins,
                'has_title': packed['has_title'],
                'num_windows': len(slim_wins),
                'max_win_len': max_l,
                'source': r.get('source') or 'unknown',
                'has_cjk_skill': has_cjk_skill,
                'cats_present': list(cats_present),
            }
            if is_eval:
                item['raw_body'] = raw_body
                item['gold_skills'] = [
                    sp for sp in (r.get('skills') or ())
                    if (sp.get('term') or '').strip() and sp.get('assertion') != 'negated'
                ]
            by_split[split].append(item)
            if (idx + 1) % 3500 == 0:
                print(f'  [PrepareBodyV8] {idx + 1}/{len(kept_rows)} ({time.time() - t0:.1f}s)', flush=True)
        return by_split
    finally:
        rc.SKILL_CAT_TO_IDX = orig_c2i


def prepare_role_v8_items(
    role_rows: list[dict],
    tokenizer,
    vocab: dict,
    new_v4_roles: set[str],
    *,
    splits_keep: tuple[str, ...] = ('train', 'val'),
) -> dict[str, list[dict]]:
    l2_map, l1_map = vocab['l2_to_idx'], vocab['l1_to_idx']
    num_l2, num_l1 = len(vocab['l2_labels']), len(vocab['l1_labels'])
    kept_rows = []
    meta_rows = []
    for r in role_rows:
        if r.get('split') not in splits_keep:
            continue
        is_oot = (r['role_id'] == 'unknown' and r['role_family'] == 'unknown')
        if not is_oot and (r['role_id'] not in l2_map or r['role_family'] not in l1_map):
            continue
        src = str(r.get('role_classification_source') or '')
        is_hard = src.startswith('decisions_v6_') or src.startswith('v4_decisions_')
        is_silver = src.endswith('_silver85')
        is_new_v4 = r['role_id'] in new_v4_roles
        kept_rows.append(r)
        meta_rows.append((r, is_oot, is_hard, is_silver, is_new_v4))

    packed_all = pack_raw_jobs_batch(
        kept_rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7,
    )
    by_split: dict[str, list[dict]] = {sp: [] for sp in splits_keep}
    t0 = time.time()
    for idx, ((r, is_oot, is_hard, is_silver, is_new_v4), packed) in enumerate(zip(meta_rows, packed_all)):
        split = r['split']
        wins_sup = build_silver_role_supervision(r.get('title'), r.get('body') or '', packed['windows'])
        slim_wins = []
        max_l = 0
        body_toks = 0
        for w in wins_sup:
            max_l = max(max_l, w['length'])
            body_toks += sum(w['is_body'])
            slim_wins.append({
                'ids': w['ids'],
                'is_title': w['is_title'],
                'is_body': w['is_body'],
                'zone_labels': w['zone_labels'],
                'header_mask': w['header_mask'],
                'length': w['length'],
            })
        by_split[split].append({
            'windows': slim_wins,
            'has_title': packed['has_title'],
            'num_windows': len(slim_wins),
            'max_win_len': max_l,
            'body_toks': body_toks,
            'y_l2': num_l2 if is_oot else l2_map[r['role_id']],
            'y_l1': num_l1 if is_oot else l1_map[r['role_family']],
            'role_id': r['role_id'],
            'is_hard': is_hard,
            'is_new_v4': is_new_v4,
            'sample_weight': 0.70 if is_silver else 1.0,
        })
        if (idx + 1) % 5000 == 0:
            print(f'  [PrepareRoleV8] {idx + 1}/{len(kept_rows)} ({time.time() - t0:.1f}s)', flush=True)
    return by_split


@torch.no_grad()
def eval_body_v8_fast(
    model: XDataUnifiedModelV8,
    items: list[dict],
    pad_id: int,
    device: torch.device,
    *,
    lexicon: dict,
    span_threshold: float = 0.0,
    max_invalid_zone_prob: float = 0.65,
    batch_size: int = 10,
    is_xla: bool = False,
) -> dict:
    model.eval()
    is_mps = (device.type == 'mps')
    eff_bs = min(batch_size, 4) if is_mps else batch_size
    excluded = set(lexicon.get('excluded_non_skills') or ())
    pos_lex = lexicon.get('positive_skills') or {}

    tp_t = fp_t = fn_t = 0
    tp_cjk = fn_cjk = tp_asc = fn_asc = 0
    asrt_hits = asrt_tot = 0
    neg_leaks = total_preds = 0
    z_gold_all, z_pred_all = [], []

    for off in range(0, len(items), eff_bs):
        batch = items[off: off + eff_bs]
        orig_n = len(batch)
        batch_pad = batch + [batch[0]] * (eff_bs - orig_n) if (is_xla and orig_n < eff_bs) else batch
        ids, attn, is_t, is_b, cm, ht, y_z, _, _, _, _, _ = collate_body_v7_batch(batch_pad, pad_id=pad_id, is_xla=is_xla, is_mps=is_mps)
        with _autocast_ctx(device, is_xla):
            h, z_l, band_sc, _, _, _, _, _, _ = model.forward_all(
                ids.to(device), attn.to(device), is_t.to(device), is_b.to(device), cm.to(device), ht.to(device),
            )
        B, K, L, W = band_sc.shape
        z_flat = z_l.float().reshape(B * K, L, NUM_LATENT_ZONES)
        h_flat = h.float().reshape(B * K, L, -1)
        zp_np = torch.softmax(z_l.float(), dim=-1).cpu().numpy()
        band_np = band_sc.float().cpu().numpy()
        yz_np = y_z.numpy()

        c_b, c_s, c_e = [], [], []
        doc_cands = [[] for _ in range(orig_n)]
        for bi in range(orig_n):
            ex = batch[bi]
            raw_body = ex['raw_body']
            for ki, win in enumerate(ex['windows']):
                wl = win['length']
                offs = win['raw_offsets']
                ib = win['is_body']
                flat_n = bi * K + ki

                yz_row = yz_np[bi, ki, :wl]
                zp_row = zp_np[bi, ki, :wl]
                m_valid_z = yz_row >= 0
                if m_valid_z.any():
                    z_gold_all.extend(yz_row[m_valid_z].tolist())
                    z_pred_all.extend(zp_row[m_valid_z].argmax(axis=-1).tolist())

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
                        if sc < span_threshold:
                            continue
                        _, re_te = offs[te]
                        if re_te <= rs_ts:
                            continue
                        p_inv = float(zp_row[ts: te + 1, :2].sum(axis=-1).max())
                        if p_inv >= max_invalid_zone_prob:
                            continue
                        rs_t, re_t = _trim_raw_span(raw_body, rs_ts, re_te)
                        if re_t <= rs_t or not (2 <= re_t - rs_t <= 80):
                            continue
                        cand.append((sc, ts, te, rs_t, re_t))
                cand.sort(key=lambda x: -x[0])
                chosen = []
                for item_c in cand[:80]:
                    _, _, _, rs_t, re_t = item_c
                    if any(not (re_t <= cs or rs_t >= ce) for _, _, _, cs, ce in chosen):
                        continue
                    chosen.append(item_c)
                    if len(chosen) >= 20:
                        break
                for sc, ts, te, rs_t, re_t in chosen:
                    doc_cands[bi].append((sc, len(c_b), flat_n, ts, te, rs_t, re_t, ki))
                    c_b.append(flat_n); c_s.append(ts); c_e.append(te)

        if c_b:
            cat_l, asrt_l = model.span_head.forward_span_details(
                h_flat, z_flat,
                torch.tensor(c_b, dtype=torch.long, device=device),
                torch.tensor(c_s, dtype=torch.long, device=device),
                torch.tensor(c_e, dtype=torch.long, device=device),
            )
            cat_idx_all = cat_l.argmax(dim=-1).cpu().numpy()
            asrt_idx_all = asrt_l.argmax(dim=-1).cpu().numpy()
        else:
            cat_idx_all = np.zeros((0,), dtype=np.int64)
            asrt_idx_all = np.zeros((0,), dtype=np.int64)

        for bi, ex in enumerate(batch):
            raw_body = ex['raw_body']
            gold_map = {sp['term'].strip().lower(): sp for sp in ex['gold_skills']}
            pred_map = {}
            for _, g_pos, _, ts, te, rs_t, re_t, ki in doc_cands[bi]:
                term = raw_body[rs_t:re_t]
                nt = normalize(term)
                if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                total_preds += 1
                if yz_np[bi, ki, ts] == LZONE_NEGATED or yz_np[bi, ki, te] == LZONE_NEGATED:
                    neg_leaks += 1
                asrt = SKILL_ASSERTIONS[int(asrt_idx_all[g_pos])]
                if nt not in pred_map:
                    cat = SKILL_CATEGORIES_V8[int(cat_idx_all[g_pos])]
                    if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CAT_V8_TO_IDX:
                        cat = pos_lex[nt]['skill_category']
                    pred_map[nt] = (cat, asrt)

            g_set = set(gold_map.keys())
            p_set = set(pred_map.keys())
            tp_t += len(g_set & p_set)
            fp_t += len(p_set - g_set)
            fn_t += len(g_set - p_set)
            for k in g_set:
                is_asc = all(ord(ch) < 128 for ch in k)
                if k in p_set:
                    asrt_tot += 1
                    if pred_map[k][1] == (gold_map[k].get('assertion') or 'mentioned'):
                        asrt_hits += 1
                    if is_asc:
                        tp_asc += 1
                    else:
                        tp_cjk += 1
                else:
                    if is_asc:
                        fn_asc += 1
                    else:
                        fn_cjk += 1
        if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
            torch.mps.empty_cache()

    if is_mps:
        torch.mps.empty_cache()
    p = tp_t / max(1, tp_t + fp_t)
    r = tp_t / max(1, tp_t + fn_t)
    f1 = 2.0 * p * r / max(1e-9, p + r)
    z_mf1 = float(f1_score(z_gold_all, z_pred_all, average='macro', zero_division=0)) if z_gold_all else 0.0
    return {
        'term_p': round(p, 4),
        'term_r': round(r, 4),
        'term_f1': round(f1, 4),
        'cjk_r': round(tp_cjk / max(1, tp_cjk + fn_cjk), 4),
        'ascii_r': round(tp_asc / max(1, tp_asc + fn_asc), 4),
        'matched_assert_acc': round(asrt_hits / max(1, asrt_tot), 4),
        'zone_macro_f1': round(z_mf1, 4),
        'negated_leak_rate': round(neg_leaks / max(1, total_preds), 5),
    }


def _apply_pcgrad(enc_params: list[torch.nn.Parameter], g_skill: list[torch.Tensor | None]) -> tuple[float, bool]:
    """Compute cos(g_role, g_skill) on shared encoder params and apply symmetric PCGrad if conflicting (<0)."""
    dot = 0.0
    n_s = 0.0
    n_r = 0.0
    for p, gs in zip(enc_params, g_skill):
        if gs is None or p.grad is None:
            continue
        gr = p.grad.detach()
        dot += float((gs * gr).sum().item())
        n_s += float((gs * gs).sum().item())
        n_r += float((gr * gr).sum().item())

    denom = math.sqrt(max(1e-12, n_s * n_r))
    cos_val = dot / denom if denom > 1e-9 else 0.0
    conflicted = dot < 0.0

    # Combine g_skill + g_role (with PCGrad projection if dot < 0)
    coeff_s_on_r = (dot / max(1e-12, n_r)) if conflicted else 0.0
    coeff_r_on_s = (dot / max(1e-12, n_s)) if conflicted else 0.0
    for p, gs in zip(enc_params, g_skill):
        if gs is None and p.grad is None:
            continue
        if gs is None:
            continue
        if p.grad is None:
            p.grad = gs.clone()
            continue
        gr = p.grad
        if conflicted:
            # PCGrad: (gs - (dot/||gr||^2)*gr) + (gr - (dot/||gs||^2)*gs)
            p.grad = (gs - coeff_s_on_r * gr) + (gr - coeff_r_on_s * gs)
        else:
            p.grad = gr + gs
    return cos_val, conflicted


def run_v8_training(
    *,
    total_steps: int = 1800,
    eval_every: int = 450,
    mps_max_windows: int = 8,
    use_pcgrad: bool = True,
    skip_init_eval: bool = False,
    no_save: bool = False,
):
    device, xm = get_v7_device()
    is_xla = xm is not None
    is_mps = (device.type == 'mps')
    rng = random.Random(2028)
    torch.manual_seed(2028)
    np.random.seed(2028)

    v7_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH if V3_TAX_CSV_PATH.exists() else DEFAULT_TAXONOMY_CSV)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    v8_tax_data = json.loads(V4_TAX_JSON_PATH.read_text(encoding='utf-8'))
    new_v4_roles = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])

    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))
    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    t0 = time.time()
    role_rows = load_jsonl(ROLES_V8_PATH)
    body_rows = load_jsonl(BODIES_V8_PATH)

    print(f'[TrainV8] Preparing company-grouped V8 datasets (L1={len(v8_vocab["l1_labels"])}, L2={len(v8_vocab["l2_labels"])}, skill_cats={len(SKILL_CATEGORIES_V8)}, device={device}, pcgrad={use_pcgrad})...', flush=True)
    role_splits = prepare_role_v8_items(role_rows, tokenizer, v8_vocab, new_v4_roles, splits_keep=('train', 'val'))
    body_splits = prepare_body_v8_items(body_rows, tokenizer, splits_keep=('train', 'val'))
    lex_items = prepare_lexicon_v8_items(lexicon, tokenizer)

    role_tr, role_va = role_splits['train'], role_splits['val']
    role_va_new = [x for x in role_va if x['is_new_v4']]
    role_va_long = [x for x in role_va if x['num_windows'] >= 2]
    body_tr, body_va = body_splits['train'], body_splits['val']
    del role_rows, body_rows
    gc.collect()

    num_l2_tax = len(v8_vocab['l2_labels'])
    num_l1_tax = len(v8_vocab['l1_labels'])
    c2 = Counter(x['y_l2'] for x in role_tr)
    c1 = Counter(x['y_l1'] for x in role_tr)
    role_counts_arr = np.array([c2.get(i, 0) for i in range(num_l2_tax + 1)], dtype=np.float32)
    n1_all = np.array([c1.get(i, 0) for i in range(num_l1_tax + 1)], dtype=np.float32)
    log_prior_l2 = torch.tensor(np.log(np.maximum(role_counts_arr, 1.0) / max(1.0, role_counts_arr.sum())), dtype=torch.float32, device=device)
    log_prior_l1 = torch.tensor(np.log(np.maximum(n1_all, 1.0) / max(1.0, n1_all.sum())), dtype=torch.float32, device=device)

    c_cat = Counter(sp[2] for x in body_tr for w in x['windows'] for sp in w['spans'])
    arr_cat = np.array([max(1, c_cat.get(i, 0)) for i in range(len(SKILL_CATEGORIES_V8))], dtype=np.float32)
    log_prior_cat = torch.tensor(np.log(arr_cat / arr_cat.sum()), dtype=torch.float32, device=device)
    c_asrt = Counter(sp[3] for x in body_tr for w in x['windows'] for sp in w['spans'])
    arr_asrt = np.array([max(1, c_asrt.get(i, 0)) for i in range(len(SKILL_ASSERTIONS))], dtype=np.float32)
    log_prior_asrt = torch.tensor(np.log(arr_asrt / arr_asrt.sum()), dtype=torch.float32, device=device)

    tail_indices = sorted(range(num_l2_tax), key=lambda i: role_counts_arr[i])[:18]
    sibling_mask = build_sibling_mask(v8_vocab['parent_l1_idx'], device=device)

    print(
        f'[TrainV8] Prepared in {time.time() - t0:.1f}s | Roles(tr={len(role_tr)}, va={len(role_va)}, '
        f'va_new18={len(role_va_new)}, va_long={len(role_va_long)}) | '
        f'Bodies(tr={len(body_tr)}, va={len(body_va)}, lex={len(lex_items)})',
        flush=True,
    )

    model = XDataUnifiedModelV8(
        BACKBONE,
        num_l2=num_l2_tax,
        num_l1=num_l1_tax,
        num_oot_protos=NUM_OOT_PROTOS_V6,
        num_skill_cats=len(SKILL_CATEGORIES_V8),
    )
    warm_v7 = CKPT_DIR / 'xdata_unified_fp32_v7.pt'
    warm_v6 = CKPT_DIR / 'xdata_unified_fp32_v6.pt'
    warm_src = warm_v7 if warm_v7.exists() else warm_v6
    prev_sd = torch.load(warm_src, map_location='cpu', weights_only=True)
    loaded_k, total_k = warm_start_v8_from_v7(model, prev_sd, v7_vocab, v8_vocab, v8_tax_data, tokenizer)
    del prev_sd
    model.to(device)
    print(f'[TrainV8] Warm-started {loaded_k}/{total_k} tensors from {warm_src.name} (+ semantic-init 18 new roles) on {device}', flush=True)

    p2_anchor = F.normalize(model.role_head.w_l2.detach().clone(), dim=-1).to(device)
    # Only anchor the 63 existing roles; let the 18 brand-new roles adapt freely!
    old_l2_set = set(v7_vocab['l2_labels'])
    anchor_weights = torch.tensor(
        [0.025 / math.sqrt(role_counts_arr[i] + 1.0) if v8_vocab['l2_labels'][i] in old_l2_set else 0.0 for i in range(num_l2_tax)],
        dtype=torch.float32,
        device=device,
    )

    oot_tr_items = [x for x in role_tr if x['y_l2'] == num_l2_tax]
    z_oot = extract_oot_z_v7(model, oot_tr_items, pad_id=pad_id, device=device, batch_size=20, is_xla=is_xla)
    init_w_oot = F.normalize(model.role_head.w_oot.detach().cpu().float(), dim=-1).numpy()
    emeans_tracker = OnlineSphericalEMeansOOT(init_w_oot, z_oot, seed=2028)

    # Balanced role sampling: boost 18 new v4 roles, long docs, hard decision samples, and tail classes
    role_probs = []
    for x in role_tr:
        mult = 1.8 if x['is_hard'] else 1.0
        if x['is_new_v4']:
            mult *= 1.6
        if x['num_windows'] >= 2:
            mult *= 1.35
        if x['role_id'] in CONFUSION_ROLES:
            mult *= 1.25
        role_probs.append(mult * float(x['sample_weight']) / math.sqrt(max(1.0, role_counts_arr[x['y_l2']])))
    role_sample_probs = np.array(role_probs, dtype=np.float64)
    role_sample_probs /= role_sample_probs.sum()

    # Balanced body sampling: explicitly boost Chinese/104 docs + rare skill categories to eliminate recall bias!
    rare_cats = {i for i, cnt in enumerate(arr_cat) if cnt < np.median(arr_cat)}
    body_probs = []
    for x in body_tr:
        m = 1.35 if x['num_windows'] >= 2 else 1.0
        if x['has_cjk_skill'] or x['source'] in ('104', 'taiwanjobs', 'yourator'):
            m *= 1.45
        if any(c in rare_cats for c in x['cats_present']):
            m *= 1.30
        if not any(w['spans'] for w in x['windows']):
            m *= 0.45
        body_probs.append(m)
    body_sample_probs = np.array(body_probs, dtype=np.float64)
    body_sample_probs /= body_sample_probs.sum()

    zone_class_weights = torch.tensor([1.0, 2.2, 1.1, 1.1, 1.4], dtype=torch.float32, device=device)

    TOTAL_STEPS = int(total_steps)
    BATCH_BODY_DOCS = 10
    BATCH_ROLE_DOCS = 20
    log_every = 50 if is_mps else 150
    eval_steps = set(range(eval_every, TOTAL_STEPS + 1, eval_every)) | {TOTAL_STEPS} if eval_every > 0 else set()

    model.encoder.embeddings.word_embeddings.requires_grad_(False)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = (
        list(model.cross_chunk.parameters())
        + list(model.zone_head.parameters())
        + list(model.span_head.parameters())
        + list(model.role_head.parameters())
    )

    optimizer = torch.optim.AdamW([
        {'params': enc_params, 'lr': 1.8e-5, 'weight_decay': 0.01},
        {'params': head_params, 'lr': 1.2e-4, 'weight_decay': 0.01},
    ])
    warmup = 100
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, TOTAL_STEPS - warmup)))),
    )

    def _eval_and_score(tag: str) -> float:
        va_l2, va_l1, va_y2, va_y1 = predict_role_v7_logits(model, role_va, pad_id, device, batch_size=20, is_xla=is_xla)
        r_m = eval_roles_metrics(va_l2, va_l1, va_y2, va_y1, v8_vocab, tail_indices=tail_indices)
        oot_m = eval_oot_rejection(va_l2, va_l1, va_y2, v8_vocab)

        new_acc = 0.0
        if role_va_new:
            nl2, nl1, ny2, ny1 = predict_role_v7_logits(model, role_va_new, pad_id, device, batch_size=20, is_xla=is_xla)
            new_acc = eval_roles_metrics(nl2, nl1, ny2, ny1, v8_vocab)['l2_acc']

        long_acc = 0.0
        if role_va_long:
            ll2, ll1, ly2, ly1 = predict_role_v7_logits(model, role_va_long, pad_id, device, batch_size=20, is_xla=is_xla)
            long_acc = eval_roles_metrics(ll2, ll1, ly2, ly1, v8_vocab)['l2_acc']

        sp_m = eval_body_v8_fast(model, body_va[:280], pad_id, device, lexicon=lexicon, span_threshold=0.0, batch_size=10, is_xla=is_xla)
        oot_f1 = _harmonic(oot_m['oot_rejection_recall'], oot_m['in_taxonomy_retention'])
        combo = (
            0.23 * r_m['l2_acc']
            + 0.14 * new_acc
            + 0.11 * long_acc
            + 0.16 * oot_f1
            + 0.21 * sp_m['term_f1']
            + 0.07 * sp_m['cjk_r']
            + 0.08 * sp_m['matched_assert_acc']
        )
        print(
            f'[{tag}] unseen_co_val(L2={r_m["l2_acc"]:.4f}, new18L2={new_acc:.4f}, longL2={long_acc:.4f}, '
            f'ootRec={oot_m["oot_rejection_recall"]:.4f}, inRet={oot_m["in_taxonomy_retention"]:.4f}) '
            f'| body(P={sp_m["term_p"]:.4f}, R={sp_m["term_r"]:.4f}, F1={sp_m["term_f1"]:.4f}, '
            f'cjkR={sp_m["cjk_r"]:.4f}, ascR={sp_m["ascii_r"]:.4f}, asrt={sp_m["matched_assert_acc"]:.4f}, negLeak={sp_m["negated_leak_rate"]:.4f}) '
            f'| combo={combo:.4f}',
            flush=True,
        )
        return combo

    base_score = -1.0 if skip_init_eval else _eval_and_score('Baseline v8 init (Step 0)')
    best_score = -1.0
    v8_fp32_path = CKPT_DIR / 'xdata_unified_fp32_v8.pt'
    v8_slim_path = CKPT_DIR / 'xdata_unified_v8_trainable.pt'

    if not no_save:
        init_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
        torch.save(init_state, v8_fp32_path)
        torch.save({k: v for k, v in init_state.items() if k != 'encoder.embeddings.word_embeddings.weight'}, v8_slim_path)
        del init_state

    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    body_step_batches: list[list[int]] = []
    role_step_batches: list[list[int]] = []
    while len(body_step_batches) < TOTAL_STEPS:
        b_draw = np.random.choice(len(body_tr), size=300 * BATCH_BODY_DOCS, replace=True, p=body_sample_probs).tolist()
        body_step_batches.extend(make_v7_bucketed_batches(b_draw, body_tr, BATCH_BODY_DOCS, rng))
    while len(role_step_batches) < TOTAL_STEPS:
        r_draw = np.random.choice(len(role_tr), size=300 * BATCH_ROLE_DOCS, replace=True, p=role_sample_probs).tolist()
        role_step_batches.extend(make_v7_bucketed_batches(r_draw, role_tr, BATCH_ROLE_DOCS, rng))

    running_s, running_r, running_cos = [], [], []
    conflict_steps = 0
    step_t0 = time.time()

    for step_i in range(1, TOTAL_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # 1. Body / Skill Task
        b_items = [body_tr[i] for i in body_step_batches[step_i - 1]]
        b_micros = _split_mps_microbatches(b_items, device=device, max_windows=mps_max_windows)
        step_loss_s = 0.0
        for mb_i, mb_items in enumerate(b_micros):
            frac = float(len(mb_items)) / float(len(b_items))
            (
                b_ids, b_attn, _, b_body_m, b_cm, _,
                y_z, y_bio, y_span, pu_ign, noise_neg, span_t,
            ) = collate_body_v7_batch(mb_items, pad_id=pad_id, header_dropout_p=0.50, rng=rng, is_xla=is_xla, is_mps=is_mps)
            sb_idx, ss_idx, se_idx, y_cat, y_asrt, real_span_count = span_t

            b_ids_d, b_attn_d, b_cm_d, b_body_d = b_ids.to(device), b_attn.to(device), b_cm.to(device), b_body_m.to(device)
            with _autocast_ctx(device, is_xla):
                h_b, z_b = model.encode_windows(b_ids_d, b_attn_d, b_cm_d)
            B_b, K_b, L_b, _ = h_b.shape
            h_b_flat = h_b.float().reshape(B_b * K_b, L_b, -1)
            z_b_flat = z_b.float().reshape(B_b * K_b, L_b, NUM_LATENT_ZONES)
            attn_b_flat = (b_attn_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)
            body_b_flat = (b_body_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)

            band_scores, bio_logits, valid_band = model.span_head.forward_proposal(h_b_flat, attn_b_flat, body_b_flat, z_b_flat)
            loss_band = 1.35 * banded_pu_global_pointer_loss(
                y_span.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                band_scores,
                valid_band,
                pu_ign.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                noise_neg.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                pos_margin=0.40,
            )
            loss_bio = 0.5 * F.cross_entropy(bio_logits.float().reshape(-1, 3), y_bio.to(device).reshape(-1), ignore_index=-100)
            loss_zone_b = 0.70 * F.cross_entropy(
                z_b_flat.reshape(-1, NUM_LATENT_ZONES),
                y_z.to(device).reshape(-1),
                weight=zone_class_weights,
                ignore_index=-100,
            )
            loss_span = loss_band + loss_bio + loss_zone_b

            if real_span_count > 0:
                cat_l, asrt_l = model.span_head.forward_span_details(
                    h_b_flat, z_b_flat, sb_idx.to(device), ss_idx.to(device), se_idx.to(device),
                )
                loss_span = (
                    loss_span
                    + F.cross_entropy(cat_l.float() + 0.30 * log_prior_cat, y_cat.to(device), ignore_index=-100, label_smoothing=0.04)
                    + 1.40 * F.cross_entropy(asrt_l.float(), y_asrt.to(device), ignore_index=-100, label_smoothing=0.02)
                )

            lex_loss = None
            if lex_items and step_i % 2 == 1 and mb_i == len(b_micros) - 1:
                l_sample = rng.sample(lex_items, k=min(48, len(lex_items)))
                l_ids, l_mask, lb, ls, le, ly = collate_lexicon_v7_batch(l_sample, pad_id=pad_id, is_xla=is_xla, is_mps=is_mps)
                with _autocast_ctx(device, is_xla):
                    h_lex = model.encoder(input_ids=l_ids.to(device), attention_mask=l_mask.to(device)).last_hidden_state
                h_lex_f = h_lex.float()
                z_lex = model.zone_head(h_lex_f).float()
                lex_cat_l, _ = model.span_head.forward_span_details(h_lex_f, z_lex, lb.to(device), ls.to(device), le.to(device))
                lex_loss = 0.25 * F.cross_entropy(lex_cat_l.float() + 0.35 * log_prior_cat, ly.to(device), label_smoothing=0.05)

            mb_total_s = frac * loss_span + (lex_loss if lex_loss is not None else 0.0)
            scaler.scale(0.90 * mb_total_s).backward()
            step_loss_s += float(mb_total_s.item())
            del h_b, z_b, h_b_flat, z_b_flat, band_scores, bio_logits
            if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
                torch.mps.empty_cache()

        running_s.append(step_loss_s)

        # Save shared encoder skill gradients for PCGrad conflict check before role backward
        g_skill_enc = None
        if use_pcgrad and not is_xla:
            g_skill_enc = [p.grad.detach().clone() if p.grad is not None else None for p in enc_params]
            for p in enc_params:
                p.grad = None

        # 2. Role Task (81 L2 / 16 L1 + 24 OOT)
        r_items = [role_tr[i] for i in role_step_batches[step_i - 1]]
        r_micros = _split_mps_microbatches(r_items, device=device, max_windows=mps_max_windows)
        step_loss_r = 0.0
        z_oot_chunks = []
        for mb_items in r_micros:
            frac = float(len(mb_items)) / float(len(r_items))
            r_ids, r_attn, r_it, r_cm, r_ht, r_yz, y2, y1 = collate_role_v7_batch(
                mb_items, pad_id=pad_id, title_dropout_p=0.25, header_dropout_p=0.50, rng=rng, is_xla=is_xla, is_mps=is_mps,
            )
            sample_w = torch.tensor([float(it['sample_weight']) for it in mb_items], dtype=torch.float32, device=device)
            r_ids_d, r_attn_d, r_it_d, r_cm_d, r_ht_d = r_ids.to(device), r_attn.to(device), r_it.to(device), r_cm.to(device), r_ht.to(device)
            y2_dev, y1_dev = y2.to(device), y1.to(device)

            with _autocast_ctx(device, is_xla):
                h_r, z_r = model.encode_windows(r_ids_d, r_attn_d, r_cm_d)
            h_r_f, z_r_f = h_r.float(), z_r.float()
            l2_l, l1_l, cos_l2, z_doc = model.role_head(h_r_f, r_attn_d, r_it_d, r_cm_d, r_ht_d, z_r_f)

            scale_l2 = model.role_head.log_scale_l2.float().exp().clamp(max=64.0)
            cos_oot_max = l2_l[:, num_l2_tax] / scale_l2

            ce_l2_per = F.cross_entropy(l2_l + 0.40 * log_prior_l2, y2_dev, reduction='none', label_smoothing=0.04)
            ce_l1_per = F.cross_entropy(l1_l + 0.25 * log_prior_l1, y1_dev, reduction='none', label_smoothing=0.02)
            ce_loss = (ce_l2_per * sample_w).mean() + 0.5 * (ce_l1_per * sample_w).mean()

            loss_zone_r = 0.30 * F.cross_entropy(
                z_r_f.reshape(-1, NUM_LATENT_ZONES),
                r_yz.to(device).reshape(-1),
                weight=zone_class_weights,
                ignore_index=-100,
            )
            w2_norm = F.normalize(model.role_head.w_l2.float(), dim=-1)
            loss_role = (
                ce_loss
                + loss_zone_r
                + 0.35 * static_sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
                + 0.50 * static_hard_confusion_margin_loss(cos_l2, y2_dev, num_l2_tax, margin=0.20)
                + 0.55 * static_bidirectional_oot_margin_loss(cos_l2, cos_oot_max, y2_dev, sample_w, num_l2_tax, oot_margin=0.16, pos_margin=0.16)
                + (anchor_weights * (w2_norm - p2_anchor).pow(2).sum(dim=-1)).sum()
                + 0.08 * oot_orthogonality_loss(model.role_head.w_oot)
            )

            mb_total_r = frac * loss_role
            scaler.scale(mb_total_r).backward()
            step_loss_r += float(mb_total_r.item())
            with torch.no_grad():
                oot_b_mask = y2_dev == num_l2_tax
                if oot_b_mask.any():
                    z_oot_chunks.append(z_doc.detach()[oot_b_mask])
            del h_r, z_r, h_r_f, z_r_f, l2_l, l1_l, cos_l2, z_doc
            if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
                torch.mps.empty_cache()

        running_r.append(step_loss_r)

        if g_skill_enc is not None:
            cos_val, conflicted = _apply_pcgrad(enc_params, g_skill_enc)
            running_cos.append(cos_val)
            if conflicted:
                conflict_steps += 1
            del g_skill_enc

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            scheduler.step()

        with torch.no_grad():
            z_oot_b = torch.cat(z_oot_chunks, dim=0) if z_oot_chunks else torch.empty((0, model.role_head.hidden_size), device=device, dtype=torch.float32)
            emeans_tracker.update_and_revive(model.role_head.w_oot, z_oot_b, step_i, TOTAL_STEPS)

        if is_mps and step_i % 25 == 0:
            torch.mps.empty_cache()

        if step_i % log_every == 0 or step_i == TOTAL_STEPS:
            elapsed = time.time() - step_t0
            eta_min = (elapsed / step_i) * max(0, TOTAL_STEPS - step_i) / 60.0
            active_oot = int((emeans_tracker.N >= 0.18 * float(emeans_tracker.N.mean())).sum())
            cos_str = f' gcos={np.mean(running_cos[-50:]):+.3f}({conflict_steps/step_i:.0%}pcg)' if running_cos else ''
            mem_str = f' drv={torch.mps.driver_allocated_memory() / (1024 ** 2):.0f}MB' if is_mps else ''
            print(
                f'  step {step_i}/{TOTAL_STEPS} ({elapsed:.1f}s, {elapsed / step_i:.2f}s/it, ETA {eta_min:.1f}m{mem_str}) | '
                f'loss_s={np.mean(running_s[-50:]):.3f} loss_r={np.mean(running_r[-50:]):.3f}{cos_str} | '
                f'emeans={active_oot}/{NUM_OOT_PROTOS_V6} rev={emeans_tracker.revivals}',
                flush=True,
            )

        if step_i in eval_steps:
            combo = _eval_and_score(f'Eval step {step_i}')
            if not no_save and (combo >= best_score or not v8_fp32_path.exists()):
                best_score = combo
                state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
                torch.save(state, v8_fp32_path)
                torch.save({k: v for k, v in state.items() if k != 'encoder.embeddings.word_embeddings.weight'}, v8_slim_path)
                del state
                print(f'  -> Saved improved v8 checkpoint ({v8_fp32_path.name}, combo={combo:.4f}, base={base_score:.4f})', flush=True)

    del optimizer, scheduler
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif is_mps:
        torch.mps.empty_cache()
    print(f'[TrainV8] COMPLETE in {time.time() - t0:.1f}s | best_combo={best_score:.4f} | pcgrad_conflicts={conflict_steps}/{TOTAL_STEPS} -> {v8_fp32_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train V8 Unified Model (81 roles, 17 skill cats, PCGrad, MPS-optimized)')
    parser.add_argument('--steps', type=int, default=1800)
    parser.add_argument('--eval-every', type=int, default=450)
    parser.add_argument('--mps-max-windows', type=int, default=8)
    parser.add_argument('--no-pcgrad', action='store_true')
    parser.add_argument('--skip-init-eval', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()
    run_v8_training(
        total_steps=args.steps,
        eval_every=args.eval_every,
        mps_max_windows=args.mps_max_windows,
        use_pcgrad=not args.no_pcgrad,
        skip_init_eval=args.skip_init_eval,
        no_save=args.no_save,
    )


if __name__ == '__main__':
    main()
