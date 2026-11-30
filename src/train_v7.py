"""v7 Unified Model Training: Full-Text Multi-Window (4x384), Cross-Chunk Fusion, Learned Zone Salience & PU Banded Pointer."""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import gc
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from infer import DEFAULT_LEXICON_JSON, DEFAULT_TAXONOMY_CSV, decode_hierarchical_role
from model import (
    SKILL_ASSERTIONS,
    SKILL_CATEGORIES,
    build_sibling_mask,
    load_taxonomy_vocab,
    oot_orthogonality_loss,
)
from model_v7 import (
    XDataUnifiedModelV7,
    banded_pu_global_pointer_loss,
    warm_start_v7_from_v6,
)
from raw_chunker import (
    LZONE_NEGATED,
    LZONE_NOISE,
    MAX_SPAN_WIDTH_V7,
    MAX_WINDOW_TOKENS_V7,
    MAX_WINDOWS_V7,
    NUM_LATENT_ZONES,
    build_silver_role_supervision,
    build_training_body_supervision,
    pack_raw_jobs_batch,
)
from train_mac import (
    BACKBONE,
    CKPT_DIR,
    DATA_DIR,
    eval_oot_rejection,
    eval_roles_metrics,
    get_device,
    load_jsonl,
)
from train_v6 import (
    NUM_OOT_PROTOS_V6,
    OnlineSphericalEMeansOOT,
    _harmonic,
)
from xdata_pipeline.cleaning import body_rules

XLA_MAX_BODY_SPANS = 128


def get_v7_device():
    if torch.cuda.is_available():
        return torch.device('cuda'), None
    try:
        import torch_xla.core.xla_model as xm
        return xm.xla_device(), xm
    except Exception:
        return get_device(), None


def _autocast_ctx(device: torch.device, is_xla: bool):
    if device.type == 'cuda':
        return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True)
    if is_xla:
        return torch.autocast(device_type='xla', dtype=torch.bfloat16, enabled=True)
    # On Apple Silicon MPS, native FP32 is faster than bf16/fp16 autocast and avoids Metal shader stalls.
    return contextlib.nullcontext()


def _mps_bucket_len(L: int) -> int:
    """Snap sequence length to fixed buckets on MPS to prevent Metal allocator fragmentation."""
    for b in (64, 128, 192, 256, 384):
        if L <= b:
            return b
    return MAX_WINDOW_TOKENS_V7


def _split_mps_microbatches(items: list[dict], *, device: torch.device, max_windows: int = 8) -> list[list[dict]]:
    """Split a batch into memory-safe microbatches on Apple Silicon MPS and bounded-VRAM CUDA GPUs (e.g. 16GB T4)."""
    if device.type not in ('mps', 'cuda') or len(items) <= 1:
        return [items]
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_max_k = 1
    for x in items:
        next_max_k = max(cur_max_k, int(x['num_windows']))
        if cur and (len(cur) + 1) * next_max_k > max_windows:
            chunks.append(cur)
            cur = [x]
            cur_max_k = int(x['num_windows'])
        else:
            cur.append(x)
            cur_max_k = next_max_k
    if cur:
        chunks.append(cur)
    return chunks


def static_sibling_margin_loss(
    cos_l2: torch.Tensor,
    y_l2: torch.Tensor,
    sibling_mask: torch.Tensor,
    *,
    margin: float = 0.18,
) -> torch.Tensor:
    num_in_tax = sibling_mask.size(0)
    y_safe = y_l2.clamp(0, num_in_tax - 1)
    valid = y_l2 < num_in_tax
    row_sibs = sibling_mask[y_safe]
    active = (valid & row_sibs.any(dim=-1)).float()
    pos_cos = cos_l2.gather(1, y_safe.unsqueeze(1)).squeeze(1)
    neg_sib = cos_l2.masked_fill(~row_sibs, -1e4).max(dim=-1).values
    losses = F.relu(margin - (pos_cos - neg_sib)) * active
    return losses.sum() / active.sum().clamp(min=1.0)


def static_hard_confusion_margin_loss(
    cos_l2: torch.Tensor,
    y_l2: torch.Tensor,
    num_in_tax: int,
    *,
    margin: float = 0.20,
) -> torch.Tensor:
    y_safe = y_l2.clamp(0, num_in_tax - 1)
    valid_f = (y_l2 < num_in_tax).float()
    pos_cos = cos_l2.gather(1, y_safe.unsqueeze(1)).squeeze(1)
    eye = F.one_hot(y_safe, num_classes=num_in_tax).bool()
    top3_neg = cos_l2.masked_fill(eye, -1e4).topk(k=min(3, num_in_tax - 1), dim=-1).values
    top1_l = F.relu(margin - (pos_cos - top3_neg[:, 0]))
    top3_l = F.relu((margin - 0.04) - (pos_cos.unsqueeze(1) - top3_neg)).mean(dim=-1)
    row_l = (0.65 * top1_l + 0.35 * top3_l) * valid_f
    return row_l.sum() / valid_f.sum().clamp(min=1.0)


def static_bidirectional_oot_margin_loss(
    cos_l2: torch.Tensor,
    cos_oot_max: torch.Tensor,
    y_l2: torch.Tensor,
    sample_w: torch.Tensor,
    num_in_tax: int,
    *,
    oot_margin: float = 0.16,
    pos_margin: float = 0.16,
) -> torch.Tensor:
    oot_f = (y_l2 == num_in_tax).float()
    pos_f = (y_l2 < num_in_tax).float()
    y_safe = y_l2.clamp(0, num_in_tax - 1)
    max_in = cos_l2.max(dim=-1).values
    l_oot = (F.relu(oot_margin - (cos_oot_max - max_in)) * sample_w * oot_f).sum() / oot_f.sum().clamp(min=1.0)
    pos_cos = cos_l2.gather(1, y_safe.unsqueeze(1)).squeeze(1)
    l_pos = (F.relu(pos_margin - (pos_cos - cos_oot_max)) * sample_w * pos_f).sum() / pos_f.sum().clamp(min=1.0)
    return l_oot + 0.6 * l_pos

CONFUSION_ROLES = {
    'food_service_worker',
    'retail_associate',
    'store_manager',
    'cook',
    'sales',
    'facilities_engineer',
    'equipment_engineer',
}


def prepare_role_v7_items(
    role_rows: list[dict],
    tokenizer,
    vocab: dict,
    *,
    splits_keep: tuple[str, ...] = ('train', 'val'),
) -> dict[str, list[dict]]:
    """Pack raw jobs into multi-window features with silver zone labels for joint training."""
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
        is_y6 = src.startswith('decisions_v6_')
        is_silver = src.endswith('_silver85')
        kept_rows.append(r)
        meta_rows.append((r, is_oot, is_y6, is_silver))

    packed_all = pack_raw_jobs_batch(
        kept_rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7,
    )
    by_split: dict[str, list[dict]] = {sp: [] for sp in splits_keep}
    t0 = time.time()
    for idx, ((r, is_oot, is_y6, is_silver), packed) in enumerate(zip(meta_rows, packed_all)):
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
            'is_y6': is_y6,
            'sample_weight': 0.65 if is_silver else 1.0,
        })
        if (idx + 1) % 4000 == 0:
            print(f'  [PrepareRoleV7] {idx + 1}/{len(kept_rows)} ({time.time() - t0:.1f}s)', flush=True)
    return by_split


def prepare_body_v7_items(
    body_rows: list[dict],
    tokenizer,
    *,
    splits_keep: tuple[str, ...] = ('train', 'val'),
) -> dict[str, list[dict]]:
    """Pack full raw job descriptions into multi-window skill items with PU-lexicon & silver zone supervision."""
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
        gold_eval = []
        for w in sup_wins:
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
                for _, _, cat_i, asrt_i, rs, re_i in w['spans']:
                    gold_eval.append((rs, re_i, SKILL_CATEGORIES[cat_i], asrt_i))
            slim_wins.append(entry)

        item = {
            'windows': slim_wins,
            'has_title': packed['has_title'],
            'num_windows': len(slim_wins),
            'max_win_len': max_l,
        }
        if is_eval:
            item['raw_body'] = raw_body
            item['gold_eval'] = gold_eval
            item['gold_skills'] = [
                sp for sp in (r.get('skills') or ())
                if (sp.get('term') or '').strip() and sp.get('assertion') != 'negated'
            ]
        by_split[split].append(item)
        if (idx + 1) % 3000 == 0:
            print(f'  [PrepareBodyV7] {idx + 1}/{len(kept_rows)} ({time.time() - t0:.1f}s)', flush=True)
    return by_split


def make_v7_bucketed_batches(
    indices: list[int],
    items: list[dict],
    batch_size: int,
    rng: random.Random,
    *,
    shuffle_order: bool = True,
) -> list[list[int]]:
    noisy = sorted(
        indices,
        key=lambda idx: items[idx]['num_windows'] * 1200 + items[idx]['max_win_len'] + rng.randint(-60, 60),
    )
    batches = [noisy[i: i + batch_size] for i in range(0, len(noisy), batch_size)]
    if shuffle_order:
        rng.shuffle(batches)
    return batches


def collate_role_v7_batch(
    items: list[dict],
    *,
    pad_id: int = 1,
    title_dropout_p: float = 0.0,
    header_dropout_p: float = 0.0,
    rng: random.Random | None = None,
    is_xla: bool = False,
    is_mps: bool = False,
):
    B = len(items)
    K = max(x['num_windows'] for x in items)
    L = max(x['max_win_len'] for x in items)
    if is_xla:
        if K == 1 and L <= 256:
            K, L = 1, 256
        else:
            K, L = MAX_WINDOWS_V7, MAX_WINDOW_TOKENS_V7
    elif is_mps:
        L = _mps_bucket_len(L)

    ids = torch.full((B, K, L), pad_id, dtype=torch.long)
    attn = torch.zeros((B, K, L), dtype=torch.long)
    is_title = torch.zeros((B, K, L), dtype=torch.long)
    chunk_mask = torch.zeros((B, K), dtype=torch.long)
    has_title = torch.zeros((B,), dtype=torch.float32)
    y_zones = torch.full((B, K, L), -100, dtype=torch.long)
    y_l2 = torch.tensor([x['y_l2'] for x in items], dtype=torch.long)
    y_l1 = torch.tensor([x['y_l1'] for x in items], dtype=torch.long)

    for b, x in enumerate(items):
        ht = x['has_title']
        drop_t = (
            title_dropout_p > 0.0
            and ht == 1
            and x['body_toks'] >= 8
            and rng is not None
            and rng.random() < title_dropout_p
        )
        if drop_t:
            ht = 0
        has_title[b] = float(ht)

        for k, w in enumerate(x['windows']):
            wl = w['length']
            chunk_mask[b, k] = 1
            w_ids = list(w['ids'])
            w_attn = [1] * wl
            w_it = [0] * wl if drop_t else list(w['is_title'])
            w_z = list(w['zone_labels'])

            if drop_t:
                for ti, t_flag in enumerate(w['is_title']):
                    if t_flag:
                        w_attn[ti] = 0
                        w_ids[ti] = pad_id

            if header_dropout_p > 0.0 and rng is not None and rng.random() < header_dropout_p:
                non_hdr = sum(1 for ti in range(wl) if w['is_body'][ti] and not w['header_mask'][ti])
                if non_hdr >= 4:
                    for ti, hm in enumerate(w['header_mask']):
                        if hm:
                            w_ids[ti] = pad_id
                            w_attn[ti] = 0
                            w_z[ti] = -100

            ids[b, k, :wl] = torch.tensor(w_ids, dtype=torch.long)
            attn[b, k, :wl] = torch.tensor(w_attn, dtype=torch.long)
            is_title[b, k, :wl] = torch.tensor(w_it, dtype=torch.long)
            y_zones[b, k, :wl] = torch.tensor(w_z, dtype=torch.long)

    return ids, attn, is_title, chunk_mask, has_title, y_zones, y_l2, y_l1


def collate_body_v7_batch(
    items: list[dict],
    *,
    pad_id: int = 1,
    header_dropout_p: float = 0.0,
    rng: random.Random | None = None,
    is_xla: bool = False,
    is_mps: bool = False,
):
    B = len(items)
    K = max(x['num_windows'] for x in items)
    L = max(x['max_win_len'] for x in items)
    if is_xla:
        if K == 1 and L <= 256:
            K, L = 1, 256
        else:
            K, L = MAX_WINDOWS_V7, MAX_WINDOW_TOKENS_V7
    elif is_mps:
        L = _mps_bucket_len(L)
    W = MAX_SPAN_WIDTH_V7

    ids = torch.full((B, K, L), pad_id, dtype=torch.long)
    attn = torch.zeros((B, K, L), dtype=torch.long)
    is_title = torch.zeros((B, K, L), dtype=torch.long)
    is_body = torch.zeros((B, K, L), dtype=torch.long)
    chunk_mask = torch.zeros((B, K), dtype=torch.long)
    has_title = torch.tensor([float(x['has_title']) for x in items], dtype=torch.float32)

    y_zones = torch.full((B, K, L), -100, dtype=torch.long)
    y_bio = torch.full((B, K, L), -100, dtype=torch.long)
    y_span = torch.zeros((B, K, L, W), dtype=torch.float32)
    pu_ignore = torch.zeros((B, K, L, W), dtype=torch.bool)
    noise_tok = torch.zeros((B, K, L), dtype=torch.bool)

    sb_idx, ss_idx, se_idx, y_cat, y_asrt = [], [], [], [], []

    for b, x in enumerate(items):
        for k, w in enumerate(x['windows']):
            wl = w['length']
            flat_n = b * K + k
            chunk_mask[b, k] = 1
            w_ids = list(w['ids'])
            w_attn = [1] * wl
            w_ib = list(w['is_body'])
            w_z = list(w['zone_labels'])

            if header_dropout_p > 0.0 and rng is not None and rng.random() < header_dropout_p:
                non_hdr = sum(1 for ti in range(wl) if w_ib[ti] and not w['header_mask'][ti])
                if non_hdr >= 4:
                    for ti, hm in enumerate(w['header_mask']):
                        if hm:
                            w_ids[ti] = pad_id
                            w_attn[ti] = 0
                            w_ib[ti] = 0
                            w_z[ti] = -100

            ids[b, k, :wl] = torch.tensor(w_ids, dtype=torch.long)
            attn[b, k, :wl] = torch.tensor(w_attn, dtype=torch.long)
            is_title[b, k, :wl] = torch.tensor(w['is_title'], dtype=torch.long)
            is_body[b, k, :wl] = torch.tensor(w_ib, dtype=torch.long)
            y_zones[b, k, :wl] = torch.tensor(w_z, dtype=torch.long)

            bio_row = [0 if w_ib[ti] else -100 for ti in range(wl)]
            for ts, wd in w['pu_ignores']:
                if ts < wl and w_ib[ts] and ts + wd < wl and w_ib[ts + wd]:
                    pu_ignore[b, k, ts, wd] = True
                    for ti in range(ts, ts + wd + 1):
                        if bio_row[ti] == 0:
                            bio_row[ti] = -100

            for ts, te, cat_i, asrt_i, _, _ in w['spans']:
                if ts >= wl or te >= wl or not (w_ib[ts] and w_ib[te]):
                    continue
                wd = te - ts
                if 0 <= wd < W:
                    y_span[b, k, ts, wd] = 1.0
                    bio_row[ts] = 1
                    for ti in range(ts + 1, te + 1):
                        if bio_row[ti] != 1:
                            bio_row[ti] = 2
                    sb_idx.append(flat_n)
                    ss_idx.append(ts)
                    se_idx.append(te)
                    y_cat.append(cat_i)
                    y_asrt.append(asrt_i)

            y_bio[b, k, :wl] = torch.tensor(bio_row, dtype=torch.long)
            for ti, zv in enumerate(w_z):
                if zv in (LZONE_NOISE, LZONE_NEGATED):
                    noise_tok[b, k, ti] = True

    pad_w = W - 1
    nt_pad = F.pad(noise_tok.float(), (0, pad_w), value=0.0) > 0.5
    nt_end_band = torch.stack([nt_pad[:, :, w: w + L] for w in range(W)], dim=-1)
    noise_neg_mask = noise_tok.unsqueeze(-1) | nt_end_band

    real_span_count = len(sb_idx)
    if is_xla:
        if len(sb_idx) > XLA_MAX_BODY_SPANS:
            sb_idx = sb_idx[:XLA_MAX_BODY_SPANS]
            ss_idx = ss_idx[:XLA_MAX_BODY_SPANS]
            se_idx = se_idx[:XLA_MAX_BODY_SPANS]
            y_cat = y_cat[:XLA_MAX_BODY_SPANS]
            y_asrt = y_asrt[:XLA_MAX_BODY_SPANS]
            real_span_count = XLA_MAX_BODY_SPANS
        elif len(sb_idx) < XLA_MAX_BODY_SPANS:
            pad_n = XLA_MAX_BODY_SPANS - len(sb_idx)
            sb_idx.extend([0] * pad_n)
            ss_idx.extend([0] * pad_n)
            se_idx.extend([0] * pad_n)
            y_cat.extend([-100] * pad_n)
            y_asrt.extend([-100] * pad_n)

    span_tensors = (
        torch.tensor(sb_idx, dtype=torch.long),
        torch.tensor(ss_idx, dtype=torch.long),
        torch.tensor(se_idx, dtype=torch.long),
        torch.tensor(y_cat, dtype=torch.long),
        torch.tensor(y_asrt, dtype=torch.long),
        real_span_count,
    )
    return (
        ids, attn, is_title, is_body, chunk_mask, has_title,
        y_zones, y_bio, y_span, pu_ignore, noise_neg_mask, span_tensors,
    )


def collate_lexicon_v7_batch(items: list[dict], *, pad_id: int = 1, is_xla: bool = False, is_mps: bool = False):
    B = len(items)
    max_l = 24 if (is_xla or is_mps) else max(x['length'] for x in items)
    ids = torch.full((B, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((B, max_l), dtype=torch.long)
    b_idx = torch.arange(B, dtype=torch.long)
    s_idx = torch.tensor([x['s_tok'] for x in items], dtype=torch.long)
    e_idx = torch.tensor([x['e_tok'] for x in items], dtype=torch.long)
    y_cat = torch.tensor([x['cat_idx'] for x in items], dtype=torch.long)
    for b, x in enumerate(items):
        ln = x['length']
        ids[b, :ln] = torch.tensor(x['ids'], dtype=torch.long)
        mask[b, :ln] = 1
    return ids, mask, b_idx, s_idx, e_idx, y_cat


@torch.no_grad()
def predict_role_v7_logits(
    model: XDataUnifiedModelV7,
    items: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 20,
    is_xla: bool = False,
):
    model.eval()
    is_mps = (device.type == 'mps')
    eff_bs = min(batch_size, 4) if is_mps else batch_size
    l2_all, l1_all, y2_all, y1_all = [], [], [], []
    for off in range(0, len(items), eff_bs):
        batch = items[off: off + eff_bs]
        orig_n = len(batch)
        batch_pad = batch + [batch[0]] * (eff_bs - orig_n) if (is_xla and orig_n < eff_bs) else batch
        ids, attn, is_t, cm, ht, _, y2, y1 = collate_role_v7_batch(batch_pad, pad_id=pad_id, is_xla=is_xla, is_mps=is_mps)
        with _autocast_ctx(device, is_xla):
            l2_l, l1_l, _, _, _ = model.forward_role(
                ids.to(device), attn.to(device), is_t.to(device), cm.to(device), ht.to(device),
            )
        l2_all.append(l2_l.float().cpu().numpy()[:orig_n])
        l1_all.append(l1_l.float().cpu().numpy()[:orig_n])
        y2_all.append(y2.numpy()[:orig_n])
        y1_all.append(y1.numpy()[:orig_n])
        if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
            torch.mps.empty_cache()
    if is_mps:
        torch.mps.empty_cache()
    return np.concatenate(l2_all), np.concatenate(l1_all), np.concatenate(y2_all), np.concatenate(y1_all)


@torch.no_grad()
def extract_oot_z_v7(
    model: XDataUnifiedModelV7,
    items: list[dict],
    pad_id: int,
    device: torch.device,
    batch_size: int = 20,
    is_xla: bool = False,
) -> np.ndarray:
    model.eval()
    is_mps = (device.type == 'mps')
    eff_bs = min(batch_size, 4) if is_mps else batch_size
    zs = []
    for off in range(0, len(items), eff_bs):
        batch = items[off: off + eff_bs]
        orig_n = len(batch)
        batch_pad = batch + [batch[0]] * (eff_bs - orig_n) if (is_xla and orig_n < eff_bs) else batch
        ids, attn, is_t, cm, ht, _, _, _ = collate_role_v7_batch(batch_pad, pad_id=pad_id, is_xla=is_xla, is_mps=is_mps)
        with _autocast_ctx(device, is_xla):
            _, _, _, z, _ = model.forward_role(
                ids.to(device), attn.to(device), is_t.to(device), cm.to(device), ht.to(device),
            )
        zs.append(z.float().cpu().numpy()[:orig_n])
        if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
            torch.mps.empty_cache()
    if is_mps:
        torch.mps.empty_cache()
    return np.concatenate(zs, axis=0)


@torch.no_grad()
def eval_body_v7_fast(
    model: XDataUnifiedModelV7,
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
    """Fast batched Pure-Neural end-to-end doc skill, assertion, zone & negated-leak eval."""
    from infer import _trim_raw_span
    from xdata_pipeline.cleaning.contracts import normalize

    model.eval()
    is_mps = (device.type == 'mps')
    eff_bs = min(batch_size, 4) if is_mps else batch_size
    excluded = set(lexicon.get('excluded_non_skills') or ())
    pos_lex = lexicon.get('positive_skills') or {}

    tp_t = fp_t = fn_t = 0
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
            if is_xla:
                cat_chunks, asrt_chunks = [], []
                for c_off in range(0, len(c_b), 256):
                    cb_c = c_b[c_off: c_off + 256]
                    cs_c = c_s[c_off: c_off + 256]
                    ce_c = c_e[c_off: c_off + 256]
                    m_len = len(cb_c)
                    if m_len < 256:
                        cb_c = cb_c + [0] * (256 - m_len)
                        cs_c = cs_c + [0] * (256 - m_len)
                        ce_c = ce_c + [0] * (256 - m_len)
                    cl, al = model.span_head.forward_span_details(
                        h_flat, z_flat,
                        torch.tensor(cb_c, dtype=torch.long, device=device),
                        torch.tensor(cs_c, dtype=torch.long, device=device),
                        torch.tensor(ce_c, dtype=torch.long, device=device),
                    )
                    cat_chunks.append(cl.argmax(dim=-1).cpu().numpy()[:m_len])
                    asrt_chunks.append(al.argmax(dim=-1).cpu().numpy()[:m_len])
                cat_idx_all = np.concatenate(cat_chunks)
                asrt_idx_all = np.concatenate(asrt_chunks)
            else:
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
                    cat = SKILL_CATEGORIES[int(cat_idx_all[g_pos])]
                    if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CATEGORIES:
                        cat = pos_lex[nt]['skill_category']
                    pred_map[nt] = (cat, asrt)

            g_set = set(gold_map.keys())
            p_set = set(pred_map.keys())
            tp_t += len(g_set & p_set)
            fp_t += len(p_set - g_set)
            fn_t += len(g_set - p_set)
            for k in (g_set & p_set):
                asrt_tot += 1
                if pred_map[k][1] == (gold_map[k].get('assertion') or 'mentioned'):
                    asrt_hits += 1

    p = tp_t / max(1, tp_t + fp_t)
    r = tp_t / max(1, tp_t + fn_t)
    f1 = 2.0 * p * r / max(1e-9, p + r)
    z_mf1 = float(f1_score(z_gold_all, z_pred_all, average='macro', zero_division=0)) if z_gold_all else 0.0
    if device.type == 'mps':
        torch.mps.empty_cache()
    return {
        'term_p': round(p, 4),
        'term_r': round(r, 4),
        'term_f1': round(f1, 4),
        'matched_assert_acc': round(asrt_hits / max(1, asrt_tot), 4),
        'zone_macro_f1': round(z_mf1, 4),
        'negated_leak_rate': round(neg_leaks / max(1, total_preds), 5),
    }


def run_v7_training(
    *,
    total_steps: int = 1800,
    eval_every: int = 450,
    mps_max_windows: int = 8,
    skip_init_eval: bool = False,
    no_save: bool = False,
):
    device, xm = get_v7_device()
    is_xla = xm is not None
    is_mps = (device.type == 'mps')
    rng = random.Random(2027)
    torch.manual_seed(2027)
    np.random.seed(2027)

    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    t0 = time.time()
    roles_v6_path = DATA_DIR / 'roles_stratified_v6.jsonl'
    role_rows = load_jsonl(roles_v6_path if roles_v6_path.exists() else DATA_DIR / 'roles_stratified.jsonl')
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')

    print(f'[TrainV7] Preparing multi-window raw role & body datasets (device={device}, xla={is_xla})...', flush=True)
    role_splits = prepare_role_v7_items(role_rows, tokenizer, vocab, splits_keep=('train', 'val'))
    body_splits = prepare_body_v7_items(body_rows, tokenizer, splits_keep=('train', 'val'))

    from train_mac import prepare_lexicon_items
    lex_items = prepare_lexicon_items(lexicon, tokenizer)

    role_tr, role_va = role_splits['train'], role_splits['val']
    role_va_yellow = [x for x in role_va if x['is_y6']]
    role_va_yellow_long = [x for x in role_va_yellow if x['num_windows'] >= 2]

    body_tr, body_va = body_splits['train'], body_splits['val']
    del role_rows, body_rows
    gc.collect()

    num_l2_tax = len(vocab['l2_labels'])
    num_l1_tax = len(vocab['l1_labels'])
    c2 = Counter(x['y_l2'] for x in role_tr)
    c1 = Counter(x['y_l1'] for x in role_tr)
    role_counts_arr = np.array([c2.get(i, 0) for i in range(num_l2_tax + 1)], dtype=np.float32)
    n1_all = np.array([c1.get(i, 0) for i in range(num_l1_tax + 1)], dtype=np.float32)
    log_prior_l2 = torch.tensor(np.log(np.maximum(role_counts_arr, 1.0) / max(1.0, role_counts_arr.sum())), dtype=torch.float32, device=device)
    log_prior_l1 = torch.tensor(np.log(np.maximum(n1_all, 1.0) / max(1.0, n1_all.sum())), dtype=torch.float32, device=device)

    c_cat = Counter(sp[2] for x in body_tr for w in x['windows'] for sp in w['spans'])
    arr_cat = np.array([max(1, c_cat.get(i, 0)) for i in range(len(SKILL_CATEGORIES))], dtype=np.float32)
    log_prior_cat = torch.tensor(np.log(arr_cat / arr_cat.sum()), dtype=torch.float32, device=device)
    c_asrt = Counter(sp[3] for x in body_tr for w in x['windows'] for sp in w['spans'])
    arr_asrt = np.array([max(1, c_asrt.get(i, 0)) for i in range(len(SKILL_ASSERTIONS))], dtype=np.float32)
    log_prior_asrt = torch.tensor(np.log(arr_asrt / arr_asrt.sum()), dtype=torch.float32, device=device)

    tail_indices = sorted(range(num_l2_tax), key=lambda i: role_counts_arr[i])[:15]
    sibling_mask = build_sibling_mask(vocab['parent_l1_idx'], device=device)

    print(
        f'[TrainV7] Prepared in {time.time() - t0:.1f}s | Roles(tr={len(role_tr)}, va={len(role_va)}, '
        f'va_yel={len(role_va_yellow)}, va_yel_long={len(role_va_yellow_long)}) | '
        f'Bodies(tr={len(body_tr)}, va={len(body_va)}, lex={len(lex_items)})',
        flush=True,
    )

    model = XDataUnifiedModelV7(BACKBONE, num_l2=num_l2_tax, num_l1=num_l1_tax, num_oot_protos=NUM_OOT_PROTOS_V6)
    warm_fp32 = CKPT_DIR / 'xdata_unified_fp32_v6.pt'
    warm_slim = CKPT_DIR / 'xdata_unified_v6_trainable.pt'
    if warm_fp32.exists():
        v6_sd = torch.load(warm_fp32, map_location='cpu', weights_only=True)
    elif warm_slim.exists():
        v6_sd = torch.load(warm_slim, map_location='cpu', weights_only=True)
    else:
        raise FileNotFoundError(f'Missing v6 warm-start checkpoint: {warm_fp32} or {warm_slim}')

    loaded_keys, total_keys = warm_start_v7_from_v6(model, v6_sd)
    del v6_sd
    model.to(device)
    hw_desc = torch.cuda.get_device_name(0) if device.type == 'cuda' else ('TPU v5e' if is_xla else device.type)
    print(f'[TrainV7] Warm-started {loaded_keys}/{total_keys} tensors from v6 on {device} ({hw_desc})', flush=True)

    p2_anchor = F.normalize(model.role_head.w_l2.detach().clone(), dim=-1).to(device)
    anchor_weights = torch.tensor([0.03 / math.sqrt(n + 1.0) for n in role_counts_arr[:num_l2_tax]], dtype=torch.float32, device=device)

    oot_tr_items = [x for x in role_tr if x['y_l2'] == num_l2_tax]
    z_oot = extract_oot_z_v7(model, oot_tr_items, pad_id=pad_id, device=device, batch_size=20, is_xla=is_xla)
    init_w_oot = F.normalize(model.role_head.w_oot.detach().cpu().float(), dim=-1).numpy()
    emeans_tracker = OnlineSphericalEMeansOOT(init_w_oot, z_oot, seed=2027)

    role_probs = []
    for x in role_tr:
        mult = 2.0 if x['is_y6'] else 1.0
        if x['num_windows'] >= 2:
            mult *= 1.4
        if x['role_id'] in CONFUSION_ROLES:
            mult *= 1.3
        role_probs.append(mult * float(x['sample_weight']) / math.sqrt(max(1.0, role_counts_arr[x['y_l2']])))
    role_sample_probs = np.array(role_probs, dtype=np.float64)
    role_sample_probs /= role_sample_probs.sum()

    body_probs = np.array(
        [
            (1.35 if x['num_windows'] >= 2 else 1.0) * (1.2 if any(w['spans'] for w in x['windows']) else 0.45)
            for x in body_tr
        ],
        dtype=np.float64,
    )
    body_probs /= body_probs.sum()

    zone_class_weights = torch.tensor([1.0, 2.2, 1.1, 1.1, 1.4], dtype=torch.float32, device=device)

    TOTAL_STEPS = int(total_steps)
    BATCH_BODY_DOCS = 10
    BATCH_ROLE_DOCS = 20
    log_every = 50 if device.type == 'mps' else 150
    eval_steps = set(range(eval_every, TOTAL_STEPS + 1, eval_every)) | {TOTAL_STEPS} if eval_every > 0 else set()

    model.encoder.embeddings.word_embeddings.requires_grad_(False)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    new_mod_params = (
        list(model.cross_chunk.parameters())
        + list(model.zone_head.parameters())
        + list(model.span_head.latent_zone_proj.parameters())
        + [model.span_head.invalid_zone_pen, model.role_head.salience_scale]
    )
    new_ids = {id(p) for p in new_mod_params}
    old_head_params = [p for p in (list(model.span_head.parameters()) + list(model.role_head.parameters())) if id(p) not in new_ids]

    optimizer = torch.optim.AdamW([
        {'params': enc_params, 'lr': 1.8e-5, 'weight_decay': 0.01},
        {'params': old_head_params, 'lr': 8.0e-5, 'weight_decay': 0.01},
        {'params': new_mod_params, 'lr': 2.0e-4, 'weight_decay': 0.01},
    ])
    warmup = 100
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, TOTAL_STEPS - warmup)))),
    )

    def _eval_and_score(tag: str) -> float:
        if is_xla:
            xm.mark_step()
        va_l2, va_l1, va_y2, va_y1 = predict_role_v7_logits(model, role_va, pad_id, device, batch_size=20, is_xla=is_xla)
        r_m = eval_roles_metrics(va_l2, va_l1, va_y2, va_y1, vocab, tail_indices=tail_indices)
        oot_m = eval_oot_rejection(va_l2, va_l1, va_y2, vocab)

        yv_l2, yv_l1, yv_y2, yv_y1 = predict_role_v7_logits(model, role_va_yellow, pad_id, device, batch_size=20, is_xla=is_xla)
        yr_m = eval_roles_metrics(yv_l2, yv_l1, yv_y2, yv_y1, vocab)
        yoot_m = eval_oot_rejection(yv_l2, yv_l1, yv_y2, vocab)

        if role_va_yellow_long:
            yl_l2, yl_l1, yl_y2, yl_y1 = predict_role_v7_logits(model, role_va_yellow_long, pad_id, device, batch_size=20, is_xla=is_xla)
            yl_m = eval_roles_metrics(yl_l2, yl_l1, yl_y2, yl_y1, vocab)
            yl_l2_acc = yl_m['l2_acc']
        else:
            yl_l2_acc = 0.0

        sp_m = eval_body_v7_fast(model, body_va[:250], pad_id, device, lexicon=lexicon, span_threshold=0.0, batch_size=10, is_xla=is_xla)
        all_oot_f1 = _harmonic(oot_m['oot_rejection_recall'], oot_m['in_taxonomy_retention'])
        yel_oot_f1 = _harmonic(yoot_m['oot_rejection_recall'], yoot_m['in_taxonomy_retention'])
        combo = (
            0.22 * r_m['l2_acc']
            + 0.24 * yr_m['l2_acc']
            + 0.12 * all_oot_f1
            + 0.14 * yel_oot_f1
            + 0.28 * sp_m['term_f1']
        )
        print(
            f'[{tag}] all_val(L2={r_m["l2_acc"]:.4f}, ootRec={oot_m["oot_rejection_recall"]:.4f}, inRet={oot_m["in_taxonomy_retention"]:.4f}) '
            f'| yel(L2={yr_m["l2_acc"]:.4f}, longL2={yl_l2_acc:.4f}, ootRec={yoot_m["oot_rejection_recall"]:.4f}, inRet={yoot_m["in_taxonomy_retention"]:.4f}) '
            f'| body(P={sp_m["term_p"]:.4f}, R={sp_m["term_r"]:.4f}, F1={sp_m["term_f1"]:.4f}, asrt={sp_m["matched_assert_acc"]:.4f}, '
            f'zF1={sp_m["zone_macro_f1"]:.4f}, negLeak={sp_m["negated_leak_rate"]:.4f}) | combo={combo:.4f}',
            flush=True,
        )
        return combo

    base_score = -1.0 if skip_init_eval else _eval_and_score('Baseline v7 init (Step 0)')
    best_score = -1.0
    v7_fp32_path = CKPT_DIR / 'xdata_unified_fp32_v7.pt'
    v7_slim_path = CKPT_DIR / 'xdata_unified_v7_trainable.pt'

    if not no_save:
        init_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
        torch.save(init_state, v7_fp32_path)
        torch.save({k: v for k, v in init_state.items() if k != 'encoder.embeddings.word_embeddings.weight'}, v7_slim_path)
        del init_state

    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    body_step_batches: list[list[int]] = []
    role_step_batches: list[list[int]] = []
    while len(body_step_batches) < TOTAL_STEPS:
        b_draw = np.random.choice(len(body_tr), size=300 * BATCH_BODY_DOCS, replace=True, p=body_probs).tolist()
        body_step_batches.extend(make_v7_bucketed_batches(b_draw, body_tr, BATCH_BODY_DOCS, rng))
    while len(role_step_batches) < TOTAL_STEPS:
        r_draw = np.random.choice(len(role_tr), size=300 * BATCH_ROLE_DOCS, replace=True, p=role_sample_probs).tolist()
        role_step_batches.extend(make_v7_bucketed_batches(r_draw, role_tr, BATCH_ROLE_DOCS, rng))

    running_s, running_r = [], []
    pending_s, pending_r = [], []
    step_t0 = time.time()
    for step_i in range(1, TOTAL_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # 1. Body Task: PU Banded Span + Bio + Cat/Assertion + LatentZone (with 50% Header Dropout) + Lexicon
        b_idx_list = body_step_batches[step_i - 1]
        b_items = [body_tr[i] for i in b_idx_list]
        b_micros = _split_mps_microbatches(b_items, device=device, max_windows=mps_max_windows)
        step_loss_s = 0.0
        for mb_i, mb_items in enumerate(b_micros):
            frac = float(len(mb_items)) / float(len(b_items))
            (
                b_ids, b_attn, _, b_body_m, b_cm, _,
                y_z, y_bio, y_span, pu_ign, noise_neg, span_t,
            ) = collate_body_v7_batch(mb_items, pad_id=pad_id, header_dropout_p=0.50, rng=rng, is_xla=is_xla, is_mps=is_mps)
            sb_idx, ss_idx, se_idx, y_cat, y_asrt, real_span_count = span_t

            b_ids_d = b_ids.to(device)
            b_attn_d = b_attn.to(device)
            b_cm_d = b_cm.to(device)
            b_body_d = b_body_m.to(device)

            with _autocast_ctx(device, is_xla):
                h_b, z_b = model.encode_windows(b_ids_d, b_attn_d, b_cm_d)

            B_b, K_b, L_b, _ = h_b.shape
            h_b_flat = h_b.float().reshape(B_b * K_b, L_b, -1)
            z_b_flat = z_b.float().reshape(B_b * K_b, L_b, NUM_LATENT_ZONES)
            attn_b_flat = (b_attn_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)
            body_b_flat = (b_body_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)

            band_scores, bio_logits, valid_band = model.span_head.forward_proposal(h_b_flat, attn_b_flat, body_b_flat, z_b_flat)
            loss_band = banded_pu_global_pointer_loss(
                y_span.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                band_scores,
                valid_band,
                pu_ign.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                noise_neg.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                pos_margin=0.25,
            )
            loss_bio = 0.5 * F.cross_entropy(bio_logits.float().reshape(-1, 3), y_bio.to(device).reshape(-1), ignore_index=-100)
            loss_zone_b = 0.45 * F.cross_entropy(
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
                    + F.cross_entropy(cat_l.float() + 0.35 * log_prior_cat, y_cat.to(device), ignore_index=-100, label_smoothing=0.05)
                    + 0.8 * F.cross_entropy(asrt_l.float() + 0.50 * log_prior_asrt, y_asrt.to(device), ignore_index=-100, label_smoothing=0.03)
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
            if is_xla:
                (0.85 * mb_total_s).backward()
                pending_s.append(mb_total_s.detach())
            else:
                scaler.scale(0.85 * mb_total_s).backward()
                step_loss_s += float(mb_total_s.item())
            del h_b, z_b, h_b_flat, z_b_flat, band_scores, bio_logits
            if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
                torch.mps.empty_cache()

        if not is_xla:
            running_s.append(step_loss_s)

        # 2. Role Task: Full-Doc Salience + Cross-Chunk Context + 24 OOT Protos + LatentZone (with Header/Title Dropout)
        r_idx_list = role_step_batches[step_i - 1]
        r_items = [role_tr[i] for i in r_idx_list]
        r_micros = _split_mps_microbatches(r_items, device=device, max_windows=mps_max_windows)
        step_loss_r = 0.0
        z_oot_chunks = []
        last_z_doc = None
        last_y2 = None

        for mb_items in r_micros:
            frac = float(len(mb_items)) / float(len(r_items))
            r_ids, r_attn, r_it, r_cm, r_ht, r_yz, y2, y1 = collate_role_v7_batch(
                mb_items, pad_id=pad_id, title_dropout_p=0.25, header_dropout_p=0.50, rng=rng, is_xla=is_xla, is_mps=is_mps,
            )
            sample_w = torch.tensor([float(it['sample_weight']) for it in mb_items], dtype=torch.float32, device=device)

            r_ids_d = r_ids.to(device)
            r_attn_d = r_attn.to(device)
            r_it_d = r_it.to(device)
            r_cm_d = r_cm.to(device)
            r_ht_d = r_ht.to(device)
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
            if is_xla:
                mb_total_r.backward()
                pending_r.append(mb_total_r.detach())
                last_z_doc = z_doc.detach()
                last_y2 = y2
            else:
                scaler.scale(mb_total_r).backward()
                step_loss_r += float(mb_total_r.item())
                with torch.no_grad():
                    oot_b_mask = y2_dev == num_l2_tax
                    if oot_b_mask.any():
                        z_oot_chunks.append(z_doc.detach()[oot_b_mask])

            del h_r, z_r, h_r_f, z_r_f, l2_l, l1_l, cos_l2, z_doc
            if is_mps and torch.mps.driver_allocated_memory() > 4_500_000_000:
                torch.mps.empty_cache()

        if is_xla:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            xm.optimizer_step(optimizer, barrier=True)
            scheduler.step()
            if step_i % 25 == 0 or step_i in eval_steps:
                running_s.extend(float(t.item()) for t in pending_s)
                running_r.extend(float(t.item()) for t in pending_r)
                pending_s.clear()
                pending_r.clear()
                if last_z_doc is not None and last_y2 is not None:
                    with torch.no_grad():
                        z_cpu = last_z_doc.cpu()
                        oot_m_cpu = (last_y2 == num_l2_tax)
                        emeans_tracker.update_and_revive(model.role_head.w_oot, z_cpu[oot_m_cpu], step_i, TOTAL_STEPS)
        else:
            running_r.append(step_loss_r)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                scheduler.step()
            with torch.no_grad():
                if z_oot_chunks:
                    z_oot_b = torch.cat(z_oot_chunks, dim=0)
                else:
                    z_oot_b = torch.empty((0, model.role_head.hidden_size), device=device, dtype=torch.float32)
                emeans_tracker.update_and_revive(model.role_head.w_oot, z_oot_b, step_i, TOTAL_STEPS)

        if device.type == 'mps' and step_i % 25 == 0:
            torch.mps.empty_cache()

        if step_i % log_every == 0 or step_i == TOTAL_STEPS:
            elapsed = time.time() - step_t0
            eta_min = (elapsed / step_i) * max(0, TOTAL_STEPS - step_i) / 60.0
            active_oot = int((emeans_tracker.N >= 0.18 * float(emeans_tracker.N.mean())).sum())
            gate_rms = float(torch.tanh(model.cross_chunk.ctx_gate).pow(2).mean().sqrt().item())
            mem_str = f' drv={torch.mps.driver_allocated_memory() / (1024 ** 2):.0f}MB' if device.type == 'mps' else ''
            print(
                f'  step {step_i}/{TOTAL_STEPS} ({elapsed:.1f}s, {elapsed / step_i:.2f}s/it, ETA {eta_min:.1f}m{mem_str}) | '
                f'loss_s={np.mean(running_s[-50:]):.3f} loss_r={np.mean(running_r[-50:]):.3f} | '
                f'ctx_gate={gate_rms:.3f} sal_scale={float(model.role_head.salience_scale.item()):.2f} '
                f'inv_pen={float(model.span_head.invalid_zone_pen.item()):.2f} '
                f'emeans={active_oot}/{NUM_OOT_PROTOS_V6} rev={emeans_tracker.revivals}',
                flush=True,
            )

        if step_i in eval_steps:
            combo = _eval_and_score(f'Eval step {step_i}')
            if not no_save and (combo >= best_score or not v7_fp32_path.exists()):
                best_score = combo
                state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
                torch.save(state, v7_fp32_path)
                torch.save({k: v for k, v in state.items() if k != 'encoder.embeddings.word_embeddings.weight'}, v7_slim_path)
                del state
                print(f'  -> Saved improved v7 checkpoint ({v7_fp32_path.name}, combo={combo:.4f}, base={base_score:.4f})', flush=True)

    del optimizer, scheduler
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    print(f'[TrainV7] COMPLETE in {time.time() - t0:.1f}s | best_combo={best_score:.4f} -> {v7_fp32_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train v7 Unified Model (CUDA / TPU XLA / Apple Silicon MPS).')
    parser.add_argument('--steps', type=int, default=1800, help='Total training steps (default: 1800)')
    parser.add_argument('--eval-every', type=int, default=450, help='Validation interval in steps (default: 450, 0 disables)')
    parser.add_argument('--mps-max-windows', type=int, default=8, help='Max B*K windows per micro-batch on Apple Silicon MPS (default: 8)')
    parser.add_argument('--skip-init-eval', action='store_true', help='Skip Step-0 baseline eval (useful for quick smoke tests)')
    parser.add_argument('--no-save', action='store_true', help='Do not overwrite v7 checkpoints (for dry-run tests)')
    args = parser.parse_args()
    run_v7_training(
        total_steps=args.steps,
        eval_every=args.eval_every,
        mps_max_windows=args.mps_max_windows,
        skip_init_eval=args.skip_init_eval,
        no_save=args.no_save,
    )


if __name__ == '__main__':
    main()
