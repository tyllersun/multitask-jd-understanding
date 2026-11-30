"""Strictly Controlled Fair V9 Component Ablation Study (ZERO Gemini API calls).

All 5 arms are trained from scratch with IDENTICAL:
- Backbone: intfloat/multilingual-e5-small (no V7 warm-start)
- Seed: 2028
- Training steps: 3,500 (same batch sizes, AdamW LRs, cosine warmup, PCGrad, Online E-Means OOT)
- Datasets: data/roles_v8.jsonl & data/bodies_v8.jsonl (zero-leakage company-grouped splits)
- Evaluation: float64 joint calibration fitted on val + span_threshold tuned on val (and fixed -0.35)

5 Controlled Arms (incremental component isolation):
  arm1_v8_control      : V8 chunker (K<=4, no overlap/pruning) + 1L CrossChunkFusion + V8 RoleHead
  arm2_v9_packer_only  : + SP-DyChunk packer (K_tr=6, K_ev=8, 64-tok overlap, salience pruning)
  arm3_v9_2l_norope    : + 2-Layer Pre-LN CrossChunkFusion WITHOUT 1D ChunkRoPE (depth control)
  arm4_v9_chunkrope    : + 1D ChunkRoPE inside 2-Layer Pre-LN CrossChunkFusion (isolates ChunkRoPE)
  arm5_v9_full         : + Zone-Gated Hierarchical Chunk Attention Pooling (Full XData V9)
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model import SKILL_ASSERTIONS, load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from model_v9 import RotaryCrossChunkFusionV9, XDataUnifiedModelV9, ZoneGatedRoleHeadV9
from raw_chunker import MAX_SPAN_WIDTH_V7, NUM_LATENT_ZONES, pack_raw_jobs_batch
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, MAX_WINDOWS_V9_TRAIN, pack_raw_jobs_batch_v9
from role_calibration import fit_role_temperatures
from train_mac import BACKBONE, eval_oot_rejection, eval_roles_metrics, load_jsonl
from train_v6 import (
    NUM_OOT_PROTOS_V6,
    OnlineSphericalEMeansOOT,
    oot_orthogonality_loss,
    spherical_emeans_init,
)
from train_v7 import (
    _autocast_ctx,
    _split_mps_microbatches,
    banded_pu_global_pointer_loss,
    build_sibling_mask,
    collate_body_v7_batch,
    collate_lexicon_v7_batch,
    collate_role_v7_batch,
    extract_oot_z_v7,
    make_v7_bucketed_batches,
    predict_role_v7_logits,
    static_bidirectional_oot_margin_loss,
    static_hard_confusion_margin_loss,
    static_sibling_margin_loss,
)
from train_v8 import (
    BODIES_V8_PATH,
    CONFUSION_ROLES,
    LEXICON_V8_PATH,
    ROLES_V8_PATH,
    V3_TAX_CSV_PATH,
    V4_TAX_CSV_PATH,
    _apply_pcgrad,
    eval_body_v8_fast,
    prepare_body_v8_items,
    prepare_lexicon_v8_items,
    prepare_role_v8_items,
)
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

ARMS: dict[str, dict] = {
    'arm1_v8_control': {
        'label': 'Arm 1: V8.1 Control (K<=4, 1L Fusion, Uniform RoleHead)',
        'use_v9_packer': False,
        'fusion': 'v8_1l',
        'role_head': 'v8_uniform',
        'max_w_tr': 4,
        'max_w_ev': 4,
    },
    'arm2_v9_packer_only': {
        'label': 'Arm 2: + SP-DyChunk Packer (K_tr=6/K_ev=8, Overlap+Pruning)',
        'use_v9_packer': True,
        'fusion': 'v8_1l',
        'role_head': 'v8_uniform',
        'max_w_tr': MAX_WINDOWS_V9_TRAIN,
        'max_w_ev': MAX_WINDOWS_V9_INFER,
    },
    'arm3_v9_2l_norope': {
        'label': 'Arm 3: + 2-Layer Pre-LN Fusion (w/o ChunkRoPE)',
        'use_v9_packer': True,
        'fusion': 'v9_2l_norope',
        'role_head': 'v8_uniform',
        'max_w_tr': MAX_WINDOWS_V9_TRAIN,
        'max_w_ev': MAX_WINDOWS_V9_INFER,
    },
    'arm4_v9_chunkrope': {
        'label': 'Arm 4: + 1D ChunkRoPE in 2-Layer Fusion',
        'use_v9_packer': True,
        'fusion': 'v9_2l_rope',
        'role_head': 'v8_uniform',
        'max_w_tr': MAX_WINDOWS_V9_TRAIN,
        'max_w_ev': MAX_WINDOWS_V9_INFER,
    },
    'arm5_v9_full': {
        'label': 'Arm 5: + Zone-Gated Chunk Pooling (Full XData V9)',
        'use_v9_packer': True,
        'fusion': 'v9_2l_rope',
        'role_head': 'v9_zone_gated',
        'max_w_tr': MAX_WINDOWS_V9_TRAIN,
        'max_w_ev': MAX_WINDOWS_V9_INFER,
    },
}


def _make_grad_scaler(device: torch.device):
    enabled = (device.type == 'cuda')
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _build_arm_model(cfg: dict, num_l2: int, num_l1: int) -> torch.nn.Module:
    if cfg['fusion'] == 'v9_2l_rope' and cfg['role_head'] == 'v9_zone_gated':
        return XDataUnifiedModelV9(
            BACKBONE, num_l2=num_l2, num_l1=num_l1,
            num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
        )
    model = XDataUnifiedModelV8(
        BACKBONE, num_l2=num_l2, num_l1=num_l1,
        num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
    )
    hid = int(model.encoder.config.hidden_size)
    if cfg['fusion'] == 'v9_2l_norope':
        model.cross_chunk = RotaryCrossChunkFusionV9(hidden_size=hid, num_heads=6, num_layers=2, use_chunk_rope=False)
    elif cfg['fusion'] == 'v9_2l_rope':
        model.cross_chunk = RotaryCrossChunkFusionV9(hidden_size=hid, num_heads=6, num_layers=2, use_chunk_rope=True)
    if cfg['role_head'] == 'v9_zone_gated':
        model.role_head = ZoneGatedRoleHeadV9(hidden_size=hid, num_l2=num_l2, num_l1=num_l1, num_oot_protos=NUM_OOT_PROTOS_V6)
    return model


def _nll_ece_oot_auroc(l2_np, l1_np, y2_np, vocab, t2: float, t1: float, alpha: float) -> dict:
    l2 = l2_np.astype(np.float64)
    l1 = l1_np.astype(np.float64)
    num_l2 = len(vocab['l2_labels'])
    num_l1 = len(vocab['l1_labels'])
    parents = np.append(np.asarray(vocab['parent_l1_idx'], dtype=np.int64), num_l1)

    def lsm(x):
        m = x.max(axis=1, keepdims=True)
        return (x - m) - np.log(np.exp(x - m).sum(axis=1, keepdims=True))

    joint = lsm(l2 / t2) + alpha * lsm(l1 / t1)[:, parents]
    lp = lsm(joint)
    p = np.exp(lp)
    nll = float(-lp[np.arange(len(y2_np)), y2_np].mean())
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y2_np).astype(np.float64)
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))

    y_oot = (y2_np == num_l2).astype(np.int32)
    oot_score = p[:, num_l2]
    auroc = float(roc_auc_score(y_oot, oot_score)) if y_oot.any() and (1 - y_oot).any() else 0.0
    aupr = float(average_precision_score(y_oot, oot_score)) if y_oot.any() else 0.0
    return {
        'nll': round(nll, 4),
        'ece': round(ece, 4),
        'oot_auroc_p_oot': round(auroc, 4),
        'oot_aupr_p_oot': round(aupr, 4),
    }


def run_arm(
    arm_id: str,
    role_rows: list[dict],
    body_rows: list[dict],
    lexicon: dict,
    v8_vocab: dict,
    new_v4_roles: set[str],
    device: torch.device,
    *,
    steps: int = 3500,
    seed: int = 2028,
) -> dict:
    cfg = ARMS[arm_id]
    t0 = time.time()
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tok.pad_token_id or 1)

    import train_v8 as _tv8
    orig_pack = _tv8.pack_raw_jobs_batch
    packer = pack_raw_jobs_batch_v9 if cfg['use_v9_packer'] else orig_pack
    try:
        _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: packer(rows, tokenizer, max_windows=cfg['max_w_tr'])
        role_tr = prepare_role_v8_items(role_rows, tok, v8_vocab, new_v4_roles, splits_keep=('train',))['train']
        body_tr = prepare_body_v8_items(body_rows, tok, splits_keep=('train',), lexicon=lexicon)['train']

        _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: packer(rows, tokenizer, max_windows=cfg['max_w_ev'])
        role_vt = prepare_role_v8_items(role_rows, tok, v8_vocab, new_v4_roles, splits_keep=('val', 'test'))
        body_vt = prepare_body_v8_items(body_rows, tok, splits_keep=('val', 'test'), lexicon=lexicon)
    finally:
        _tv8.pack_raw_jobs_batch = orig_pack

    role_va, role_te = role_vt['val'], role_vt['test']
    body_va, body_te = body_vt['val'], body_vt['test']
    lex_items = prepare_lexicon_v8_items(lexicon, tok)

    avg_w_role = round(float(np.mean([x['num_windows'] for x in role_te])), 3)
    avg_w_body = round(float(np.mean([x['num_windows'] for x in body_te])), 3)
    max_w_seen_role = int(max(x['num_windows'] for x in role_te))
    max_w_seen_body = int(max(x['num_windows'] for x in body_te))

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
    sibling_mask = build_sibling_mask(v8_vocab['parent_l1_idx'], device=device)

    model = _build_arm_model(cfg, num_l2=num_l2_tax, num_l1=num_l1_tax).to(device)
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    oot_tr_items = [x for x in role_tr if x['y_l2'] == num_l2_tax]
    z_oot = extract_oot_z_v7(model, oot_tr_items, pad_id=pad_id, device=device, batch_size=16, is_xla=False)
    init_w_oot, _ = spherical_emeans_init(z_oot, NUM_OOT_PROTOS_V6, seed=seed)
    with torch.no_grad():
        model.role_head.w_oot.copy_(torch.from_numpy(init_w_oot).to(device))
    emeans_tracker = OnlineSphericalEMeansOOT(init_w_oot, z_oot, seed=seed)

    role_probs = []
    for x in role_tr:
        mult = (1.8 if x['is_hard'] else 1.0) * (1.6 if x['is_new_v4'] else 1.0) * (1.35 if x['num_windows'] >= 2 else 1.0)
        if x['role_id'] in CONFUSION_ROLES:
            mult *= 1.25
        role_probs.append(mult * float(x['sample_weight']) / math.sqrt(max(1.0, role_counts_arr[x['y_l2']])))
    role_sample_probs = np.array(role_probs, dtype=np.float64)
    role_sample_probs /= role_sample_probs.sum()

    rare_cats = {i for i, cnt in enumerate(arr_cat) if cnt < np.median(arr_cat)}
    body_probs = []
    for x in body_tr:
        m = (1.35 if x['num_windows'] >= 2 else 1.0) * (1.45 if (x['has_cjk_skill'] or x['source'] in ('104', 'taiwanjobs', 'yourator')) else 1.0)
        if any(c in rare_cats for c in x['cats_present']):
            m *= 1.30
        if not any(w['spans'] for w in x['windows']):
            m *= 0.45
        body_probs.append(m)
    body_sample_probs = np.array(body_probs, dtype=np.float64)
    body_sample_probs /= body_sample_probs.sum()

    zone_class_weights = torch.tensor([1.0, 2.2, 1.1, 1.1, 1.4], dtype=torch.float32, device=device)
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
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))),
    )
    scaler = _make_grad_scaler(device)

    BATCH_BODY, BATCH_ROLE = 10, 20
    body_step_batches, role_step_batches = [], []
    while len(body_step_batches) < steps:
        b_draw = np.random.choice(len(body_tr), size=300 * BATCH_BODY, replace=True, p=body_sample_probs).tolist()
        body_step_batches.extend(make_v7_bucketed_batches(b_draw, body_tr, BATCH_BODY, rng))
    while len(role_step_batches) < steps:
        r_draw = np.random.choice(len(role_tr), size=300 * BATCH_ROLE, replace=True, p=role_sample_probs).tolist()
        role_step_batches.extend(make_v7_bucketed_batches(r_draw, role_tr, BATCH_ROLE, rng))

    print(
        f'[{arm_id}] {cfg["label"]} | {n_params_m}M params | steps={steps} | '
        f'avg_w_role={avg_w_role} (max={max_w_seen_role}) | avg_w_body={avg_w_body} (max={max_w_seen_body})',
        flush=True,
    )
    t_tr0 = time.time()
    for step_i in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        b_items = [body_tr[i] for i in body_step_batches[step_i - 1]]
        for mb_i, mb_items in enumerate(_split_mps_microbatches(b_items, device=device, max_windows=12)):
            frac = float(len(mb_items)) / float(len(b_items))
            b_ids, b_attn, _, b_body_m, b_cm, _, y_z, y_bio, y_span, pu_ign, noise_neg, span_t = collate_body_v7_batch(
                mb_items, pad_id=pad_id, header_dropout_p=0.50, rng=rng, is_xla=False, is_mps=False,
            )
            sb_idx, ss_idx, se_idx, y_cat, y_asrt, real_span_count = span_t
            b_ids_d, b_attn_d, b_cm_d, b_body_d = b_ids.to(device), b_attn.to(device), b_cm.to(device), b_body_m.to(device)
            with _autocast_ctx(device, False):
                h_b, z_b = model.encode_windows(b_ids_d, b_attn_d, b_cm_d)
            B_b, K_b, L_b, _ = h_b.shape
            h_b_flat = h_b.float().reshape(B_b * K_b, L_b, -1)
            z_b_flat = z_b.float().reshape(B_b * K_b, L_b, NUM_LATENT_ZONES)
            attn_b_flat = (b_attn_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)
            body_b_flat = (b_body_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)
            band_scores, bio_logits, valid_band = model.span_head.forward_proposal(h_b_flat, attn_b_flat, body_b_flat, z_b_flat)
            loss_span = (
                1.35 * banded_pu_global_pointer_loss(
                    y_span.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                    band_scores, valid_band,
                    pu_ign.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                    noise_neg.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                    pos_margin=0.40,
                )
                + 0.5 * F.cross_entropy(bio_logits.float().reshape(-1, 3), y_bio.to(device).reshape(-1), ignore_index=-100)
                + 0.70 * F.cross_entropy(z_b_flat.reshape(-1, NUM_LATENT_ZONES), y_z.to(device).reshape(-1), weight=zone_class_weights, ignore_index=-100)
            )
            if real_span_count > 0:
                cat_l, asrt_l = model.span_head.forward_span_details(h_b_flat, z_b_flat, sb_idx.to(device), ss_idx.to(device), se_idx.to(device))
                loss_span = (
                    loss_span
                    + F.cross_entropy(cat_l.float() + 0.30 * log_prior_cat, y_cat.to(device), ignore_index=-100, label_smoothing=0.04)
                    + 1.40 * F.cross_entropy(asrt_l.float() + 0.30 * log_prior_asrt, y_asrt.to(device), ignore_index=-100, label_smoothing=0.02)
                )
            lex_loss = 0.0
            if lex_items and step_i % 2 == 1 and mb_i == 0:
                l_sample = rng.sample(lex_items, k=min(48, len(lex_items)))
                l_ids, l_mask, lb, ls, le, ly = collate_lexicon_v7_batch(l_sample, pad_id=pad_id, is_xla=False, is_mps=False)
                with _autocast_ctx(device, False):
                    h_lex = model.encoder(input_ids=l_ids.to(device), attention_mask=l_mask.to(device)).last_hidden_state
                h_lex_f = h_lex.float()
                z_lex = model.zone_head(h_lex_f).float()
                lex_cat_l, _ = model.span_head.forward_span_details(h_lex_f, z_lex, lb.to(device), ls.to(device), le.to(device))
                lex_loss = 0.25 * F.cross_entropy(lex_cat_l.float() + 0.35 * log_prior_cat, ly.to(device), label_smoothing=0.05)
            scaler.scale(0.90 * (frac * loss_span + lex_loss)).backward()

        g_skill_enc = [p.grad.detach().clone() if p.grad is not None else None for p in enc_params]
        for p in enc_params:
            p.grad = None

        r_items = [role_tr[i] for i in role_step_batches[step_i - 1]]
        z_oot_chunks = []
        for mb_items in _split_mps_microbatches(r_items, device=device, max_windows=12):
            frac = float(len(mb_items)) / float(len(r_items))
            r_ids, r_attn, r_it, r_cm, r_ht, r_yz, y2, y1 = collate_role_v7_batch(
                mb_items, pad_id=pad_id, title_dropout_p=0.25, header_dropout_p=0.50, rng=rng, is_xla=False, is_mps=False,
            )
            sample_w = torch.tensor([float(it['sample_weight']) for it in mb_items], dtype=torch.float32, device=device)
            r_ids_d, r_attn_d, r_it_d, r_cm_d, r_ht_d = r_ids.to(device), r_attn.to(device), r_it.to(device), r_cm.to(device), r_ht.to(device)
            y2_dev, y1_dev = y2.to(device), y1.to(device)
            with _autocast_ctx(device, False):
                h_r, z_r = model.encode_windows(r_ids_d, r_attn_d, r_cm_d)
            h_r_f, z_r_f = h_r.float(), z_r.float()
            l2_l, l1_l, cos_l2, z_doc = model.role_head(h_r_f, r_attn_d, r_it_d, r_cm_d, r_ht_d, z_r_f)
            scale_l2 = model.role_head.log_scale_l2.float().exp().clamp(max=64.0)
            cos_oot_max = l2_l[:, num_l2_tax] / scale_l2
            ce_loss = (
                (F.cross_entropy(l2_l + 0.40 * log_prior_l2, y2_dev, reduction='none', label_smoothing=0.04) * sample_w).mean()
                + 0.5 * (F.cross_entropy(l1_l + 0.25 * log_prior_l1, y1_dev, reduction='none', label_smoothing=0.02) * sample_w).mean()
            )
            loss_role = (
                ce_loss
                + 0.30 * F.cross_entropy(z_r_f.reshape(-1, NUM_LATENT_ZONES), r_yz.to(device).reshape(-1), weight=zone_class_weights, ignore_index=-100)
                + 0.35 * static_sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
                + 0.50 * static_hard_confusion_margin_loss(cos_l2, y2_dev, num_l2_tax, margin=0.20)
                + 0.55 * static_bidirectional_oot_margin_loss(cos_l2, cos_oot_max, y2_dev, sample_w, num_l2_tax, oot_margin=0.16, pos_margin=0.16)
                + 0.08 * oot_orthogonality_loss(model.role_head.w_oot)
            )
            scaler.scale(frac * loss_role).backward()
            with torch.no_grad():
                oot_m = y2_dev == num_l2_tax
                if oot_m.any():
                    z_oot_chunks.append(z_doc.detach()[oot_m])

        scaler.unscale_(optimizer)
        _apply_pcgrad(enc_params, g_skill_enc, amp_scale=scaler.get_scale())
        del g_skill_enc
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            scheduler.step()
        with torch.no_grad():
            z_oot_b = torch.cat(z_oot_chunks, dim=0) if z_oot_chunks else torch.empty((0, model.role_head.hidden_size), device=device, dtype=torch.float32)
            emeans_tracker.update_and_revive(model.role_head.w_oot, z_oot_b, step_i, steps)
        if step_i % 500 == 0 or step_i == steps:
            print(f'  [{arm_id}] step {step_i}/{steps} ({time.time()-t_tr0:.1f}s)', flush=True)

    # 1. Roles eval: val calibration -> test metrics + slices
    va_l2, va_l1, va_y2, _ = predict_role_v7_logits(model, role_va, pad_id, device, batch_size=16, is_xla=False)
    t_inf0 = time.time()
    te_l2, te_l1, te_y2, te_y1 = predict_role_v7_logits(model, role_te, pad_id, device, batch_size=16, is_xla=False)
    role_gpu_ms = (time.time() - t_inf0) * 1000.0 / max(1, len(role_te))

    t2, t1, alpha = fit_role_temperatures(
        va_l2, va_l1, va_y2, v8_vocab,
        bounds=[(0.35, 3.0), (0.35, 3.0), (0.0, 1.5)],
    )
    r_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, v8_vocab, t2=t2, t1=t1, alpha=alpha)
    oot_m = eval_oot_rejection(te_l2, te_l1, te_y2, v8_vocab, t2=t2, t1=t1, alpha=alpha)
    calib_extra = _nll_ece_oot_auroc(te_l2, te_l1, te_y2, v8_vocab, t2, t1, alpha)

    l2_map_v8, l1_map_v8 = v8_vocab['l2_to_idx'], v8_vocab['l1_to_idx']
    te_raw_aligned = [
        r for r in role_rows
        if r.get('split') == 'test'
        and (
            (r['role_id'] == 'unknown' and r['role_family'] == 'unknown')
            or (r['role_id'] in l2_map_v8 and r['role_family'] in l1_map_v8)
        )
    ]
    new18_idx = [i for i, x in enumerate(role_te) if x['is_new_v4']]
    long_idx = [i for i, r in enumerate(te_raw_aligned) if len(r.get('body') or '') >= 750]
    ultra_idx = [i for i, r in enumerate(te_raw_aligned) if len(r.get('body') or '') >= 1800]

    def _slice_acc(indices: list[int]) -> float:
        if not indices:
            return 0.0
        arr = np.asarray(indices, dtype=np.int64)
        return round(float(eval_roles_metrics(te_l2[arr], te_l1[arr], te_y2[arr], te_y1[arr], v8_vocab, t2=t2, t1=t1, alpha=alpha)['l2_acc']), 4)

    new18_acc = _slice_acc(new18_idx)
    long_acc = _slice_acc(long_idx)
    ultra_acc = _slice_acc(ultra_idx)

    # 2. Skills eval: tune span_threshold strictly on balanced val subset (600 docs), then eval on FULL test!
    val_rng = random.Random(seed)
    val_sub = val_rng.sample(body_va, k=min(600, len(body_va)))
    best_thr, best_val_f1 = -0.35, -1.0
    for thr in (-0.55, -0.45, -0.35, -0.25, -0.15):
        vm = eval_body_v8_fast(model, val_sub, pad_id, device, lexicon=lexicon, span_threshold=thr, max_invalid_zone_prob=0.45, batch_size=10, is_xla=False)
        if vm['term_f1'] > best_val_f1:
            best_val_f1 = vm['term_f1']
            best_thr = thr

    t_sk0 = time.time()
    sp_tuned = eval_body_v8_fast(model, body_te, pad_id, device, lexicon=lexicon, span_threshold=best_thr, max_invalid_zone_prob=0.45, batch_size=10, is_xla=False)
    skill_gpu_ms = (time.time() - t_sk0) * 1000.0 / max(1, len(body_te))
    sp_fixed = eval_body_v8_fast(model, body_te, pad_id, device, lexicon=lexicon, span_threshold=-0.35, max_invalid_zone_prob=0.45, batch_size=10, is_xla=False)

    ultra_b = [x for x in body_te if len(x.get('raw_body') or '') >= 1800]
    sp_ultra = eval_body_v8_fast(model, ultra_b, pad_id, device, lexicon=lexicon, span_threshold=best_thr, max_invalid_zone_prob=0.45, batch_size=8, is_xla=False) if ultra_b else {}

    del model, optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return {
        'arm_id': arm_id,
        'label': cfg['label'],
        'params_m': n_params_m,
        'steps': steps,
        'seed': seed,
        'avg_windows_role_test': avg_w_role,
        'max_windows_role_test': max_w_seen_role,
        'avg_windows_body_test': avg_w_body,
        'max_windows_body_test': max_w_seen_body,
        'calibration_float64': {'t1': round(float(t1), 4), 't2': round(float(t2), 4), 'alpha': round(float(alpha), 4)},
        'role_test': {
            'l1_acc': round(float(r_m['l1_acc']), 4),
            'l2_acc': round(float(r_m['l2_acc']), 4),
            'l2_macro_f1': round(float(r_m['l2_macro_f1']), 4),
            'conf70_cov': round(float(r_m.get('conf70_cov', 0.0)), 4),
            'conf70_acc': round(float(r_m.get('conf70_acc', 0.0)), 4),
            'new18_l2_acc': new18_acc,
            'long_l2_acc': long_acc,
            'ultra_long_l2_acc': ultra_acc,
            'ultra_long_n': len(ultra_idx),
            'oot_rejection_recall': round(float(oot_m['oot_rejection_recall']), 4),
            'in_taxonomy_retention': round(float(oot_m['in_taxonomy_retention']), 4),
            'accepted_l2_acc': round(float(oot_m['accepted_l2_acc']), 4),
            **calib_extra,
            'gpu_latency_ms_per_doc': round(role_gpu_ms, 3),
        },
        'skill_test_val_tuned': {
            'val_tuned_thr': best_thr,
            **sp_tuned,
            'ultra_long_term_f1': sp_ultra.get('term_f1', 0.0),
            'ultra_long_term_r': sp_ultra.get('term_r', 0.0),
            'ultra_long_n': len(ultra_b),
            'gpu_latency_ms_per_doc': round(skill_gpu_ms, 3),
        },
        'skill_test_fixed_thr_m035': sp_fixed,
        'elapsed_sec': round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description='Strictly controlled 5-arm fair V9 component ablation')
    parser.add_argument('--arms', nargs='+', required=True, choices=list(ARMS.keys()))
    parser.add_argument('--steps', type=int, default=3500)
    parser.add_argument('--seed', type=int, default=2028)
    parser.add_argument('--out-dir', type=Path, default=Path('/kaggle/working/fair_v9_outputs'))
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    v7_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4_roles = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])
    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))
    role_rows = load_jsonl(ROLES_V8_PATH)
    body_rows = load_jsonl(BODIES_V8_PATH)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for arm_id in args.arms:
        res = run_arm(arm_id, role_rows, body_rows, lexicon, v8_vocab, new_v4_roles, device, steps=args.steps, seed=args.seed)
        p = args.out_dir / f'{arm_id}.json'
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\n[Saved] {p.name}:\n{json.dumps(res, ensure_ascii=False, indent=2)}', flush=True)
        summary[arm_id] = res
    (args.out_dir / 'fair_v9_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
