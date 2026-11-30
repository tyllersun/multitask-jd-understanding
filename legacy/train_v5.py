"""Fast incremental v5 MPS training warm-started from v4, incorporating backfilled Gemini Decisions labels."""
from __future__ import annotations

from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import (
    SKILL_CATEGORIES,
    XDataMacUnifiedModel,
    build_sibling_mask,
    global_pointer_binary_loss,
    load_taxonomy_vocab,
    oot_orthogonality_loss,
    sibling_margin_loss,
)
from train_mac import (
    BACKBONE,
    CKPT_DIR,
    DATA_DIR,
    DEFAULT_LEXICON_JSON,
    DEFAULT_TAXONOMY_CSV,
    MAX_LEN,
    collate_body_batch,
    collate_lexicon_batch,
    collate_role_batch,
    compute_priors,
    encode_prototypes,
    eval_chunks_fast,
    eval_oot_rejection,
    eval_roles_metrics,
    get_device,
    load_jsonl,
    prepare_body_chunks,
    prepare_lexicon_items,
    prepare_role_features,
    predict_role_logits,
)

NEW_BACKFILL_SOURCES = frozenset({'decisions_backfill_v5', 'decisions_oot_v5'})


def run_v5_training():
    device = get_device()
    rng = random.Random(2026)
    torch.manual_seed(2026)
    np.random.seed(2026)

    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / 'tokenizer') if (CKPT_DIR / 'tokenizer').exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    t0 = time.time()
    role_rows = load_jsonl(DATA_DIR / 'roles_stratified.jsonl')
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')

    # Track which train job_ids come from new Decisions API backfill so we can upweight 3x
    new_train_mask_by_pos: list[bool] = []
    l2_map, l1_map = vocab['l2_to_idx'], vocab['l1_to_idx']
    for r in role_rows:
        is_oot = (r['role_id'] == 'unknown' and r['role_family'] == 'unknown')
        if not is_oot and (r['role_id'] not in l2_map or r['role_family'] not in l1_map):
            continue
        if r['split'] == 'train':
            new_train_mask_by_pos.append(r.get('role_classification_source') in NEW_BACKFILL_SOURCES)

    role_splits = prepare_role_features(role_rows, tokenizer, vocab, max_len=MAX_LEN)
    body_chunks = prepare_body_chunks(body_rows, tokenizer, max_len=MAX_LEN)
    lex_items = prepare_lexicon_items(lexicon, tokenizer)

    role_tr, role_va, _ = role_splits['train'], role_splits['val'], role_splits['test']
    assert len(role_tr) == len(new_train_mask_by_pos), f'Mismatch {len(role_tr)} vs {len(new_train_mask_by_pos)}'
    n_new_tr = sum(new_train_mask_by_pos)

    body_tr_full, body_va = body_chunks['train'], body_chunks['val']
    pos_tr = [c for c in body_tr_full if c['spans']]
    neg_tr = [c for c in body_tr_full if not c['spans']]
    neg_keep = rng.sample(neg_tr, k=min(len(neg_tr), max(400, int(0.40 * len(neg_tr)))))
    body_tr = pos_tr + neg_keep
    rng.shuffle(body_tr)

    print(
        f'[TrainV5] Prepared in {time.time() - t0:.1f}s | '
        f'Roles(tr={len(role_tr)} [new_decisions={n_new_tr}], va={len(role_va)}) | '
        f'BodyChunks(tr={len(body_tr)}, va={len(body_va)})',
        flush=True,
    )

    num_l2_tax = len(vocab['l2_labels'])
    role_counts_arr, log_prior_l2, log_prior_l1, log_prior_cat, log_prior_asrt = compute_priors(
        role_tr, body_tr, num_l2_tax, len(vocab['l1_labels'])
    )
    tail_indices = sorted(range(num_l2_tax), key=lambda i: role_counts_arr[i])[:15]
    sibling_mask = build_sibling_mask(vocab['parent_l1_idx'], device=device)

    model = XDataMacUnifiedModel(BACKBONE, num_l2=num_l2_tax, num_l1=len(vocab['l1_labels'])).to(device)
    p2_init, _, _ = encode_prototypes(model, tokenizer, vocab, device)

    warm_ckpt = CKPT_DIR / 'xdata_unified_fp32_v4.pt'
    if not warm_ckpt.exists():
        raise FileNotFoundError(f'Missing required v4 backup checkpoint: {warm_ckpt}')
    sd = torch.load(warm_ckpt, map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    print(f'[TrainV5] Warm-started cleanly from {warm_ckpt.name}', flush=True)

    p2_anchor = p2_init.to(device)
    anchor_weights = torch.tensor([0.04 / math.sqrt(n + 1.0) for n in role_counts_arr[:num_l2_tax]], dtype=torch.float32, device=device)
    lp2_dev = log_prior_l2.to(device)
    lp1_dev = log_prior_l1.to(device)
    lpc_dev = log_prior_cat.to(device)
    lpa_dev = log_prior_asrt.to(device)

    # Balance class frequencies AND 3x upweight newly backfilled Gemini Decisions examples
    role_sample_probs = np.array(
        [
            (3.0 if is_new else 1.0) / math.sqrt(max(1.0, role_counts_arr[x['y_l2']]))
            for x, is_new in zip(role_tr, new_train_mask_by_pos)
        ],
        dtype=np.float64,
    )
    role_sample_probs /= role_sample_probs.sum()

    TOTAL_STEPS = 500
    BATCH_BODY = 14
    BATCH_ROLE = 16
    model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.span_head.parameters()) + list(model.role_head.parameters())
    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': 1.5e-5, 'weight_decay': 0.01},
        {'params': head_params, 'lr': 6.0e-5, 'weight_decay': 0.01},
    ])
    warmup = 40
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.10, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, TOTAL_STEPS - warmup)))),
    )

    # Evaluate baseline (step 0 = v4 FP32 on new val split)
    va_l2_0, va_l1_0, va_y2_0, va_y1_0 = predict_role_logits(model, role_va, pad_id, device)
    r0 = eval_roles_metrics(va_l2_0, va_l1_0, va_y2_0, va_y1_0, vocab, tail_indices=tail_indices)
    oot0 = eval_oot_rejection(va_l2_0, va_l1_0, va_y2_0, vocab)
    sp0 = eval_chunks_fast(model, body_va[:350], pad_id, device, span_threshold=0.0, lexicon=lexicon)
    best_score = 0.45 * r0['l2_acc'] + 0.15 * oot0['oot_rejection_recall'] + 0.40 * sp0['exact_cat_f1']
    print(
        f'[TrainV5 Baseline v4-FP32] val_role(L2={r0["l2_acc"]:.4f}, macF1={r0["l2_macro_f1"]:.4f}, '
        f'ootRec={oot0["oot_rejection_recall"]:.4f}, inRet={oot0["in_taxonomy_retention"]:.4f}) '
        f'| val_span(exactCatF1={sp0["exact_cat_f1"]:.4f}, asrtAcc={sp0["matched_assert_acc"]:.4f})',
        flush=True,
    )

    v5_fp32_path = CKPT_DIR / 'xdata_unified_fp32_v5.pt'
    latest_fp32_path = CKPT_DIR / 'xdata_unified_fp32.pt'
    torch.save({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, v5_fp32_path)

    running_s, running_r = [], []
    step_t0 = time.time()
    for step_i in range(1, TOTAL_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        b_idx_list = rng.sample(range(len(body_tr)), k=min(BATCH_BODY, len(body_tr)))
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
            loss_span = loss_span + F.cross_entropy(cat_l + 0.35 * lpc_dev, y_cat.to(device), label_smoothing=0.05) + 0.7 * F.cross_entropy(asrt_l + 0.50 * lpa_dev, y_asrt.to(device), label_smoothing=0.03)
        if lex_items and step_i % 2 == 1:
            l_sample = rng.sample(lex_items, k=min(48, len(lex_items)))
            l_ids, l_mask, lb, ls, le, lz, ly = collate_lexicon_batch(l_sample, pad_id=pad_id)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'mps')):
                h_lex = model.encode(l_ids.to(device), l_mask.to(device))
            lex_cat_l, _ = model.span_head.forward_span_details(h_lex, lb.to(device), ls.to(device), le.to(device), lz.to(device))
            loss_span = loss_span + 0.25 * F.cross_entropy(lex_cat_l + 0.35 * lpc_dev, ly.to(device), label_smoothing=0.05)
        loss_span.backward()
        running_s.append(float(loss_span.item()))

        r_idx_list = np.random.choice(len(role_tr), size=BATCH_ROLE, replace=True, p=role_sample_probs).tolist()
        r_items = [role_tr[i] for i in r_idx_list]
        r_ids, r_mask, r_zones, r_ht, y2, y1 = collate_role_batch(r_items, pad_id=pad_id, title_dropout_p=0.35, rng=rng)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == 'mps')):
            h_r = model.encode(r_ids.to(device), r_mask.to(device))
        y2_dev, y1_dev = y2.to(device), y1.to(device)
        l2_l, l1_l, cos_l2 = model.role_head(h_r, r_mask.to(device), r_zones.to(device), r_ht.to(device))
        w2_norm = F.normalize(model.role_head.w_l2.float(), dim=-1)
        loss_role = (
            F.cross_entropy(l2_l + 0.45 * lp2_dev, y2_dev, label_smoothing=0.03)
            + 0.5 * F.cross_entropy(l1_l + 0.25 * lp1_dev, y1_dev, label_smoothing=0.02)
            + 0.5 * sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
            + (anchor_weights * (w2_norm - p2_anchor).pow(2).sum(dim=-1)).sum()
            + 0.1 * oot_orthogonality_loss(model.role_head.w_oot)
        )
        loss_role.backward()
        running_r.append(float(loss_role.item()))

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step_i % 100 == 0:
            print(f'  step {step_i}/{TOTAL_STEPS} ({time.time() - step_t0:.1f}s) | loss_s={np.mean(running_s[-50:]):.3f} loss_r={np.mean(running_r[-50:]):.3f}', flush=True)

        if step_i in (250, 500):
            va_l2, va_l1, va_y2, va_y1 = predict_role_logits(model, role_va, pad_id, device)
            r_m = eval_roles_metrics(va_l2, va_l1, va_y2, va_y1, vocab, tail_indices=tail_indices)
            oot_m = eval_oot_rejection(va_l2, va_l1, va_y2, vocab)
            sp_m = eval_chunks_fast(model, body_va[:350], pad_id, device, span_threshold=0.0, lexicon=lexicon)
            combo = 0.45 * r_m['l2_acc'] + 0.15 * oot_m['oot_rejection_recall'] + 0.40 * sp_m['exact_cat_f1']
            print(
                f'[Eval step {step_i}] val_role(L2={r_m["l2_acc"]:.4f}, macF1={r_m["l2_macro_f1"]:.4f}, '
                f'ootRec={oot_m["oot_rejection_recall"]:.4f}, inRet={oot_m["in_taxonomy_retention"]:.4f}) '
                f'| val_span(exactCatF1={sp_m["exact_cat_f1"]:.4f}, asrtAcc={sp_m["matched_assert_acc"]:.4f}) | combo={combo:.4f}',
                flush=True,
            )
            if combo >= best_score - 0.002:
                best_score = max(best_score, combo)
                state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
                torch.save(state, v5_fp32_path)
                torch.save(state, latest_fp32_path)
                print(f'  -> Saved improved v5 checkpoint ({v5_fp32_path.name})', flush=True)

    tokenizer.save_pretrained(str(CKPT_DIR / 'tokenizer'))
    del optimizer, scheduler
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    print(f'[TrainV5] Finished cleanly in {time.time() - t0:.1f}s -> {v5_fp32_path}', flush=True)


if __name__ == '__main__':
    run_v5_training()
