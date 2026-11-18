"""v6 Unified Model Training: Active-Learning Yellow-Zone Optimization + Spherical e-means (arXiv:2611.09501)
- Incorporates +7,044 newly labeled Gemini Decisions boundary examples (train=6,146, val=898)
- Expands DualZoneRoleHead OOT prototype bank (8 -> 24) initialized & maintained via Spherical e-means:
  * Cosine-scheduled Exponential Moving Average (EMA) mini-batch running sum (S_j) & count (N_j) updates
  * Periodic Dead-Cluster Revival via size-proportional donor splitting
- Global Hard-Negative Cross-Family Margin Loss + Bidirectional OOT Margin Loss + Confidence-Tier Weighting
- Multi-task Skill Span & Lexicon extraction replay + harmonic OOT-F1 checkpoint selection
"""
from __future__ import annotations

from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import (
    DualZoneRoleHead,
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

NUM_OOT_PROTOS_V6 = 24


def build_v6_roles_dataset() -> Path:
    base_path = DATA_DIR / 'roles_stratified.jsonl'
    backup_v5 = DATA_DIR / 'roles_stratified_v5_backup.jsonl'
    if not backup_v5.exists():
        shutil.copy2(base_path, backup_v5)
        print(f'[TrainV6] Backed up v5 roles -> {backup_v5.name}', flush=True)

    v6_roles_path = DATA_DIR / 'roles_stratified_v6.jsonl'
    base_rows = load_jsonl(base_path)
    seen_ids = {r['job_id'] for r in base_rows}

    yellow_all = load_jsonl(DATA_DIR / 'decisions_yellow_all_v6.jsonl')
    added = []
    counts = Counter()
    for r in yellow_all:
        if r['split'] not in ('train', 'val'):
            continue
        if r['job_id'] in seen_ids:
            continue
        seen_ids.add(r['job_id'])
        added.append(r)
        counts[(r['split'], r['role_classification_source'])] += 1

    with v6_roles_path.open('w', encoding='utf-8') as f:
        for r in base_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        for r in added:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(
        f'[TrainV6] Built {v6_roles_path.name}: base={len(base_rows)} + added_yellow={len(added)} -> total={len(base_rows) + len(added)} | {dict(counts)}',
        flush=True,
    )
    return v6_roles_path


def spherical_emeans_init(
    z_np: np.ndarray,
    k: int,
    *,
    epochs: int = 5,
    batch_size: int = 256,
    alpha_max: float = 0.50,
    alpha_min: float = 0.05,
    dead_frac: float = 0.20,
    seed: int = 2026,
) -> tuple[np.ndarray, int]:
    """Spherical e-means (arXiv:2611.09501): cosine-annealed EMA mini-batch centroid updates + proportional dead-cluster splitting."""
    rng = np.random.default_rng(seed)
    n, d = z_np.shape
    if n <= k:
        out = np.zeros((k, d), dtype=np.float32)
        out[:n] = z_np
        if n < k:
            extra = rng.standard_normal((k - n, d)).astype(np.float32)
            extra /= np.maximum(1e-8, np.linalg.norm(extra, axis=-1, keepdims=True))
            out[n:] = extra
        return out, 0

    # k-means++ seeding on spherical cosine distance
    centers = np.empty((k, d), dtype=np.float32)
    centers[0] = z_np[int(rng.integers(0, n))]
    closest_sim = z_np @ centers[0]
    for ci in range(1, k):
        dist = np.clip(1.0 - closest_sim, 1e-6, None)
        idx = int(rng.choice(n, p=dist / dist.sum()))
        centers[ci] = z_np[idx]
        closest_sim = np.maximum(closest_sim, z_np @ centers[ci])

    # Initialize EMA state (S_j, N_j) from initial assignment
    init_assign = (z_np @ centers.T).argmax(axis=-1)
    N = np.zeros((k,), dtype=np.float32)
    S = np.zeros((k, d), dtype=np.float32)
    for ci in range(k):
        m = init_assign == ci
        cnt = float(m.sum())
        N[ci] = max(1.0, cnt)
        S[ci] = z_np[m].sum(axis=0) if cnt > 0 else centers[ci].copy()

    steps_per_epoch = max(1, math.ceil(n / batch_size))
    total_steps = epochs * steps_per_epoch
    step = 0
    revivals = 0

    for _ in range(epochs):
        perm = rng.permutation(n)
        for off in range(0, n, batch_size):
            batch = z_np[perm[off:off + batch_size]]
            alpha_t = alpha_min + 0.5 * (alpha_max - alpha_min) * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
            step += 1

            assign = (batch @ centers.T).argmax(axis=-1)
            n_b = np.bincount(assign, minlength=k).astype(np.float32)
            s_b = np.zeros((k, d), dtype=np.float32)
            np.add.at(s_b, assign, batch)

            # Scale batch statistics to dataset scale so N_j tracks expected global cluster size
            scale_factor = float(n) / max(1.0, float(len(batch)))
            N = (1.0 - alpha_t) * N + alpha_t * (n_b * scale_factor)
            S = (1.0 - alpha_t) * S + alpha_t * (s_b * scale_factor)

            norms = np.linalg.norm(S, axis=-1, keepdims=True)
            valid = (norms[:, 0] > 1e-8)
            centers[valid] = S[valid] / norms[valid]

            # Periodic Dead-Cluster Revival via size-proportional splitting
            if step % max(2, steps_per_epoch // 2) == 0:
                mean_n = float(N.mean())
                dead_ids = np.where(N < dead_frac * mean_n)[0]
                for did in dead_ids:
                    weights = np.maximum(0.0, N - mean_n)
                    if weights.sum() <= 1e-6:
                        weights = np.maximum(1e-6, N)
                    weights[did] = 0.0
                    if weights.sum() <= 0.0:
                        continue
                    donor = int(rng.choice(k, p=weights / weights.sum()))
                    noise = rng.standard_normal((d,)).astype(np.float32)
                    noise -= float(noise @ centers[donor]) * centers[donor]
                    noise /= max(1e-8, float(np.linalg.norm(noise)))
                    eps = 0.04
                    c_plus = centers[donor] + eps * noise
                    c_minus = centers[donor] - eps * noise
                    c_plus /= max(1e-8, float(np.linalg.norm(c_plus)))
                    c_minus /= max(1e-8, float(np.linalg.norm(c_minus)))
                    half_n = 0.5 * N[donor]
                    centers[donor] = c_plus
                    centers[did] = c_minus
                    N[donor] = half_n
                    N[did] = half_n
                    S[donor] = half_n * c_plus
                    S[did] = half_n * c_minus
                    revivals += 1

    return centers, revivals


class OnlineSphericalEMeansOOT:
    """Online Spherical e-means tracker keeping all K OOT prototypes alive & tracking encoder drift during fine-tuning."""

    def __init__(self, init_centers: np.ndarray, init_z_oot: np.ndarray, *, seed: int = 2026):
        self.rng = np.random.default_rng(seed)
        self.k, self.d = init_centers.shape
        assign = (init_z_oot @ init_centers.T).argmax(axis=-1)
        self.N = np.zeros((self.k,), dtype=np.float32)
        self.S = np.zeros((self.k, self.d), dtype=np.float32)
        mean_target = max(1.0, len(init_z_oot) / float(self.k))
        for ci in range(self.k):
            m = assign == ci
            cnt = float(m.sum())
            self.N[ci] = cnt if cnt > 0 else 0.5 * mean_target
            self.S[ci] = init_z_oot[m].sum(axis=0) if cnt > 0 else self.N[ci] * init_centers[ci]
        self.total_scale = float(len(init_z_oot))
        self.revivals = 0

    @torch.no_grad()
    def update_and_revive(
        self,
        w_oot_param: torch.nn.Parameter,
        z_oot_batch: torch.Tensor,
        step_i: int,
        total_steps: int,
        *,
        alpha_max: float = 0.12,
        alpha_min: float = 0.015,
        ema_blend: float = 0.25,
        dead_frac: float = 0.18,
        revive_every: int = 50,
    ) -> None:
        w_np = F.normalize(w_oot_param.detach().float(), dim=-1).cpu().numpy()
        # Keep S direction synced with gradient-updated w_oot before incorporating batch EMA
        self.S = self.N[:, None] * w_np

        if z_oot_batch.numel() > 0:
            b_np = z_oot_batch.detach().float().cpu().numpy()
            bsz = len(b_np)
            alpha_t = alpha_min + 0.5 * (alpha_max - alpha_min) * (1.0 + math.cos(math.pi * step_i / max(1, total_steps)))
            assign = (b_np @ w_np.T).argmax(axis=-1)
            n_b = np.bincount(assign, minlength=self.k).astype(np.float32)
            s_b = np.zeros((self.k, self.d), dtype=np.float32)
            np.add.at(s_b, assign, b_np)

            scale_factor = self.total_scale / max(1.0, float(bsz))
            self.N = (1.0 - alpha_t) * self.N + alpha_t * (n_b * scale_factor)
            self.S = (1.0 - alpha_t) * self.S + alpha_t * (s_b * scale_factor)

            norms = np.linalg.norm(self.S, axis=-1, keepdims=True)
            ema_centers = np.where(norms > 1e-8, self.S / np.maximum(1e-8, norms), w_np)
            blended = (1.0 - ema_blend) * w_np + ema_blend * ema_centers
            blended /= np.maximum(1e-8, np.linalg.norm(blended, axis=-1, keepdims=True))
            w_np = blended

        if step_i % revive_every == 0 and step_i <= int(0.85 * total_steps):
            mean_n = float(self.N.mean())
            dead_ids = np.where(self.N < dead_frac * mean_n)[0]
            for did in dead_ids:
                weights = np.maximum(0.0, self.N - mean_n)
                weights[did] = 0.0
                if weights.sum() <= 1e-6:
                    continue
                donor = int(self.rng.choice(self.k, p=weights / weights.sum()))
                noise = self.rng.standard_normal((self.d,)).astype(np.float32)
                noise -= float(noise @ w_np[donor]) * w_np[donor]
                noise /= max(1e-8, float(np.linalg.norm(noise)))
                eps = 0.035
                c_plus = w_np[donor] + eps * noise
                c_minus = w_np[donor] - eps * noise
                c_plus /= max(1e-8, float(np.linalg.norm(c_plus)))
                c_minus /= max(1e-8, float(np.linalg.norm(c_minus)))
                half_n = 0.5 * self.N[donor]
                w_np[donor] = c_plus
                w_np[did] = c_minus
                self.N[donor] = half_n
                self.N[did] = half_n
                self.S[donor] = half_n * c_plus
                self.S[did] = half_n * c_minus
                self.revivals += 1

        w_oot_param.copy_(torch.from_numpy(w_np).to(w_oot_param.device))


def compute_fused_z(rh: DualZoneRoleHead, h: torch.Tensor, attention_mask: torch.Tensor, zone_ids: torch.Tensor, has_title: torch.Tensor) -> torch.Tensor:
    hf = h.float()
    attn = attention_mask.bool()
    title_mask = attn & (zone_ids == 1) & (has_title[:, None] > 0.5)
    body_mask = attn & ((zone_ids == 2) | (zone_ids == 3))
    body_mask = body_mask | (attn & ~body_mask.any(dim=1, keepdim=True))
    t_f = title_mask.unsqueeze(-1).float()
    v_title = ((hf * t_f).sum(dim=1) / t_f.sum(dim=1).clamp(min=1.0)) * (has_title[:, None] > 0.5).float()
    scores = rh.attn_scorer(hf).masked_fill(~body_mask.unsqueeze(-1), -1e4)
    weights = torch.softmax(scores, dim=1)
    v_body = torch.einsum('blh,bln->bnh', hf, weights).reshape(hf.size(0), rh.hidden_size * 2)
    v_cls = hf[:, 0, :]
    joint = torch.cat([v_title, v_body, v_cls, has_title.float().unsqueeze(-1)], dim=-1)
    return F.normalize(rh.fusion(joint), dim=-1)


@torch.no_grad()
def extract_role_z_embeddings(model: XDataMacUnifiedModel, items: list[dict], pad_id: int, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    zs = []
    for off in range(0, len(items), batch_size):
        batch = items[off:off + batch_size]
        ids, mask, zones, ht, _, _ = collate_role_batch(batch, pad_id=pad_id, title_dropout_p=0.0, rng=None)
        ids_d, mask_d, zones_d, ht_d = ids.to(device), mask.to(device), zones.to(device), ht.to(device)
        h = model.encode(ids_d, mask_d)
        z = compute_fused_z(model.role_head, h, mask_d, zones_d, ht_d)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


def hard_confusion_margin_loss(cos_l2: torch.Tensor, y_l2: torch.Tensor, num_in_tax: int, *, margin: float = 0.20) -> torch.Tensor:
    valid = y_l2 < num_in_tax
    if not valid.any():
        return cos_l2.new_zeros(())
    y_v = y_l2[valid]
    c_v = cos_l2[valid]
    arange = torch.arange(c_v.size(0), device=c_v.device)
    pos_cos = c_v[arange, y_v]
    neg_mask = torch.ones_like(c_v, dtype=torch.bool)
    neg_mask[arange, y_v] = False
    neg_cos = c_v.masked_fill(~neg_mask, -1e4)
    top3_neg = neg_cos.topk(k=min(3, num_in_tax - 1), dim=-1).values
    top1_loss = F.relu(margin - (pos_cos - top3_neg[:, 0]))
    top3_loss = F.relu((margin - 0.04) - (pos_cos[:, None] - top3_neg)).mean(dim=-1)
    return (0.65 * top1_loss + 0.35 * top3_loss).mean()


def bidirectional_oot_margin_loss(
    cos_l2: torch.Tensor,
    cos_oot_max: torch.Tensor,
    y_l2: torch.Tensor,
    sample_weights: torch.Tensor,
    num_in_tax: int,
    *,
    oot_margin: float = 0.16,
    pos_margin: float = 0.16,
) -> torch.Tensor:
    oot_mask = y_l2 == num_in_tax
    pos_mask = y_l2 < num_in_tax
    loss = cos_l2.new_zeros(())
    if oot_mask.any():
        max_in_cos = cos_l2[oot_mask].max(dim=-1).values
        l_oot = F.relu(oot_margin - (cos_oot_max[oot_mask] - max_in_cos)) * sample_weights[oot_mask]
        loss = loss + l_oot.mean()
    if pos_mask.any():
        y_p = y_l2[pos_mask]
        c_p = cos_l2[pos_mask]
        pos_cos = c_p[torch.arange(c_p.size(0), device=c_p.device), y_p]
        l_pos = F.relu(pos_margin - (pos_cos - cos_oot_max[pos_mask])) * sample_weights[pos_mask]
        loss = loss + 0.6 * l_pos.mean()
    return loss


def _harmonic(a: float, b: float) -> float:
    return (2.0 * a * b) / max(1e-8, a + b)


def run_v6_training():
    device = get_device()
    rng = random.Random(2026)
    torch.manual_seed(2026)
    np.random.seed(2026)

    v6_roles_path = build_v6_roles_dataset()
    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR / 'tokenizer') if (CKPT_DIR / 'tokenizer').exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    t0 = time.time()
    role_rows = load_jsonl(v6_roles_path)
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')

    l2_map, l1_map = vocab['l2_to_idx'], vocab['l1_to_idx']
    tr_meta: list[tuple[bool, float, float]] = []
    va_is_yellow: list[bool] = []

    for r in role_rows:
        is_oot = (r['role_id'] == 'unknown' and r['role_family'] == 'unknown')
        if not is_oot and (r['role_id'] not in l2_map or r['role_family'] not in l1_map):
            continue
        src = str(r.get('role_classification_source') or '')
        is_y6 = src.startswith('decisions_v6_')
        is_silver = src.endswith('_silver85')
        if r['split'] == 'train':
            w = 0.65 if is_silver else 1.0
            sm = 0.08 if is_silver else 0.03
            tr_meta.append((is_y6, w, sm))
        elif r['split'] == 'val':
            va_is_yellow.append(is_y6)

    role_splits = prepare_role_features(role_rows, tokenizer, vocab, max_len=MAX_LEN)
    body_chunks = prepare_body_chunks(body_rows, tokenizer, max_len=MAX_LEN)
    lex_items = prepare_lexicon_items(lexicon, tokenizer)

    role_tr, role_va = role_splits['train'], role_splits['val']
    assert len(role_tr) == len(tr_meta)
    assert len(role_va) == len(va_is_yellow)
    for item, (is_y6, w, sm) in zip(role_tr, tr_meta):
        item['sample_weight'] = w
        item['smooth'] = sm
        item['is_y6'] = is_y6

    role_va_yellow = [x for x, flg in zip(role_va, va_is_yellow) if flg]

    body_tr_full, body_va = body_chunks['train'], body_chunks['val']
    pos_tr = [c for c in body_tr_full if c['spans']]
    neg_tr = [c for c in body_tr_full if not c['spans']]
    neg_keep = rng.sample(neg_tr, k=min(len(neg_tr), max(400, int(0.40 * len(neg_tr)))))
    body_tr = pos_tr + neg_keep
    rng.shuffle(body_tr)

    num_l2_tax = len(vocab['l2_labels'])
    num_l1_tax = len(vocab['l1_labels'])
    role_counts_arr, log_prior_l2, log_prior_l1, log_prior_cat, log_prior_asrt = compute_priors(
        role_tr, body_tr, num_l2_tax, num_l1_tax
    )
    tail_indices = sorted(range(num_l2_tax), key=lambda i: role_counts_arr[i])[:15]
    sibling_mask = build_sibling_mask(vocab['parent_l1_idx'], device=device)

    print(
        f'[TrainV6] Prepared in {time.time() - t0:.1f}s | '
        f'Roles(tr={len(role_tr)} [y6={sum(m[0] for m in tr_meta)}], va={len(role_va)} [va_yellow={len(role_va_yellow)}]) | '
        f'BodyChunks(tr={len(body_tr)}, va={len(body_va)})',
        flush=True,
    )

    model = XDataMacUnifiedModel(BACKBONE, num_l2=num_l2_tax, num_l1=num_l1_tax)
    p2_init, _, _ = encode_prototypes(model.to(device), tokenizer, vocab, device)

    warm_ckpt = CKPT_DIR / 'xdata_unified_fp32_v5.pt'
    slim_ckpt = CKPT_DIR / 'xdata_unified_v5_trainable.pt'
    if warm_ckpt.exists():
        sd_v5 = torch.load(warm_ckpt, map_location='cpu', weights_only=True)
        model.load_state_dict(sd_v5, strict=True)
    elif slim_ckpt.exists():
        sd_v5 = torch.load(slim_ckpt, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(sd_v5, strict=False)
        assert set(missing) <= {'encoder.embeddings.word_embeddings.weight'} and not unexpected, f'Bad slim ckpt: missing={missing}, unexpected={unexpected}'
    else:
        raise FileNotFoundError(f'Missing v5 checkpoint: {warm_ckpt} or {slim_ckpt}')
    model.to(device)
    print(f'[TrainV6] Warm-started on device={device} ({torch.cuda.get_device_name(0) if device.type == "cuda" else device.type})', flush=True)

    # Expand w_oot: 8 -> 24 via Spherical e-means + online tracker
    oot_tr_items = [x for x in role_tr if x['y_l2'] == num_l2_tax]
    print(f'[TrainV6 e-means] Extracting embeddings for {len(oot_tr_items)} OOT training items...', flush=True)
    z_oot = extract_role_z_embeddings(model, oot_tr_items, pad_id=pad_id, device=device)
    old_w_oot = F.normalize(model.role_head.w_oot.detach().cpu().float(), dim=-1).numpy()
    max_sim_old = (z_oot @ old_w_oot.T).max(axis=-1)
    uncovered = z_oot[max_sim_old < 0.65]
    if len(uncovered) < NUM_OOT_PROTOS_V6 - 8:
        uncovered = z_oot

    new_oot_centers, init_revivals = spherical_emeans_init(
        uncovered,
        k=NUM_OOT_PROTOS_V6 - 8,
        epochs=5,
        batch_size=256,
        alpha_max=0.50,
        alpha_min=0.05,
        seed=2026,
    )
    expanded_w_oot = np.concatenate([old_w_oot, new_oot_centers], axis=0)
    emeans_tracker = OnlineSphericalEMeansOOT(expanded_w_oot, z_oot, seed=2026)

    with torch.no_grad():
        new_head = DualZoneRoleHead(
            hidden_size=model.encoder.config.hidden_size,
            num_l2=num_l2_tax,
            num_l1=num_l1_tax,
            num_oot_protos=NUM_OOT_PROTOS_V6,
        ).to(device)
        new_head.attn_scorer.load_state_dict(model.role_head.attn_scorer.state_dict())
        new_head.fusion.load_state_dict(model.role_head.fusion.state_dict())
        new_head.w_l2.copy_(model.role_head.w_l2.data)
        new_head.w_l1.copy_(model.role_head.w_l1.data)
        new_head.w_oot.copy_(torch.from_numpy(expanded_w_oot).to(device))
        new_head.log_scale_l2.copy_(model.role_head.log_scale_l2.data)
        new_head.log_scale_l1.copy_(model.role_head.log_scale_l1.data)
        model.role_head = new_head

    print(
        f'[TrainV6 e-means] Initialized {NUM_OOT_PROTOS_V6} OOT prototypes (uncovered={len(uncovered)}/{len(z_oot)}, '
        f'init_revivals={init_revivals}, cluster_N=[min={emeans_tracker.N.min():.1f}, max={emeans_tracker.N.max():.1f}])',
        flush=True,
    )

    p2_anchor = p2_init.to(device)
    anchor_weights = torch.tensor([0.03 / math.sqrt(n + 1.0) for n in role_counts_arr[:num_l2_tax]], dtype=torch.float32, device=device)
    lp2_dev = log_prior_l2.to(device)
    lp1_dev = log_prior_l1.to(device)
    lpc_dev = log_prior_cat.to(device)
    lpa_dev = log_prior_asrt.to(device)

    role_sample_probs = np.array(
        [
            (2.2 if x['is_y6'] else 1.0) * float(x['sample_weight']) / math.sqrt(max(1.0, role_counts_arr[x['y_l2']]))
            for x in role_tr
        ],
        dtype=np.float64,
    )
    role_sample_probs /= role_sample_probs.sum()

    TOTAL_STEPS = 1400
    BATCH_BODY = 14
    BATCH_ROLE = 24
    model.encoder.embeddings.word_embeddings.requires_grad_(False)

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.span_head.parameters()) + list(model.role_head.parameters())
    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': 1.8e-5, 'weight_decay': 0.01},
        {'params': head_params, 'lr': 8.0e-5, 'weight_decay': 0.01},
    ])
    warmup = 80
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, TOTAL_STEPS - warmup)))),
    )

    def _eval_and_score(tag: str) -> float:
        va_l2, va_l1, va_y2, va_y1 = predict_role_logits(model, role_va, pad_id, device)
        r_m = eval_roles_metrics(va_l2, va_l1, va_y2, va_y1, vocab, tail_indices=tail_indices)
        oot_m = eval_oot_rejection(va_l2, va_l1, va_y2, vocab)

        yv_l2, yv_l1, yv_y2, yv_y1 = predict_role_logits(model, role_va_yellow, pad_id, device)
        yr_m = eval_roles_metrics(yv_l2, yv_l1, yv_y2, yv_y1, vocab)
        yoot_m = eval_oot_rejection(yv_l2, yv_l1, yv_y2, vocab)

        sp_m = eval_chunks_fast(model, body_va[:300], pad_id, device, span_threshold=0.0, lexicon=lexicon)
        all_oot_f1 = _harmonic(oot_m['oot_rejection_recall'], oot_m['in_taxonomy_retention'])
        yel_oot_f1 = _harmonic(yoot_m['oot_rejection_recall'], yoot_m['in_taxonomy_retention'])
        combo = (
            0.28 * r_m['l2_acc']
            + 0.28 * yr_m['l2_acc']
            + 0.12 * all_oot_f1
            + 0.14 * yel_oot_f1
            + 0.18 * sp_m['exact_cat_f1']
        )
        active_oot = int((emeans_tracker.N >= 0.18 * float(emeans_tracker.N.mean())).sum())
        print(
            f'[{tag}] all_val(L2={r_m["l2_acc"]:.4f}, macF1={r_m["l2_macro_f1"]:.4f}, ootRec={oot_m["oot_rejection_recall"]:.4f}, inRet={oot_m["in_taxonomy_retention"]:.4f}, ootF1={all_oot_f1:.4f}) '
            f'| yellow_val(L2={yr_m["l2_acc"]:.4f}, ootRec={yoot_m["oot_rejection_recall"]:.4f}, inRet={yoot_m["in_taxonomy_retention"]:.4f}, ootF1={yel_oot_f1:.4f}) '
            f'| span(exactCatF1={sp_m["exact_cat_f1"]:.4f}, asrtAcc={sp_m["matched_assert_acc"]:.4f}) '
            f'| emeans(active={active_oot}/{NUM_OOT_PROTOS_V6}, revivals={emeans_tracker.revivals}) | combo={combo:.4f}',
            flush=True,
        )
        return combo

    best_score = _eval_and_score('Baseline v5+24OOT-emeans')
    v6_fp32_path = CKPT_DIR / 'xdata_unified_fp32_v6.pt'
    v6_slim_path = CKPT_DIR / 'xdata_unified_v6_trainable.pt'
    init_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    torch.save(init_state, v6_fp32_path)
    torch.save({k: v for k, v in init_state.items() if k != 'encoder.embeddings.word_embeddings.weight'}, v6_slim_path)
    del init_state

    amp_enabled = device.type in ('cuda', 'mps')
    amp_dtype = torch.float16 if device.type == 'cuda' else torch.bfloat16
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    running_s, running_r = [], []
    step_t0 = time.time()
    for step_i in range(1, TOTAL_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # 1. Multi-task Span + Lexicon replay
        b_idx_list = rng.sample(range(len(body_tr)), k=min(BATCH_BODY, len(body_tr)))
        b_items = [body_tr[i] for i in b_idx_list]
        ids, mask, _, bmask, _, y_sb, y_bio, span_t = collate_body_batch(b_items, pad_id=pad_id)
        sb_idx, ss_idx, se_idx, sz_idx, ca_idx, y_cat, y_asrt = span_t
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            h_b = model.encode(ids.to(device), mask.to(device))
        sp_scores, bio_logits = model.span_head.forward_proposal(h_b.float(), mask.to(device), bmask.to(device))
        loss_span = global_pointer_binary_loss(y_sb.to(device), sp_scores) + 0.5 * F.cross_entropy(bio_logits.view(-1, 3), y_bio.to(device).view(-1), ignore_index=-100)
        if sb_idx.numel() > 0:
            cat_l, asrt_l = model.span_head.forward_span_details(
                h_b.float(), sb_idx.to(device), ss_idx.to(device), se_idx.to(device), sz_idx.to(device), ca_idx.to(device),
            )
            loss_span = loss_span + F.cross_entropy(cat_l + 0.35 * lpc_dev, y_cat.to(device), label_smoothing=0.05) + 0.7 * F.cross_entropy(asrt_l + 0.50 * lpa_dev, y_asrt.to(device), label_smoothing=0.03)
        if lex_items and step_i % 2 == 1:
            l_sample = rng.sample(lex_items, k=min(48, len(lex_items)))
            l_ids, l_mask, lb, ls, le, lz, ly = collate_lexicon_batch(l_sample, pad_id=pad_id)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                h_lex = model.encode(l_ids.to(device), l_mask.to(device))
            lex_cat_l, _ = model.span_head.forward_span_details(h_lex.float(), lb.to(device), ls.to(device), le.to(device), lz.to(device))
            loss_span = loss_span + 0.25 * F.cross_entropy(lex_cat_l + 0.35 * lpc_dev, ly.to(device), label_smoothing=0.05)
        scaler.scale(0.75 * loss_span).backward()
        running_s.append(float(loss_span.item()))

        # 2. Role Classification + Hard-Negative Margin + Bidirectional OOT Margin
        r_idx_list = np.random.choice(len(role_tr), size=BATCH_ROLE, replace=True, p=role_sample_probs).tolist()
        r_items = [role_tr[i] for i in r_idx_list]
        r_ids, r_mask, r_zones, r_ht, y2, y1 = collate_role_batch(r_items, pad_id=pad_id, title_dropout_p=0.30, rng=rng)
        sample_w = torch.tensor([float(it['sample_weight']) for it in r_items], dtype=torch.float32, device=device)

        r_ids_d, r_mask_d, r_zones_d, r_ht_d = r_ids.to(device), r_mask.to(device), r_zones.to(device), r_ht.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            h_r = model.encode(r_ids_d, r_mask_d)
        y2_dev, y1_dev = y2.to(device), y1.to(device)
        l2_l, l1_l, cos_l2 = model.role_head(h_r.float(), r_mask_d, r_zones_d, r_ht_d)

        scale_l2 = model.role_head.log_scale_l2.float().exp().clamp(max=64.0)
        cos_oot_max = l2_l[:, num_l2_tax] / scale_l2

        ce_l2_per = F.cross_entropy(l2_l + 0.40 * lp2_dev, y2_dev, reduction='none', label_smoothing=0.04)
        ce_l1_per = F.cross_entropy(l1_l + 0.25 * lp1_dev, y1_dev, reduction='none', label_smoothing=0.02)
        ce_loss = (ce_l2_per * sample_w).mean() + 0.5 * (ce_l1_per * sample_w).mean()

        w2_norm = F.normalize(model.role_head.w_l2.float(), dim=-1)
        loss_role = (
            ce_loss
            + 0.35 * sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
            + 0.45 * hard_confusion_margin_loss(cos_l2, y2_dev, num_l2_tax, margin=0.20)
            + 0.55 * bidirectional_oot_margin_loss(cos_l2, cos_oot_max, y2_dev, sample_w, num_l2_tax, oot_margin=0.16, pos_margin=0.16)
            + (anchor_weights * (w2_norm - p2_anchor).pow(2).sum(dim=-1)).sum()
            + 0.08 * oot_orthogonality_loss(model.role_head.w_oot)
        )
        scaler.scale(loss_role).backward()
        running_r.append(float(loss_role.item()))

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # 3. Online Spherical e-means EMA + Dead-Cluster Revival on OOT prototypes
        oot_b_mask = y2_dev == num_l2_tax
        with torch.no_grad():
            z_oot_b = compute_fused_z(model.role_head, h_r.detach(), r_mask_d, r_zones_d, r_ht_d)[oot_b_mask] if oot_b_mask.any() else h_r.new_empty((0, model.role_head.hidden_size))
            emeans_tracker.update_and_revive(model.role_head.w_oot, z_oot_b, step_i, TOTAL_STEPS)

        if step_i % 100 == 0:
            active_oot = int((emeans_tracker.N >= 0.18 * float(emeans_tracker.N.mean())).sum())
            print(
                f'  step {step_i}/{TOTAL_STEPS} ({time.time() - step_t0:.1f}s) | '
                f'loss_s={np.mean(running_s[-50:]):.3f} loss_r={np.mean(running_r[-50:]):.3f} | '
                f'emeans_active={active_oot}/{NUM_OOT_PROTOS_V6} revivals={emeans_tracker.revivals}',
                flush=True,
            )

        if step_i in (350, 700, 1050, 1400):
            combo = _eval_and_score(f'Eval step {step_i}')
            if combo >= best_score:
                best_score = combo
                state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
                torch.save(state, v6_fp32_path)
                torch.save({k: v for k, v in state.items() if k != 'encoder.embeddings.word_embeddings.weight'}, v6_slim_path)
                print(f'  -> Saved improved v6 checkpoint ({v6_fp32_path.name}, combo={combo:.4f})', flush=True)

    del optimizer, scheduler
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    print(f'[TrainV6] COMPLETE in {time.time() - t0:.1f}s | best_combo={best_score:.4f} -> {v6_fp32_path}', flush=True)


if __name__ == '__main__':
    run_v6_training()
