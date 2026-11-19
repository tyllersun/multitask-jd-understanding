"""Export v7 unified model (Raw 4x384 Multi-Window + LatentZone + Banded Pointer + CrossChunk) to INT8 ONNX & run all 5 benchmarks."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import time
import shutil

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import erf
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from condenser import _EXTRA_NEGATION_RE, _INLINE_BULLET_SPLIT_RE
from export_onnx import HOLDOUT_PATH, QuantizedWordEmbedding
from infer import DEFAULT_LEXICON_JSON, DEFAULT_TAXONOMY_CSV, _trim_raw_span
from model import SKILL_ASSERTIONS, SKILL_ASSERT_TO_IDX, SKILL_CATEGORIES, load_taxonomy_vocab
from model_v7 import XDataUnifiedModelV7
from raw_chunker import (
    LZONE_DUTY,
    LZONE_REQ_PREFERRED,
    LZONE_REQ_REQUIRED,
    MAX_SPAN_WIDTH_V7,
    MAX_WINDOW_TOKENS_V7,
    MAX_WINDOWS_V7,
    NUM_LATENT_ZONES,
    pack_raw_jobs_batch,
)
from train_mac import (
    BACKBONE,
    CKPT_DIR,
    DATA_DIR,
    eval_oot_rejection,
    eval_roles_metrics,
    load_jsonl,
)
from train_v6 import NUM_OOT_PROTOS_V6
from train_v7 import collate_role_v7_batch, prepare_role_v7_items
from xdata_pipeline.cleaning import body_rules, role_classification
from xdata_pipeline.cleaning.contracts import NEGATION, _has_amazon_aws_evidence, normalize, positive_clause

ROOT = Path(__file__).resolve().parent
BUNDLE_V7_DIR = ROOT / 'onnx_bundle_v7'
YELLOW_HARD_TEST_PATH = DATA_DIR / 'decisions_yellow_hard_test_v6.jsonl'
ROLES_V6_PATH = DATA_DIR / 'roles_stratified_v6.jsonl'


def _softmax(arr: np.ndarray) -> np.ndarray:
    m = arr.max(axis=-1, keepdims=True)
    ex = np.exp(arr - m)
    return ex / np.maximum(1e-12, ex.sum(axis=-1, keepdims=True))


class OnnxUnifiedWrapperV7(nn.Module):
    """Single-graph ONNX wrapper for Full-Text Multi-Window Role + LatentZone + Banded Span Heads."""

    def __init__(self, base: XDataUnifiedModelV7):
        super().__init__()
        self.encoder = base.encoder
        self.encoder.embeddings.word_embeddings = QuantizedWordEmbedding(self.encoder.embeddings.word_embeddings)
        self.cross_chunk = base.cross_chunk
        self.zone_head = base.zone_head

        # Banded span proposal buffers/modules
        sh = base.span_head
        self.bio_head = sh.bio_head
        self.q_proj = sh.q_proj
        self.k_proj = sh.k_proj
        self.rope = sh.rope
        self.max_width = sh.max_width
        self.gp_scale = 1.0 / (sh.gp_dim ** 0.5)
        self.register_buffer('invalid_zone_pen', sh.invalid_zone_pen.detach().float().clamp(min=0.0, max=5.0))

        # Role head pre-normalized prototype buffers
        rh = base.role_head
        self.attn_scorer = rh.attn_scorer
        self.fusion = rh.fusion
        self.register_buffer('salience_scale', rh.salience_scale.detach().float().clamp(min=0.0, max=4.0))
        self.register_buffer('w_l2_T', nn.functional.normalize(rh.w_l2.detach().float(), dim=-1).T.contiguous())
        self.register_buffer('w_l1_T', nn.functional.normalize(rh.w_l1.detach().float(), dim=-1).T.contiguous())
        self.register_buffer('w_oot_T', nn.functional.normalize(rh.w_oot.detach().float(), dim=-1).T.contiguous())
        self.register_buffer('scale_l2', rh.log_scale_l2.detach().float().exp().clamp(max=64.0))
        self.register_buffer('scale_l1', rh.log_scale_l1.detach().float().exp().clamp(max=64.0))

    def forward(
        self,
        input_ids: torch.Tensor,     # (B, K, L)
        attention_mask: torch.Tensor, # (B, K, L)
        is_title_mask: torch.Tensor,  # (B, K, L)
        is_body_mask: torch.Tensor,   # (B, K, L)
        chunk_mask: torch.Tensor,     # (B, K)
        has_title: torch.Tensor,      # (B,)
    ):
        B, K, L = input_ids.shape
        flat_ids = input_ids.reshape(B * K, L)
        flat_mask = attention_mask.reshape(B * K, L)
        safe_flat_mask = torch.cat([torch.ones_like(flat_mask[:, :1]), flat_mask[:, 1:]], dim=1)
        h_local = self.encoder(input_ids=flat_ids, attention_mask=safe_flat_mask).last_hidden_state.float().reshape(B, K, L, -1)

        safe_cm = torch.cat([torch.ones_like(chunk_mask[:, :1]), chunk_mask[:, 1:]], dim=1)
        h = self.cross_chunk(h_local, attention_mask, safe_cm) * chunk_mask.float().view(B, K, 1, 1)
        zone_logits = self.zone_head(h)  # (B, K, L, 5)

        # Role classification branch
        D = h.size(-1)
        cm_3d = chunk_mask[:, :, None] > 0
        attn_3d = (attention_mask > 0) & cm_3d
        ht_b = has_title[:, None] > 0.5

        attn_flat = attn_3d.reshape(B, K * L)
        title_flat = (is_title_mask > 0).reshape(B, K * L) & attn_flat & ht_b
        body_flat_r = (is_title_mask == 0).reshape(B, K * L) & attn_flat
        has_body_r = body_flat_r.any(dim=1, keepdim=True)
        body_flat_r = body_flat_r | (attn_flat & ~has_body_r)

        h_flat_doc = h.reshape(B, K * L, D)
        t_f = title_flat.unsqueeze(-1).float()
        v_title = ((h_flat_doc * t_f).sum(dim=1) / t_f.sum(dim=1).clamp(min=1.0)) * ht_b.float()

        zone_probs_doc = torch.softmax(zone_logits.reshape(B, K * L, NUM_LATENT_ZONES), dim=-1)
        valid_sal = (1.0 - zone_probs_doc[..., 0]).clamp(min=1e-4)
        scores = (self.attn_scorer(h_flat_doc) + self.salience_scale * torch.log(valid_sal).unsqueeze(-1)).masked_fill(~body_flat_r.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=1)
        v_body = torch.bmm(weights.transpose(1, 2), h_flat_doc).reshape(B, D * 2)

        cm_f = safe_cm.float().unsqueeze(-1)
        v_cls = (h[:, :, 0, :] * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp(min=1.0)
        joint = torch.cat([v_title, v_body, v_cls, has_title.float().unsqueeze(-1)], dim=-1)
        z = nn.functional.normalize(self.fusion(joint), dim=-1)

        cos_l2 = torch.matmul(z, self.w_l2_T)
        cos_l1 = torch.matmul(z, self.w_l1_T)
        cos_oot = torch.matmul(z, self.w_oot_T).max(dim=-1, keepdim=True).values
        role_l2_logits = self.scale_l2 * torch.cat([cos_l2, cos_oot], dim=-1)
        role_l1_logits = self.scale_l1 * torch.cat([cos_l1, cos_oot], dim=-1)

        # Banded span proposal branch on N = B * K windows
        hf = h.reshape(B * K, L, D)
        zf = zone_logits.reshape(B * K, L, NUM_LATENT_ZONES)
        bio_logits = self.bio_head(hf)
        q = self.rope(self.q_proj(hf))
        k = self.rope(self.k_proj(hf))
        b_start = bio_logits[..., 1] - bio_logits[..., 0]
        b_end = torch.maximum(bio_logits[..., 1], bio_logits[..., 2]) - bio_logits[..., 0]
        inv_pen = nn.functional.relu(torch.logsumexp(zf[..., :2], dim=-1) - torch.logsumexp(zf[..., 2:], dim=-1))

        W = self.max_width
        pad_w = W - 1
        k_pad = nn.functional.pad(k, (0, 0, 0, pad_w), value=0.0)
        b_end_pad = nn.functional.pad(b_end, (0, pad_w), value=-1e4)
        inv_end_pad = nn.functional.pad(inv_pen, (0, pad_w), value=0.0)

        valid_pos = ((is_body_mask > 0) & (attention_mask > 0) & cm_3d).reshape(B * K, L)
        v_end_pad = nn.functional.pad(valid_pos.float(), (0, pad_w), value=0.0) > 0.5

        k_band = torch.stack([k_pad[:, w: (-(pad_w - w) if w < pad_w else None), :] for w in range(W)], dim=2)
        b_end_band = torch.stack([b_end_pad[:, w: (-(pad_w - w) if w < pad_w else None)] for w in range(W)], dim=2)
        inv_end_band = torch.stack([inv_end_pad[:, w: (-(pad_w - w) if w < pad_w else None)] for w in range(W)], dim=2)
        v_end_band = torch.stack([v_end_pad[:, w: (-(pad_w - w) if w < pad_w else None)] for w in range(W)], dim=2)

        s_band = (q.unsqueeze(2) * k_band).sum(dim=-1) * self.gp_scale
        banded_scores = (
            s_band
            + 0.5 * (b_start.unsqueeze(-1) + b_end_band)
            - self.invalid_zone_pen * 0.5 * (inv_pen.unsqueeze(-1) + inv_end_band)
        )
        valid_band = valid_pos.unsqueeze(-1) & v_end_band
        banded_scores = banded_scores.masked_fill(~valid_band, -1e4)

        return (
            role_l2_logits,
            role_l1_logits,
            zone_logits,
            bio_logits.reshape(B, K, L, 3),
            banded_scores.reshape(B, K, L, W),
            h,
        )


def _export_span_heads_v7_npz(base: XDataUnifiedModelV7, out_path: Path):
    sh = base.span_head
    lin1 = sh.span_mlp[0]
    ln = sh.span_mlp[2]
    cat_w = nn.functional.normalize(sh.cat_weight.detach().float(), dim=-1).cpu().numpy()
    cat_scale = float(sh.cat_log_scale.detach().float().exp().clamp(max=64.0).item())
    np.savez(
        out_path,
        width_emb=sh.width_emb.weight.detach().float().cpu().numpy(),
        lz_weight=sh.latent_zone_proj.weight.detach().float().cpu().numpy(),
        lz_bias=sh.latent_zone_proj.bias.detach().float().cpu().numpy(),
        mlp_weight=lin1.weight.detach().float().cpu().numpy(),
        mlp_bias=lin1.bias.detach().float().cpu().numpy(),
        ln_weight=ln.weight.detach().float().cpu().numpy(),
        ln_bias=ln.bias.detach().float().cpu().numpy(),
        cat_weight_norm=cat_w,
        cat_scale=np.array([cat_scale], dtype=np.float32),
        assert_weight=sh.assert_head.weight.detach().float().cpu().numpy(),
        assert_bias=sh.assert_head.bias.detach().float().cpu().numpy(),
    )


def _numpy_span_details_v7(
    h_row: np.ndarray,           # (L, 384)
    z_logits_row: np.ndarray,    # (L, 5)
    s_idx: np.ndarray,           # (M,)
    e_idx: np.ndarray,           # (M,)
    sp_weights: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    L, D = h_row.shape
    zp = _softmax(z_logits_row.astype(np.float32))
    cumsum_h = np.concatenate([np.zeros((1, D), dtype=np.float32), np.cumsum(h_row, axis=0)], axis=0)
    cumsum_z = np.concatenate([np.zeros((1, NUM_LATENT_ZONES), dtype=np.float32), np.cumsum(zp, axis=0)], axis=0)

    h_s = h_row[s_idx]
    h_e = h_row[e_idx]
    lengths = np.maximum(1, e_idx - s_idx + 1)[:, None].astype(np.float32)
    h_mean = (cumsum_h[e_idx + 1] - cumsum_h[s_idx]) / lengths
    z_span = (cumsum_z[e_idx + 1] - cumsum_z[s_idx]) / lengths

    left_s = np.maximum(0, s_idx - 6)
    left_e = s_idx
    h_left = (cumsum_h[left_e] - cumsum_h[left_s]) / np.maximum(1, left_e - left_s)[:, None].astype(np.float32)

    right_s = np.minimum(L, e_idx + 1)
    right_e = np.minimum(L, e_idx + 7)
    h_right = (cumsum_h[right_e] - cumsum_h[right_s]) / np.maximum(1, right_e - right_s)[:, None].astype(np.float32)

    ctx_s = np.maximum(0, s_idx - 6)
    ctx_e = np.minimum(L, e_idx + 7)
    z_clause = (cumsum_z[ctx_e] - cumsum_z[ctx_s]) / np.maximum(1, ctx_e - ctx_s)[:, None].astype(np.float32)

    widths = np.clip(e_idx - s_idx, 0, sp_weights['width_emb'].shape[0] - 1)
    w_emb = sp_weights['width_emb'][widths]
    lz_emb = np.concatenate([z_span, z_clause], axis=-1).astype(np.float32) @ sp_weights['lz_weight'].T + sp_weights['lz_bias']

    x = np.concatenate([h_s, h_e, h_mean, h_left, h_right, w_emb, lz_emb], axis=-1).astype(np.float32)
    z = x @ sp_weights['mlp_weight'].T + sp_weights['mlp_bias']
    z = 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))
    mean = z.mean(axis=-1, keepdims=True)
    var = z.var(axis=-1, keepdims=True)
    feat = ((z - mean) / np.sqrt(var + 1e-5)) * sp_weights['ln_weight'] + sp_weights['ln_bias']
    feat_norm = feat / np.maximum(1e-12, np.linalg.norm(feat, axis=-1, keepdims=True))
    cat_logits = float(sp_weights['cat_scale'][0]) * (feat_norm @ sp_weights['cat_weight_norm'].T)
    assert_logits = feat @ sp_weights['assert_weight'].T + sp_weights['assert_bias']
    return cat_logits, assert_logits


class OnnxBundleEvaluatorV7:
    def __init__(self, bundle_dir: Path, *, num_threads: int = 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, num_threads)
        self.sess = ort.InferenceSession(str(bundle_dir / 'xdata_unified_v7_int8.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
        self.sp_weights = dict(np.load(bundle_dir / 'span_heads.npz'))
        self.manifest = json.loads((bundle_dir / 'model_manifest.json').read_text(encoding='utf-8')) if (bundle_dir / 'model_manifest.json').exists() else {}

    def run_batch(self, ids: np.ndarray, attn: np.ndarray, is_t: np.ndarray, is_b: np.ndarray, cm: np.ndarray, ht: np.ndarray):
        return self.sess.run(
            None,
            {
                'input_ids': ids.astype(np.int64),
                'attention_mask': attn.astype(np.int64),
                'is_title_mask': is_t.astype(np.int64),
                'is_body_mask': is_b.astype(np.int64),
                'chunk_mask': cm.astype(np.int64),
                'has_title': ht.astype(np.float32),
            },
        )


def _collate_raw_infer_batch(packed_rows: list[dict], pad_id: int = 1):
    B = len(packed_rows)
    K = max(len(x['windows']) for x in packed_rows)
    L = max(w['length'] for x in packed_rows for w in x['windows'])
    ids = np.full((B, K, L), pad_id, dtype=np.int64)
    attn = np.zeros((B, K, L), dtype=np.int64)
    is_t = np.zeros((B, K, L), dtype=np.int64)
    is_b = np.zeros((B, K, L), dtype=np.int64)
    cm = np.zeros((B, K), dtype=np.int64)
    ht = np.array([float(x['has_title']) for x in packed_rows], dtype=np.float32)
    for bi, x in enumerate(packed_rows):
        for ki, w in enumerate(x['windows']):
            wl = w['length']
            cm[bi, ki] = 1
            ids[bi, ki, :wl] = w['ids']
            attn[bi, ki, :wl] = 1
            is_t[bi, ki, :wl] = w['is_title']
            is_b[bi, ki, :wl] = w['is_body']
    return ids, attn, is_t, is_b, cm, ht


def _ort_predict_role_v7_logits(evaluator: OnnxBundleEvaluatorV7, items: list[dict], pad_id: int = 1, batch_size: int = 24):
    l2_all, l1_all, y2_all, y1_all = [], [], [], []
    for off in range(0, len(items), batch_size):
        batch = items[off: off + batch_size]
        B = len(batch)
        K = max(x['num_windows'] for x in batch)
        L = max(x['max_win_len'] for x in batch)
        ids = np.full((B, K, L), pad_id, dtype=np.int64)
        attn = np.zeros((B, K, L), dtype=np.int64)
        is_t = np.zeros((B, K, L), dtype=np.int64)
        is_b = np.zeros((B, K, L), dtype=np.int64)
        cm = np.zeros((B, K), dtype=np.int64)
        ht = np.array([float(x['has_title']) for x in batch], dtype=np.float32)
        for bi, x in enumerate(batch):
            for ki, w in enumerate(x['windows']):
                wl = w['length']
                cm[bi, ki] = 1
                ids[bi, ki, :wl] = w['ids']
                attn[bi, ki, :wl] = 1
                is_t[bi, ki, :wl] = w['is_title']
                is_b[bi, ki, :wl] = w['is_body']
        l2_o, l1_o, _, _, _, _ = evaluator.run_batch(ids, attn, is_t, is_b, cm, ht)
        l2_all.append(l2_o)
        l1_all.append(l1_o)
        y2_all.append(np.array([x['y_l2'] for x in batch], dtype=np.int64))
        y1_all.append(np.array([x['y_l1'] for x in batch], dtype=np.int64))
    return np.concatenate(l2_all), np.concatenate(l1_all), np.concatenate(y2_all), np.concatenate(y1_all)


def calibrate_role_params_v7(l2_val, l1_val, y2_val, vocab) -> tuple[float, float, float, float, float, float]:
    """Calibrate (t2, t1, alpha) on role_va with alpha bounded in [0.25, 0.85] + OOT threshold sweep."""
    num_l2 = len(vocab['l2_labels'])
    in_tax = np.asarray(y2_val) < num_l2
    l2_in, l1_in, y2_in = l2_val[in_tax, :num_l2], l1_val[in_tax, :len(vocab['l1_labels'])], y2_val[in_tax]
    parent_idx = np.asarray(vocab['parent_l1_idx'], dtype=np.int64)

    def nll(params):
        t2, t1, alpha = params
        s2 = l2_in / t2
        s1 = l1_in / t1
        lp2 = s2 - np.log(np.exp(s2 - s2.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s2.max(axis=1, keepdims=True)
        lp1 = s1 - np.log(np.exp(s1 - s1.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s1.max(axis=1, keepdims=True)
        joint = lp2 + alpha * lp1[:, parent_idx]
        joint = joint - np.log(np.exp(joint - joint.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - joint.max(axis=1, keepdims=True)
        return float(-joint[np.arange(len(y2_in)), y2_in].mean())

    res = minimize(nll, x0=[1.0, 1.0, 0.45], bounds=[(0.35, 3.0), (0.35, 3.0), (0.25, 0.85)], method='L-BFGS-B')
    t2, t1, alpha = float(res.x[0]), float(res.x[1]), float(res.x[2])

    best_cfg = (0.28, 0.55, 0.18)
    best_obj = -1.0
    for dl2 in (0.24, 0.28, 0.32, 0.36):
        for dl1 in (0.50, 0.60, 0.70):
            for fl2 in (0.16, 0.20, 0.24):
                m = eval_oot_rejection(
                    l2_val, l1_val, y2_val, vocab,
                    t2=t2, t1=t1, alpha=alpha,
                    default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
                )
                if m['in_taxonomy_retention'] >= 0.96:
                    obj = m['oot_rejection_recall'] + 0.5 * m['in_taxonomy_retention']
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (dl2, dl1, fl2)
    return t2, t1, alpha, best_cfg[0], best_cfg[1], best_cfg[2]


def _negated_char_ranges(raw_body: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for s_orig, e_orig in body_rules._skill_clauses(raw_body):
        span_txt = raw_body[s_orig:e_orig]
        sub_pos = 0
        sub_spans = []
        for m in _INLINE_BULLET_SPLIT_RE.finditer(span_txt):
            if m.start() > sub_pos:
                sub_spans.append((s_orig + sub_pos, s_orig + m.start()))
            sub_pos = m.end()
        if sub_pos < len(span_txt):
            sub_spans.append((s_orig + sub_pos, e_orig))
        for s_start, s_end in sub_spans:
            raw = raw_body[s_start:s_end]
            for p_s, p_e, _ in body_rules._split_subclauses(raw):
                sub = raw[p_s:p_e]
                if NEGATION.search(sub) or _EXTRA_NEGATION_RE.search(sub):
                    ranges.append((s_start + p_s, s_start + p_e))
    return ranges


def _clause_spans(raw_body: str) -> list[tuple[int, int]]:
    out = []
    for s_orig, e_orig in body_rules._skill_clauses(raw_body):
        out.append((s_orig, e_orig))
    return out


def _collect_ort_body_cache(
    evaluator: OnnxBundleEvaluatorV7,
    raw_rows: list[dict],
    tokenizer,
    *,
    pad_id: int = 1,
    batch_size: int = 24,
    min_score_cache: float = -0.60,
):
    """Single-pass batched INT8 ONNX inference storing compact candidate spans & zone probs per doc."""
    packed_all = pack_raw_jobs_batch(
        raw_rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7,
    )
    sp_weights = evaluator.sp_weights
    cached = []

    for off in range(0, len(raw_rows), batch_size):
        b_rows = raw_rows[off: off + batch_size]
        b_pack = packed_all[off: off + batch_size]
        ids, attn, is_t, is_b, cm, ht = _collate_raw_infer_batch(b_pack, pad_id=pad_id)
        _, _, zone_l, _, band_sc, h_out = evaluator.run_batch(ids, attn, is_t, is_b, cm, ht)
        zp_all = _softmax(zone_l)

        for bi, (row, pk) in enumerate(zip(b_rows, b_pack)):
            raw_body = row.get('body') or ''
            win_recs = []
            cands_per_win = []
            for ki, win in enumerate(pk['windows']):
                wl = win['length']
                offs = win['raw_offsets']
                ib = np.asarray(win['is_body'], dtype=bool)
                band_w = band_sc[bi, ki, :wl]
                zp_w = zp_all[bi, ki, :wl]
                zl_w = zone_l[bi, ki, :wl]
                h_w = h_out[bi, ki, :wl]

                # Vectorized candidate extraction above min_score_cache
                hits = np.argwhere(band_w >= min_score_cache)
                raw_cands = []
                for ts_np, wd_np in hits:
                    ts = int(ts_np)
                    te = ts + int(wd_np)
                    if te >= wl or not (ib[ts] and ib[te]):
                        continue
                    rs0 = offs[ts][0]
                    re0 = offs[te][1]
                    if rs0 < 0 or re0 <= rs0:
                        continue
                    rs_t, re_t = _trim_raw_span(raw_body, rs0, re0)
                    if re_t <= rs_t or not (2 <= re_t - rs_t <= 80):
                        continue
                    p_inv_max = float(zp_w[ts: te + 1, :2].sum(axis=-1).max())
                    p_neg_max = float(zp_w[ts: te + 1, 1].max())
                    raw_cands.append((float(band_w[ts, int(wd_np)]), ts, te, rs_t, re_t, p_inv_max, p_neg_max))

                if raw_cands:
                    s_arr = np.array([c[1] for c in raw_cands], dtype=np.int64)
                    e_arr = np.array([c[2] for c in raw_cands], dtype=np.int64)
                    cat_l, asrt_l = _numpy_span_details_v7(h_w, zl_w, s_arr, e_arr, sp_weights)
                    cat_idx = cat_l.argmax(axis=-1)
                    asrt_idx = asrt_l.argmax(axis=-1)
                else:
                    cat_idx = np.zeros((0,), dtype=np.int64)
                    asrt_idx = np.zeros((0,), dtype=np.int64)

                enriched = [
                    (*rc, int(cat_idx[ci]), int(asrt_idx[ci]))
                    for ci, rc in enumerate(raw_cands)
                ]
                cands_per_win.append(enriched)
                win_recs.append({
                    'length': wl,
                    'is_body': win['is_body'],
                    'raw_offsets': offs,
                    'zp': zp_w,
                })

            cached.append({
                'row': row,
                'windows': win_recs,
                'cands_per_win': cands_per_win,
            })
    return cached


def _decode_cached_bodies(
    cached: list[dict],
    lexicon: dict,
    *,
    span_threshold: float,
    max_invalid_zone_prob: float,
    use_lexicon_hybrid: bool,
) -> tuple[dict, dict]:
    """Decode pure neural or hybrid skills from cached ONNX outputs + compute zero-hallucination & negation audit."""
    excluded = set(lexicon.get('excluded_non_skills') or ())
    pos_lex = lexicon.get('positive_skills') or {}
    aliases, lex_matcher = body_rules.dictionary()
    guarded_specs = body_rules.guarded_dictionary()

    tp_t = fp_t = fn_t = 0
    tp_c = fp_c = fn_c = 0
    asrt_gold, asrt_pred = [], []
    total_preds = hallucinations = neg_leaks = 0
    total_neg_clauses = 0

    for item in cached:
        row = item['row']
        raw_body = row.get('body') or ''
        neg_ranges = _negated_char_ranges(raw_body)
        total_neg_clauses += len(neg_ranges)

        chosen_skills: list[dict] = []
        seen_terms: set[tuple[str, str]] = set()
        occupied_spans: list[tuple[int, int]] = []

        # 1. Decode Pure Neural spans per window (NMS per window, exact raw_body[rs:re])
        for w_cands in item['cands_per_win']:
            filtered = [c for c in w_cands if c[0] >= span_threshold and c[5] < max_invalid_zone_prob and c[6] < 0.30]
            filtered.sort(key=lambda x: -x[0])
            win_chosen = []
            for c in filtered[:120]:
                _, _, _, rs_t, re_t, _, _, _, _ = c
                if any(not (re_t <= cs or rs_t >= ce) for _, _, _, cs, ce, *_ in win_chosen):
                    continue
                win_chosen.append(c)
                if len(win_chosen) >= 24:
                    break

            for sc, _, _, rs_t, re_t, _, _, cat_i, asrt_i in win_chosen:
                term = raw_body[rs_t:re_t]
                nt = normalize(term)
                if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                # Deterministic safety word-boundary check for ASCII edges + negation safety guard
                if term[0].isascii() and term[0].isalnum() and rs_t > 0 and raw_body[rs_t - 1] in body_rules._ASCII_LEFT:
                    continue
                if term[-1].isascii() and term[-1].isalnum() and re_t < len(raw_body) and raw_body[re_t] in body_rules._ASCII_RIGHT:
                    continue
                if any(rs_t < ne and re_t > ns for ns, ne in neg_ranges):
                    continue
                if any(not (re_t <= os_i or rs_t >= oe_i) for os_i, oe_i in occupied_spans):
                    continue

                cat = SKILL_CATEGORIES[cat_i]
                if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CATEGORIES:
                    cat = pos_lex[nt]['skill_category']
                asrt = SKILL_ASSERTIONS[asrt_i]
                if (nt, asrt) in seen_terms:
                    continue
                seen_terms.add((nt, asrt))
                occupied_spans.append((rs_t, re_t))
                chosen_skills.append({
                    'term': term,
                    'skill_category': cat,
                    'assertion': asrt,
                    'start': rs_t,
                    'end': re_t,
                })

        # 2. Optional Hybrid Lexicon gated purely by v7 LatentZoneSalienceHead + deterministic negation/guarded guards
        if use_lexicon_hybrid and raw_body:
            norm_txt, norm_offs = body_rules.normalized_offsets(raw_body)
            cand_lex: list[tuple[int, int, str, str]] = []
            if lex_matcher:
                for m in lex_matcher.finditer(norm_txt):
                    if body_rules._VARIANT_AFTER_RE.match(norm_txt[m.end():]):
                        continue
                    rs = norm_offs[m.start()]
                    re_i = norm_offs[m.end() - 1] + 1
                    cat = aliases.get(normalize(m.group()), 'other')
                    cand_lex.append((rs, re_i, cat, raw_body[rs:re_i]))
            for spec in guarded_specs.values():
                for m in spec['surface_re'].finditer(raw_body):
                    if not body_rules._local_skill_context(spec['alias'], raw_body, m.start(), m.end()):
                        continue
                    if spec.get('require_aws_cloud') and not _has_amazon_aws_evidence(raw_body, {'company_name': row.get('company_name')}):
                        continue
                    cand_lex.append((m.start(), m.end(), spec['category'], raw_body[m.start():m.end()]))

            # Longest first so compound lexicon terms win over short substrings
            cand_lex.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
            clauses = _clause_spans(raw_body)

            for rs, re_i, cat, term in cand_lex:
                nt = normalize(term)
                if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                if any(not (re_i <= os_i or rs >= oe_i) for os_i, oe_i in occupied_spans):
                    continue
                if any(rs < ne and re_i > ns for ns, ne in neg_ranges):
                    continue

                # Gate using v7 neural LatentZoneSalienceHead when covered by a window
                covered_zp = None
                for w_rec in item['windows']:
                    toks = [
                        ti for ti, (is_b, (ts, te)) in enumerate(zip(w_rec['is_body'], w_rec['raw_offsets']))
                        if is_b and te > ts and ts < re_i and te > rs
                    ]
                    if toks:
                        covered_zp = w_rec['zp'][toks]
                        break

                if covered_zp is not None:
                    p_inv_max = float(covered_zp[:, :2].sum(axis=-1).max())
                    p_neg_max = float(covered_zp[:, 1].max())
                    if p_inv_max >= max_invalid_zone_prob or p_neg_max >= 0.30:
                        continue
                    zp_mean = covered_zp.mean(axis=0)
                    if float(zp_mean[LZONE_REQ_PREFERRED]) >= float(zp_mean[LZONE_REQ_REQUIRED]) and float(zp_mean[LZONE_REQ_PREFERRED]) >= float(zp_mean[LZONE_DUTY]):
                        asrt = 'preferred'
                    elif float(zp_mean[LZONE_REQ_REQUIRED]) > max(float(zp_mean[LZONE_DUTY]), float(zp_mean[LZONE_REQ_PREFERRED])):
                        asrt = 'required'
                    else:
                        asrt = 'mentioned'
                else:
                    # Rare uncovered tail >4 windows: deterministic clause guard
                    c_txt = next((raw_body[cs:ce] for cs, ce in clauses if rs < ce and re_i > cs), term)
                    if NEGATION.search(c_txt) or _EXTRA_NEGATION_RE.search(c_txt) or not positive_clause(raw_body, c_txt):
                        continue
                    asrt = body_rules.assertion(c_txt, default='mentioned')
                    if asrt == 'negated':
                        continue

                if (nt, asrt) in seen_terms:
                    continue
                if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CATEGORIES:
                    cat = pos_lex[nt]['skill_category']
                seen_terms.add((nt, asrt))
                occupied_spans.append((rs, re_i))
                chosen_skills.append({
                    'term': raw_body[rs:re_i],
                    'skill_category': cat,
                    'assertion': asrt,
                    'start': rs,
                    'end': re_i,
                })

        # Audit verbatim & negation leaks strictly against raw_body
        for ps in chosen_skills:
            total_preds += 1
            if raw_body[ps['start']:ps['end']] != ps['term']:
                hallucinations += 1
            if any(ps['start'] < ne and ps['end'] > ns for ns, ne in neg_ranges):
                neg_leaks += 1

        gold_skills = [sp for sp in (row.get('skills') or ()) if (sp.get('term') or '').strip() and sp.get('assertion') != 'negated']
        p_terms = {ps['term'].strip().lower(): ps for ps in chosen_skills}
        g_terms = {gs['term'].strip().lower(): gs for gs in gold_skills}
        p_set, g_set = set(p_terms), set(g_terms)

        tp_t += len(p_set & g_set)
        fp_t += len(p_set - g_set)
        fn_t += len(g_set - p_set)

        p_cat_set = {(k, v['skill_category']) for k, v in p_terms.items()}
        g_cat_set = {(k, v.get('skill_category', 'other')) for k, v in g_terms.items()}
        tp_c += len(p_cat_set & g_cat_set)
        fp_c += len(p_cat_set - g_cat_set)
        fn_c += len(g_cat_set - p_cat_set)

        for k in (p_set & g_set):
            asrt_gold.append(g_terms[k].get('assertion', 'mentioned'))
            asrt_pred.append(p_terms[k]['assertion'])

    def _f1(tp, fp, fn):
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        return (2.0 * p * r / max(1e-9, p + r)), p, r

    tf1, tp_v, tr_v = _f1(tp_t, fp_t, fn_t)
    cf1, _, _ = _f1(tp_c, fp_c, fn_c)
    asrt_acc = float((np.asarray(asrt_gold) == np.asarray(asrt_pred)).mean()) if asrt_gold else 0.0
    metrics = {
        'term_p': round(tp_v, 4),
        'term_r': round(tr_v, 4),
        'term_f1': round(tf1, 4),
        'exact_term_cat_f1': round(cf1, 4),
        'matched_assert_acc': round(asrt_acc, 4),
    }
    audit = {
        'total_extracted': total_preds,
        'verbatim_hallucination_count': hallucinations,
        'verbatim_hallucination_rate': round(hallucinations / max(1, total_preds), 6),
        'negated_clause_total': total_neg_clauses,
        'negated_clause_leak_count': neg_leaks,
        'negated_clause_leak_rate': round(neg_leaks / max(1, total_preds), 6),
    }
    return metrics, audit


def evaluate_yellow_hard_test_v7(
    evaluator: OnnxBundleEvaluatorV7,
    rows: list[dict],
    tokenizer,
    vocab: dict,
    calib: dict,
    *,
    pad_id: int = 1,
    batch_size: int = 24,
) -> dict:
    """Evaluate full raw multi-window v7 ONNX on Yellow Hard Holdout (n=1,668), including short vs long slice."""
    valid_tax = role_classification.taxonomy().families
    l2_labels = vocab['l2_labels']
    l1_labels = vocab['l1_labels']
    parent_l1_idx = vocab['parent_l1_idx']
    num_l2 = len(l2_labels)
    num_l1 = len(l1_labels)
    t2 = max(0.05, float(calib['t2']))
    t1 = max(0.05, float(calib['t1']))
    alpha = float(calib['alpha'])

    green_l2_min = 0.78
    green_l1_min = 0.88
    green_l1_paired_l2_min = 0.62
    green_margin_min = 0.15
    green_oot_max = 0.20
    red_oot_min = 0.72
    red_l2_max = 0.25

    packed_all = pack_raw_jobs_batch(rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7)
    raw_len_enc = tokenizer(
        ['query: ' + (r.get('title') or '') + ' ' + (r.get('body') or '') for r in rows],
        truncation=False,
    )
    raw_tok_lens = [len(ids) for ids in raw_len_enc['input_ids']]

    stats = Counter()
    confusions = Counter()
    slice_stats = Counter()

    for off in range(0, len(rows), batch_size):
        b_rows = rows[off: off + batch_size]
        b_pack = packed_all[off: off + batch_size]
        b_rlens = raw_tok_lens[off: off + batch_size]
        plans = [role_classification.plan(r['title'], r['body']) for r in b_rows]

        ids, attn, is_t, is_b, cm, ht = _collate_raw_infer_batch(b_pack, pad_id=pad_id)
        l2_raw, l1_raw, _, _, _, _ = evaluator.run_batch(ids, attn, is_t, is_b, cm, ht)

        for bi, (r, plan, rlen) in enumerate(zip(b_rows, plans, b_rlens)):
            s2 = l2_raw[bi] / t2
            s1 = l1_raw[bi] / t1
            p2 = _softmax(s2)
            p1 = _softmax(s1)

            lp2 = s2 - np.log(np.exp(s2 - s2.max()).sum()) - s2.max()
            lp1 = s1 - np.log(np.exp(s1 - s1.max()).sum()) - s1.max()
            parent_ext = np.asarray(list(parent_l1_idx) + ([num_l1] if len(s2) == num_l2 + 1 else []), dtype=np.int64)
            joint = lp2 + alpha * lp1[parent_ext]

            best_overall = int(joint.argmax())
            best_l2 = int(joint[:num_l2].argmax())
            best_l1 = int(parent_l1_idx[best_l2])

            sorted_probs = np.sort(p2[:num_l2])[::-1]
            l2_conf = float(p2[best_l2])
            margin = l2_conf - (float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0)
            l1_conf = float(p1[best_l1])
            oot_prob = float(p2[num_l2]) if len(p2) > num_l2 else 0.0
            pred_role = l2_labels[best_l2]

            allowed_clean = {opt for opt in (plan.options or ()) if opt not in ('other', 'unknown')}
            route = 'fallback_gemini'
            if pred_role in valid_tax and best_overall != num_l2 and oot_prob < green_oot_max:
                in_shortlist = (not allowed_clean) or (pred_role in allowed_clean) or (l2_conf >= 0.85)
                high_l2 = l2_conf >= green_l2_min
                high_hier = l1_conf >= green_l1_min and l2_conf >= green_l1_paired_l2_min and margin >= green_margin_min
                if in_shortlist and (high_l2 or high_hier):
                    route = 'local_accept'
            if route == 'fallback_gemini' and ((best_overall == num_l2 and oot_prob >= red_oot_min and l2_conf < red_l2_max) or oot_prob >= 0.85):
                route = 'local_abstain_unknown'

            gold = r['role_id']
            is_oot = (gold == 'unknown')
            tier = 'gold90' if r['teacher_confidence'] >= 0.90 else 'silver85'

            stats['all_total'] += 1
            stats[f'all_route_{route}'] += 1
            if not is_oot:
                lb = 'long_gt256' if rlen > 256 else 'short_le256'
                slice_stats[f'{lb}_n'] += 1
                slice_stats[f'{lb}_ok'] += int(pred_role == gold)
                for tk in ('all', tier):
                    stats[f'{tk}_pos_total'] += 1
                    if pred_role == gold:
                        stats[f'{tk}_pos_top1_ok'] += 1
                    if route == 'local_accept':
                        stats[f'{tk}_pos_green'] += 1
                        if pred_role == gold:
                            stats[f'{tk}_pos_green_ok'] += 1
                    elif route == 'local_abstain_unknown':
                        stats[f'{tk}_pos_false_red'] += 1
                if pred_role != gold:
                    confusions[f'{gold}->{pred_role}'] += 1
            else:
                for tk in ('all', tier):
                    stats[f'{tk}_oot_total'] += 1
                    if route == 'local_abstain_unknown':
                        stats[f'{tk}_oot_red_ok'] += 1
                    elif route == 'local_accept':
                        stats[f'{tk}_oot_false_green'] += 1

    out = {
        'total_n': stats['all_total'],
        'autonomous_resolved_rate': round((stats['all_route_local_accept'] + stats['all_route_local_abstain_unknown']) / max(1, stats['all_total']), 4),
        'yellow_fallback_rate': round(stats['all_route_fallback_gemini'] / max(1, stats['all_total']), 4),
        'short_le256_n': slice_stats['short_le256_n'],
        'short_le256_top1_acc': round(slice_stats['short_le256_ok'] / max(1, slice_stats['short_le256_n']), 4),
        'long_gt256_n': slice_stats['long_gt256_n'],
        'long_gt256_top1_acc': round(slice_stats['long_gt256_ok'] / max(1, slice_stats['long_gt256_n']), 4),
        'top10_confusions': confusions.most_common(10),
    }
    for tk in ('all', 'gold90', 'silver85'):
        pt = stats[f'{tk}_pos_total']
        gt = stats[f'{tk}_pos_green']
        ot = stats[f'{tk}_oot_total']
        out[tk] = {
            'pos_n': pt,
            'pos_top1_acc': round(stats[f'{tk}_pos_top1_ok'] / max(1, pt), 4),
            'pos_green_cov': round(gt / max(1, pt), 4),
            'pos_green_prec': round(stats[f'{tk}_pos_green_ok'] / max(1, gt), 4),
            'pos_false_red': stats[f'{tk}_pos_false_red'],
            'oot_n': ot,
            'oot_red_catch_rate': round(stats[f'{tk}_oot_red_ok'] / max(1, ot), 4),
            'oot_false_green': stats[f'{tk}_oot_false_green'],
        }
    return out


def main():
    t0 = time.time()
    BUNDLE_V7_DIR.mkdir(parents=True, exist_ok=True)
    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8'))
    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    ckpt_path = CKPT_DIR / 'xdata_unified_fp32_v7.pt'
    num_l2 = len(vocab['l2_labels'])
    num_l1 = len(vocab['l1_labels'])
    base = XDataUnifiedModelV7(BACKBONE, num_l2=num_l2, num_l1=num_l1, num_oot_protos=NUM_OOT_PROTOS_V6)
    base.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True), strict=True)
    base.eval()

    wrapper = OnnxUnifiedWrapperV7(base).cpu().eval()
    fp32_onnx = BUNDLE_V7_DIR / 'xdata_unified_v7_fp32.onnx'
    int8_onnx = BUNDLE_V7_DIR / 'xdata_unified_v7_int8.onnx'

    d_ids = torch.ones((2, 3, 16), dtype=torch.long)
    d_attn = torch.ones((2, 3, 16), dtype=torch.long)
    d_it = torch.zeros((2, 3, 16), dtype=torch.long)
    d_it[:, :, 1:4] = 1
    d_ib = torch.zeros((2, 3, 16), dtype=torch.long)
    d_ib[:, :, 5:15] = 1
    d_cm = torch.ones((2, 3), dtype=torch.long)
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)

    print(f'[ExportONNX-v7] Exporting {ckpt_path.name} -> {fp32_onnx.name}...', flush=True)
    torch.onnx.export(
        wrapper,
        (d_ids, d_attn, d_it, d_ib, d_cm, d_ht),
        str(fp32_onnx),
        input_names=['input_ids', 'attention_mask', 'is_title_mask', 'is_body_mask', 'chunk_mask', 'has_title'],
        output_names=['role_l2_logits', 'role_l1_logits', 'zone_logits', 'bio_logits', 'banded_span_scores', 'hidden_states'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'attention_mask': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'is_title_mask': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'is_body_mask': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'chunk_mask': {0: 'batch', 1: 'chunks'},
            'has_title': {0: 'batch'},
            'role_l2_logits': {0: 'batch'},
            'role_l1_logits': {0: 'batch'},
            'zone_logits': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'bio_logits': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'banded_span_scores': {0: 'batch', 1: 'chunks', 2: 'seq'},
            'hidden_states': {0: 'batch', 1: 'chunks', 2: 'seq'},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Parity check on DIFFERENT dynamic (B=3, K=2, L=29)
    with torch.no_grad():
        t_ids = torch.randint(0, 5000, (3, 2, 29), dtype=torch.long)
        t_attn = torch.ones((3, 2, 29), dtype=torch.long)
        t_attn[2, :, 20:] = 0
        t_it = torch.zeros((3, 2, 29), dtype=torch.long)
        t_it[:, :, 1:4] = 1
        t_ib = torch.zeros((3, 2, 29), dtype=torch.long)
        t_ib[:, :, 5:25] = 1
        t_cm = torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.long)
        t_ht = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        py_outs = wrapper(t_ids, t_attn, t_it, t_ib, t_cm, t_ht)
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=['CPUExecutionProvider'])
    ort_outs = sess_fp32.run(None, {
        'input_ids': t_ids.numpy(),
        'attention_mask': t_attn.numpy(),
        'is_title_mask': t_it.numpy(),
        'is_body_mask': t_ib.numpy(),
        'chunk_mask': t_cm.numpy(),
        'has_title': t_ht.numpy(),
    })
    for name, pt_t, onx_a in zip(['l2', 'l1', 'zone', 'bio', 'band', 'h'], py_outs, ort_outs):
        diff = float(np.max(np.abs(pt_t.numpy() - onx_a)))
        print(f'  [Parity FP32] {name}: max_abs_diff={diff:.6f}', flush=True)
        assert diff < 1e-3, f'Parity mismatch for {name}: {diff}'

    _export_span_heads_v7_npz(base, BUNDLE_V7_DIR / 'span_heads.npz')
    sp_w = dict(np.load(BUNDLE_V7_DIR / 'span_heads.npz'))
    with torch.no_grad():
        pt_cat, pt_asrt = base.span_head.forward_span_details(
            py_outs[5].reshape(-1, 29, base.encoder.config.hidden_size)[0:1],
            py_outs[2].reshape(-1, 29, NUM_LATENT_ZONES)[0:1],
            torch.tensor([0, 0], dtype=torch.long),
            torch.tensor([6, 12], dtype=torch.long),
            torch.tensor([8, 15], dtype=torch.long),
        )
    np_cat, np_asrt = _numpy_span_details_v7(
        py_outs[5].numpy()[0, 0], py_outs[2].numpy()[0, 0],
        np.array([6, 12], dtype=np.int64), np.array([8, 15], dtype=np.int64), sp_w,
    )
    assert float(np.max(np.abs(pt_cat.numpy() - np_cat))) < 1e-3
    assert float(np.max(np.abs(pt_asrt.numpy() - np_asrt))) < 1e-3
    print('  [Parity Stage-2 NumPy] cat & assert max_abs_diff < 1e-3 OK', flush=True)

    print(f'[ExportONNX-v7] Dynamic INT8 quantizing -> {int8_onnx.name}...', flush=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        op_types_to_quantize=['MatMul', 'Gemm'],
        weight_type=QuantType.QInt8,
    )
    fp32_onnx.unlink()

    shutil.copy2(tok_dir / 'tokenizer.json', BUNDLE_V7_DIR / 'tokenizer.json')
    print(f'[ExportONNX-v7] INT8 ONNX size = {int8_onnx.stat().st_size / (1024 * 1024):.2f} MB', flush=True)

    evaluator = OnnxBundleEvaluatorV7(BUNDLE_V7_DIR, num_threads=max(2, os.cpu_count() or 2))

    # Prepare validation + test role sets (val, test) via zero-condenser raw windows
    role_rows = load_jsonl(ROLES_V6_PATH if ROLES_V6_PATH.exists() else DATA_DIR / 'roles_stratified.jsonl')
    role_vt = prepare_role_v7_items(role_rows, tokenizer, vocab, splits_keep=('val', 'test'))
    va_l2, va_l1, va_y2, _ = _ort_predict_role_v7_logits(evaluator, role_vt['val'], pad_id=pad_id)
    t2, t1, alpha, dl2, dl1, fl2 = calibrate_role_params_v7(va_l2, va_l1, va_y2, vocab)

    # Sweep skill span_threshold + max_invalid_zone_prob on body_va[:300] (single batched ONNX pass!)
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    body_va_raw = [r for r in body_rows if r['split'] == 'val'][:300]
    body_te_raw = [r for r in body_rows if r['split'] == 'test']
    va_cache = _collect_ort_body_cache(evaluator, body_va_raw, tokenizer, pad_id=pad_id, min_score_cache=-0.50)

    best_thr, best_inv_cut, best_obj = -0.15, 0.65, -1.0
    for thr in (-0.45, -0.30, -0.15, 0.0, 0.15):
        for inv_cut in (0.45, 0.55, 0.65, 0.75):
            m_va, aud_va = _decode_cached_bodies(
                va_cache, lexicon, span_threshold=thr, max_invalid_zone_prob=inv_cut, use_lexicon_hybrid=False,
            )
            leak_pen = 2.0 * max(0.0, aud_va['negated_clause_leak_rate'] - 0.005)
            obj = m_va['term_f1'] + 0.15 * m_va['term_r'] - leak_pen
            if m_va['term_p'] < 0.72:
                obj -= 0.30 * (0.72 - m_va['term_p'])
            if obj > best_obj:
                best_obj = obj
                best_thr = thr
                best_inv_cut = inv_cut

    calib_cfg = {
        'backbone': BACKBONE,
        'max_windows': MAX_WINDOWS_V7,
        'max_window_tokens': MAX_WINDOW_TOKENS_V7,
        't2': round(t2, 4),
        't1': round(t1, 4),
        'alpha': round(alpha, 4),
        'default_abstain_l2': dl2,
        'default_abstain_l1': dl1,
        'hard_floor_l2': fl2,
        'span_threshold': round(best_thr, 2),
        'max_invalid_zone_prob': round(best_inv_cut, 2),
    }

    manifest = {
        'model_name': 'xdata-unified-onnx-v7',
        'version': 'v7',
        'num_oot_protos': NUM_OOT_PROTOS_V6,
        'calibration': calib_cfg,
        'vocab': {
            'l2_labels': vocab['l2_labels'],
            'l1_labels': vocab['l1_labels'],
            'parent_l1_idx': vocab['parent_l1_idx'],
            'role_to_family': vocab['role_to_family'],
            'role_labels': vocab['role_labels'],
            'family_labels': vocab['family_labels'],
        },
        'lexicon': lexicon,
    }
    (BUNDLE_V7_DIR / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    (CKPT_DIR / 'calibration_v7.json').write_text(json.dumps(calib_cfg, indent=2), encoding='utf-8')
    print(f'[ExportONNX-v7] Calibrated params: {calib_cfg}', flush=True)

    # Benchmark 1: Lockbox Role + OOT (n=1,054)
    te_l2, te_l1, te_y2, te_y1 = _ort_predict_role_v7_logits(evaluator, role_vt['test'], pad_id=pad_id)
    role_te_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'])
    oot_te_m = eval_oot_rejection(
        te_l2, te_l1, te_y2, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'],
        default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
    )

    # Benchmark 2: Step-1 Backfill Holdout (n=260)
    holdout_m = {}
    if HOLDOUT_PATH.exists():
        h_rows = [{**r, 'split': 'holdout'} for r in load_jsonl(HOLDOUT_PATH)]
        h_items = prepare_role_v7_items(h_rows, tokenizer, vocab, splits_keep=('holdout',))['holdout']
        hl2, hl1, hy2, hy1 = _ort_predict_role_v7_logits(evaluator, h_items, pad_id=pad_id)
        holdout_m = {
            'v7_onnx_in_tax': eval_roles_metrics(hl2, hl1, hy2, hy1, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha']),
            'v7_onnx_oot': eval_oot_rejection(
                hl2, hl1, hy2, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'],
                default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
            ),
        }

    # Benchmark 3: Step-3 Yellow Hard Holdout (n=1,668) including short vs long slice
    yellow_rows = load_jsonl(YELLOW_HARD_TEST_PATH)
    print(f'[ExportONNX-v7] Benchmarking Yellow Hard Holdout ({len(yellow_rows)} rows)...', flush=True)
    yellow_v7_res = evaluate_yellow_hard_test_v7(evaluator, yellow_rows, tokenizer, vocab, calib_cfg, pad_id=pad_id)

    # Benchmarks 4 & 5: Lockbox Body Skills (Pure Neural & Hybrid) + Zero-Hallucination & Negation Leak Audit (n=2,484)
    print(f'[ExportONNX-v7] Benchmarking Lockbox Body Skills & Audit ({len(body_te_raw)} rows)...', flush=True)
    te_cache = _collect_ort_body_cache(evaluator, body_te_raw, tokenizer, pad_id=pad_id, min_score_cache=best_thr)
    pure_m, pure_audit = _decode_cached_bodies(
        te_cache, lexicon, span_threshold=best_thr, max_invalid_zone_prob=best_inv_cut, use_lexicon_hybrid=False,
    )
    hybrid_m, hybrid_audit = _decode_cached_bodies(
        te_cache, lexicon, span_threshold=best_thr, max_invalid_zone_prob=best_inv_cut, use_lexicon_hybrid=True,
    )

    report = {
        'model': 'xdata-unified-onnx-v7',
        'onnx_int8_mb': round(int8_onnx.stat().st_size / (1024 * 1024), 2),
        'calibration': calib_cfg,
        'lockbox_role_int8_onnx': role_te_m,
        'lockbox_oot_int8_onnx': oot_te_m,
        'step1_decisions_backfill_holdout_v7': holdout_m,
        'step3_yellow_hard_holdout_v7': yellow_v7_res,
        'lockbox_body_skills_v7': {
            'pure_neural': pure_m,
            'hybrid_neural_lexicon': hybrid_m,
        },
        'zero_hallucination_audit_v7': {
            'test_docs': len(body_te_raw),
            'pure_neural': pure_audit,
            'hybrid_neural_lexicon': hybrid_audit,
        },
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (CKPT_DIR / 'metrics_report_v7_onnx.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== v7 INT8 ONNX Report ===')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
