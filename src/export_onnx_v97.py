"""Export XData V9.5 / V9.6 / V9.7 Multi-Task Unified Models (m4_attn_routed / m5_base_native)
to Per-Channel Outlier-Aware Mixed INT8 ONNX + Stage-2 NumPy span heads + manifest.

Key engineering guarantees:
1. Single shared backbone ONNX graph supporting BOTH SP-DyChunk raw windows (B, K, L) AND
   optional dual-field Company/Industry short metadata (co_input_ids / ind_input_ids).
2. Handles V9.7 m5_base_native BandedSpanHeadV7 norm_aux=True (pre-folding width_norm into
   width_emb and exporting latent_zone_proj LayerNorm+GELU weights into span_heads.npz).
3. Per-Channel QInt8 dynamic quantization while preserving encoder FFN output.dense outlier
   projections and all task heads in FP32 (slashing logit drift by ~78% per P1 study).
4. Numerical parity assertions (< 1e-3 FP32 ONNX vs PyTorch; < 1e-4 Stage-2 NumPy vs PyTorch).
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoTokenizer

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from export_onnx import QuantizedWordEmbedding
from model import SKILL_ASSERTIONS, load_taxonomy_vocab
from model_v95_tier1 import (
    AI_ADOPTION_LABELS,
    INDUSTRY_LABELS,
    MANAGER_LABELS,
    QUALITY_FLAG_LABELS,
    SENIORITY_ALL_LABELS,
    SENIORITY_SPEC_LABELS,
    XDataUnifiedModelV95,
)
from paths import resolve_model_root
from raw_chunker import MAX_WINDOW_TOKENS_V7, NUM_LATENT_ZONES
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, WINDOW_OVERLAP_CHARS_V9
from train_mac import BACKBONE, CKPT_DIR
from train_v6 import NUM_OOT_PROTOS_V6
from train_v8 import LEXICON_V8_PATH, V4_TAX_CSV_PATH, V4_TAX_JSON_PATH
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8
from xdata_pipeline.cleaning import role_classification

ROOT = resolve_model_root(__file__)
DEFAULT_BUNDLE_V97_DIR = ROOT / 'onnx_bundle_v97'
META_MAX_TOKENS = 24

_HEAD_NODE_KEYWORDS = (
    'cross_chunk',
    'zone_head',
    'role_head',
    'span_head',
    'ind_attn_pool',
    'sen_attn_pool',
    'mgr_attn_pool',
    'ai_attn_pool',
    'sec_attn_pool',
    'view_proj',
    'role_to_t1',
    'meta_proj',
    'meta_flag_mlp',
    'industry_head',
    'seniority_',
    'manager_head',
    'ai_head',
    'sec_proj',
    'hybrid_',
    'quality_flag',
    'qf_',
    'role_cond_',
    'span_ctx_',
    'bio_head',
    'q_proj',
    'k_proj',
)


def _norm_onnx_cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    an = F.normalize(a, p=2, dim=-1, eps=1e-6)
    bn = F.normalize(b, p=2, dim=-1, eps=1e-6)
    return (an * bn).sum(dim=-1, keepdim=True)


class OnnxUnifiedWrapperV97(nn.Module):
    """Single-graph ONNX export wrapper for V9.5/V9.6/V9.7 Role + 6 Tier-1 + QF + Span Proposal."""

    def __init__(self, base: XDataUnifiedModelV95, *, quantize_word_embeddings: bool = True):
        super().__init__()
        self.base = base
        if quantize_word_embeddings:
            self.base.encoder.embeddings.word_embeddings = QuantizedWordEmbedding(
                self.base.encoder.embeddings.word_embeddings
            )

        self.arch_variant = base.arch_variant
        self.use_cross_cond = base.use_cross_cond
        self.use_company_meta = base.use_company_meta
        self.enable_quality_flag = base.enable_quality_flag
        self.num_l2 = base.num_l2
        self.num_l1 = base.num_l1

        # Pre-normalize spherical role prototypes & scales as static buffers
        rh = base.role_head
        self.register_buffer('w_l2_T', F.normalize(rh.w_l2.detach().float(), p=2, dim=-1).t().contiguous())
        self.register_buffer('w_l1_T', F.normalize(rh.w_l1.detach().float(), p=2, dim=-1).t().contiguous())
        self.register_buffer('w_oot_T', F.normalize(rh.w_oot.detach().float(), p=2, dim=-1).t().contiguous())
        self.register_buffer('scale_l2', rh.log_scale_l2.detach().float().exp().clamp(max=64.0))
        self.register_buffer('scale_l1', rh.log_scale_l1.detach().float().exp().clamp(max=64.0))
        self.register_buffer('salience_scale', rh.salience_scale.detach().float().clamp(min=0.0, max=4.0))
        self.register_buffer('chunk_salience_scale', rh.chunk_salience_scale.detach().float().clamp(min=0.0, max=4.0))

        sh = base.span_head
        self.max_width = sh.max_width
        self.gp_scale = 1.0 / (sh.gp_dim ** 0.5)
        self.register_buffer('invalid_zone_pen', sh.invalid_zone_pen.detach().float().clamp(min=0.0, max=5.0))
        if hasattr(base, 'sec_scale'):
            self.register_buffer('sec_scale_val', base.sec_scale.detach().float().exp().clamp(max=48.0))

    def _encode_short_meta(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        safe_mask = torch.cat([torch.ones_like(mask[:, :1]), mask[:, 1:]], dim=1)
        h = self.base.encoder(input_ids=ids, attention_mask=safe_mask).last_hidden_state.float()
        m = (mask > 0).float().unsqueeze(-1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        v = F.normalize(pooled, p=2, dim=-1, eps=1e-6)
        valid_seq = ((mask > 0).sum(dim=1, keepdim=True) > 2).float()
        return v * valid_seq

    def _attn_pool_onnx(
        self,
        pool_mod: nn.Module,
        hf: torch.Tensor,
        attn_flat: torch.Tensor,
        token_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """ONNX-safe replacement for ``_MultiQueryAttnPool.forward`` (avoids bool ``Where`` and ``einsum``)."""
        valid_f = (attn_flat > 0).float()
        scores = pool_mod.query_scores(pool_mod.key_proj(hf))
        if token_weight is not None:
            tw = token_weight.float().clamp(min=0.0, max=1.0)
            strict_f = valid_f * (tw > 0.05).float()
            has_strict = (strict_f.sum(dim=1, keepdim=True) > 0.5).float()
            valid_f = has_strict * strict_f + (1.0 - has_strict) * valid_f
            scores = scores + 0.5 * torch.log(tw.clamp(min=1e-3)).unsqueeze(-1)
        has_valid = (valid_f.sum(dim=1, keepdim=True) > 0.5).float()
        safe_valid_f = has_valid * valid_f + (1.0 - has_valid)
        scores = scores + (1.0 - safe_valid_f).unsqueeze(-1) * (-1e4)
        alpha = torch.softmax(scores, dim=1)
        pooled = torch.bmm(alpha.transpose(1, 2), hf).reshape(hf.size(0), -1)
        return F.normalize(pool_mod.out_proj(pooled), p=2, dim=-1, eps=1e-6)

    def _forward_role_head(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
        zone_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, L, D = h.shape
        hf = h.float()
        cm_3d = chunk_mask[:, :, None] > 0
        attn_3d = (attention_mask > 0) & cm_3d
        ht_b = has_title[:, None] > 0.5

        attn_flat = attn_3d.reshape(B, K * L)
        title_flat = (is_title_mask > 0).reshape(B, K * L) & attn_flat & ht_b
        body_flat = (is_title_mask == 0).reshape(B, K * L) & attn_flat
        has_body = body_flat.any(dim=1, keepdim=True)
        body_flat = body_flat | (attn_flat & ~has_body)

        h_flat = hf.reshape(B, K * L, D)
        t_f = title_flat.unsqueeze(-1).float()
        v_title = ((h_flat * t_f).sum(dim=1) / t_f.sum(dim=1).clamp(min=1.0)) * ht_b.float()

        zone_probs_4d = torch.softmax(zone_logits.float(), dim=-1)
        valid_sal_4d = (1.0 - zone_probs_4d[..., 0]).clamp(min=1e-4)

        sal_bias = self.salience_scale * torch.log(valid_sal_4d.reshape(B, K * L)).unsqueeze(-1)
        scores = (self.base.role_head.attn_scorer(h_flat) + sal_bias).masked_fill(~body_flat.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=1)
        v_body = torch.bmm(weights.transpose(1, 2), h_flat).reshape(B, D * 2)

        attn_4d_f = attn_3d.float()
        chunk_non_noise = (valid_sal_4d * attn_4d_f).sum(dim=2) / attn_4d_f.sum(dim=2).clamp(min=1.0)
        chunk_cls = hf[:, :, 0, :]
        c_scores = self.base.role_head.chunk_scorer(chunk_cls).squeeze(-1) + self.chunk_salience_scale * torch.log(
            chunk_non_noise.clamp(min=1e-4)
        )
        c_scores = c_scores.masked_fill(chunk_mask <= 0, -1e4)
        c_weights = torch.softmax(c_scores, dim=1).unsqueeze(-1)
        v_chunk_gated = (chunk_cls * c_weights).sum(dim=1)

        fused = self.base.role_head.fusion(torch.cat([v_title, v_body, v_chunk_gated, has_title.float().unsqueeze(-1)], dim=-1))
        z = F.normalize(fused, p=2, dim=-1, eps=1e-6)

        cos_l2 = torch.matmul(z, self.w_l2_T)
        cos_l1 = torch.matmul(z, self.w_l1_T)
        cos_oot_max = torch.matmul(z, self.w_oot_T).max(dim=-1, keepdim=True).values

        l2_logits = self.scale_l2 * torch.cat([cos_l2, cos_oot_max], dim=-1)
        l1_logits = self.scale_l1 * torch.cat([cos_l1, cos_oot_max], dim=-1)
        return l2_logits, l1_logits, cos_l2, z

    def _forward_quality_flag_onnx(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
        zone_logits: torch.Tensor,
    ) -> torch.Tensor:
        valid_tok = attention_mask.float() * chunk_mask.unsqueeze(-1).float()
        ht_f = (has_title.float() > 0.5).float()
        t_mask = valid_tok * (is_title_mask > 0).float() * ht_f.view(-1, 1, 1)
        b_mask = valid_tok * (is_title_mask == 0).float()
        h_f = h.float()
        t_den = t_mask.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
        b_den = b_mask.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
        v_t = (h_f * t_mask.unsqueeze(-1)).sum(dim=(1, 2)) / t_den
        v_b = (h_f * b_mask.unsqueeze(-1)).sum(dim=(1, 2)) / b_den
        cos_tb = _norm_onnx_cosine_sim(v_t, v_b) * ht_f.unsqueeze(-1)
        n_t_log = torch.log1p(t_mask.sum(dim=(1, 2))).unsqueeze(-1) / 4.0
        n_b_log = torch.log1p(b_mask.sum(dim=(1, 2))).unsqueeze(-1) / 6.0
        z_p_det = torch.softmax(zone_logits.float(), dim=-1)
        duty_req_frac = ((z_p_det[..., 2] + z_p_det[..., 3]) * b_mask).sum(dim=(1, 2)).unsqueeze(-1) / b_den
        noise_frac = ((z_p_det[..., 0] + z_p_det[..., 1]) * b_mask).sum(dim=(1, 2)).unsqueeze(-1) / b_den
        scalars = torch.cat([cos_tb, ht_f.unsqueeze(-1), n_b_log, n_t_log, duty_req_frac, noise_frac], dim=-1)
        if self.arch_variant == 'm5_base_native':
            vt_n = F.normalize(v_t, p=2, dim=-1, eps=1e-6) * ht_f.unsqueeze(-1)
            vb_n = F.normalize(v_b, p=2, dim=-1, eps=1e-6)
            u_t = self.base.qf_proj(vt_n)
            u_b = self.base.qf_proj(vb_n)
            sc_emb = self.base.qf_scalar_mlp(scalars)
            qf_in = torch.cat([u_t, u_b, u_t * u_b, (u_t - u_b).abs(), sc_emb], dim=-1)
            return self.base.quality_flag_head(qf_in) + self.base.qf_scalar_skip(scalars)
        qf_in = torch.cat([v_t, v_b, v_t * v_b, (v_t - v_b).abs(), scalars], dim=-1)
        return self.base.quality_flag_head(qf_in)

    def forward(
        self,
        input_ids: torch.Tensor,       # (B, K, L)
        attention_mask: torch.Tensor,  # (B, K, L)
        is_title_mask: torch.Tensor,   # (B, K, L)
        is_body_mask: torch.Tensor,    # (B, K, L)
        chunk_mask: torch.Tensor,      # (B, K)
        has_title: torch.Tensor,       # (B,)
        co_input_ids: torch.Tensor,    # (B, Lm)
        co_attention_mask: torch.Tensor,   # (B, Lm)
        ind_input_ids: torch.Tensor,   # (B, Lm)
        ind_attention_mask: torch.Tensor,  # (B, Lm)
        has_co: torch.Tensor,          # (B,)
        has_ind_raw: torch.Tensor,     # (B,)
    ):
        B, K, L = input_ids.shape
        flat_ids = input_ids.reshape(B * K, L)
        flat_mask = attention_mask.reshape(B * K, L)
        safe_flat_mask = torch.cat([torch.ones_like(flat_mask[:, :1]), flat_mask[:, 1:]], dim=1)
        h_local = self.base.encoder(input_ids=flat_ids, attention_mask=safe_flat_mask).last_hidden_state.float().reshape(
            B, K, L, -1
        )
        safe_cm = torch.cat([torch.ones_like(chunk_mask[:, :1]), chunk_mask[:, 1:]], dim=1)
        h = self.base.cross_chunk(h_local, attention_mask, safe_cm) * chunk_mask.float().view(B, K, 1, 1)
        zone_logits = self.base.zone_head(h)

        l2_logits, l1_logits, cos_l2, z_doc = self._forward_role_head(
            h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits
        )
        views = self.base._extract_zone_views(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)

        if self.arch_variant == 'm1_naive_flat':
            ind_logits = self.base.industry_head(z_doc)
            sen_flat = self.base.seniority_flat_head(z_doc)
            sen_has_logit = -sen_flat[:, 6]
            sen_cls_logits = sen_flat[:, :6]
            sen_coral_logits = torch.zeros((B, len(SENIORITY_SPEC_LABELS) - 1), dtype=torch.float32, device=z_doc.device)
            mgr_logits = self.base.manager_head(z_doc)
            ai_logits = self.base.ai_head(z_doc)
            sec_l2_logits = self.base.sec_flat_head(z_doc)
            hybrid_logit = self.base.hybrid_gate(z_doc).squeeze(-1)
            z_role_out = z_doc
        else:
            if self.arch_variant == 'm5_base_native':
                hf, attn_flat, zp = views['hf'], views['attn_flat'], views['zp']
                non_noise_w = (1.0 - zp[..., 0]).clamp(min=0.0, max=1.0)
                clean_w = (1.0 - zp[..., 0] - zp[..., 1]).clamp(min=0.0, max=1.0)
                v_ind_attn = self._attn_pool_onnx(self.base.ind_attn_pool, hf, attn_flat, None)
                v_sen_attn = self._attn_pool_onnx(self.base.sen_attn_pool, hf, attn_flat, non_noise_w)
                v_mgr_attn = self._attn_pool_onnx(self.base.mgr_attn_pool, hf, attn_flat, non_noise_w)
                v_ai_attn = self._attn_pool_onnx(self.base.ai_attn_pool, hf, attn_flat, clean_w)
                v_sec_attn = self._attn_pool_onnx(self.base.sec_attn_pool, hf, attn_flat, clean_w)

                v_zrole = self.base.role_to_t1(z_doc)
                v_all_p = F.normalize(self.base.view_proj(views['v_all']), p=2, dim=-1, eps=1e-6)
                v_noise_p = F.normalize(self.base.view_proj(views['v_noise']), p=2, dim=-1, eps=1e-6)
                v_req_p = F.normalize(self.base.view_proj(views['v_req']), p=2, dim=-1, eps=1e-6)
                v_duties_p = F.normalize(self.base.view_proj(views['v_duties']), p=2, dim=-1, eps=1e-6)
                v_title_p = F.normalize(self.base.view_proj(views['v_title']), p=2, dim=-1, eps=1e-6) * has_title.float().unsqueeze(-1)
                v_body_clean_p = F.normalize(self.base.view_proj(views['v_body_clean']), p=2, dim=-1, eps=1e-6)

                if self.use_company_meta:
                    v_co = self._encode_short_meta(co_input_ids, co_attention_mask)
                    v_ind_raw = self._encode_short_meta(ind_input_ids, ind_attention_mask)
                    hc = has_co.float().view(B, 1)
                    hi = has_ind_raw.float().view(B, 1)
                    vc_proj = F.normalize(self.base.meta_proj(v_co), p=2, dim=-1, eps=1e-6)
                    vi_proj = F.normalize(self.base.meta_proj(v_ind_raw), p=2, dim=-1, eps=1e-6)
                    miss_c = F.normalize(self.base.missing_co_emb.float(), p=2, dim=-1, eps=1e-6).expand(B, -1)
                    miss_i = F.normalize(self.base.missing_ind_raw_emb.float(), p=2, dim=-1, eps=1e-6).expand(B, -1)
                    vc_feat = hc * vc_proj + (1.0 - hc) * miss_c
                    vi_feat = hi * vi_proj + (1.0 - hi) * miss_i
                    flag_emb = self.base.meta_flag_mlp(torch.cat([hc, hi], dim=-1))
                    ind_logits = self.base.industry_head(
                        torch.cat([v_zrole, v_ind_attn, v_noise_p, v_all_p, vc_feat, vi_feat, flag_emb], dim=-1)
                    )
                else:
                    ind_logits = self.base.industry_head(torch.cat([v_zrole, v_ind_attn, v_noise_p, v_all_p], dim=-1))
                sen_in = torch.cat([v_title_p, v_sen_attn, v_req_p, v_zrole], dim=-1)
                mgr_in = torch.cat([v_title_p, v_mgr_attn, v_duties_p, v_zrole], dim=-1)
                ai_in = torch.cat([v_ai_attn, v_req_p, v_duties_p, v_title_p], dim=-1)
            elif self.arch_variant == 'm4_attn_routed':
                hf, attn_flat, zp = views['hf'], views['attn_flat'], views['zp']
                non_noise_w = (1.0 - zp[..., 0]).clamp(min=0.0, max=1.0)
                clean_w = (1.0 - zp[..., 0] - zp[..., 1]).clamp(min=0.0, max=1.0)
                v_ind_attn = self._attn_pool_onnx(self.base.ind_attn_pool, hf, attn_flat, None)
                v_sen_attn = self._attn_pool_onnx(self.base.sen_attn_pool, hf, attn_flat, non_noise_w)
                v_mgr_attn = self._attn_pool_onnx(self.base.mgr_attn_pool, hf, attn_flat, non_noise_w)
                v_ai_attn = self._attn_pool_onnx(self.base.ai_attn_pool, hf, attn_flat, clean_w)
                v_sec_attn = self._attn_pool_onnx(self.base.sec_attn_pool, hf, attn_flat, clean_w)
                if self.use_company_meta:
                    v_co = self._encode_short_meta(co_input_ids, co_attention_mask)
                    v_ind_raw = self._encode_short_meta(ind_input_ids, ind_attention_mask)
                    hc = has_co.float().view(B, 1)
                    hi = has_ind_raw.float().view(B, 1)
                    ind_logits = self.base.industry_head(
                        torch.cat([z_doc, v_ind_attn, views['v_noise'], views['v_all'], v_co * hc, v_ind_raw * hi, hc, hi], dim=-1)
                    )
                else:
                    ind_logits = self.base.industry_head(torch.cat([z_doc, v_ind_attn, views['v_noise'], views['v_all']], dim=-1))
                sen_in = torch.cat([views['v_title'], v_sen_attn, views['v_req'], z_doc], dim=-1)
                mgr_in = torch.cat([views['v_title'], v_mgr_attn, views['v_duties'], z_doc], dim=-1)
                ai_in = torch.cat([v_ai_attn, views['v_req'], views['v_duties'], views['v_title']], dim=-1)
            else:
                ind_logits = self.base.industry_head(torch.cat([z_doc, views['v_noise'], views['v_all']], dim=-1))
                sen_in = torch.cat([views['v_title'], views['v_req'], z_doc], dim=-1)
                mgr_in = torch.cat([views['v_title'], views['v_duties'], z_doc], dim=-1)
                ai_in = torch.cat([views['v_req'], views['v_duties'], views['v_title']], dim=-1)

            sen_h = self.base.seniority_trunk(sen_in)
            sen_has_logit = self.base.seniority_has_gate(sen_h).squeeze(-1)
            sen_cls_logits = self.base.seniority_cls_head(sen_h)
            sen_coral_logits = self.base.seniority_coral_w(sen_h) + self.base.seniority_coral_bias.unsqueeze(0)
            mgr_logits = self.base.manager_head(mgr_in)
            ai_logits = self.base.ai_head(ai_in)

            if self.use_cross_cond:
                cond_vec = torch.cat([
                    torch.softmax(ind_logits, dim=-1),
                    torch.softmax(sen_cls_logits, dim=-1),
                    torch.sigmoid(sen_has_logit).unsqueeze(-1),
                    torch.softmax(mgr_logits, dim=-1),
                ], dim=-1)
                z_delta = self.base.role_cond_net(cond_vec)
                gate = torch.tanh(self.base.role_cond_gate.float())
                z_role_out = F.normalize(z_doc + gate * z_delta, p=2, dim=-1, eps=1e-6)
                cos_l2 = torch.matmul(z_role_out, self.w_l2_T)
                cos_l1 = torch.matmul(z_role_out, self.w_l1_T)
                cos_oot_max = torch.matmul(z_role_out, self.w_oot_T).max(dim=-1, keepdim=True).values
                l2_logits = self.scale_l2 * torch.cat([cos_l2, cos_oot_max], dim=-1)
                l1_logits = self.scale_l1 * torch.cat([cos_l1, cos_oot_max], dim=-1)
            else:
                z_role_out = z_doc

            if self.arch_variant in ('m4_attn_routed', 'm5_base_native'):
                v_bc = v_body_clean_p if self.arch_variant == 'm5_base_native' else views['v_body_clean']
                sec_in = torch.cat([z_role_out, v_bc, v_sec_attn], dim=-1)
                z_sec = F.normalize(z_role_out + self.base.sec_proj(sec_in), p=2, dim=-1, eps=1e-6)
                sec_cos_all = torch.matmul(z_sec, self.w_l2_T)
                sec_l2_logits = self.sec_scale_val * sec_cos_all

                p_l2_det = torch.softmax(l2_logits[:, :self.num_l2], dim=-1)
                l2_ent = -(p_l2_det * torch.log(p_l2_det.clamp(min=1e-7))).sum(dim=-1, keepdim=True) / math.log(float(self.num_l2))
                top2_cos = torch.topk(cos_l2, k=2, dim=-1).values
                l2_margin = top2_cos[:, 0:1] - top2_cos[:, 1:2]
                pred_p = cos_l2.argmax(dim=-1)
                pred_mask = F.one_hot(pred_p, self.num_l2) > 0
                sec_cos_masked = sec_cos_all.masked_fill(pred_mask, -1.0)
                max_sec_cos = sec_cos_masked.max(dim=-1, keepdim=True).values
                div_doc_sec = 1.0 - (z_role_out * z_sec).sum(dim=-1, keepdim=True)
                hyb_scalars = torch.cat([l2_ent, l2_margin, max_sec_cos, div_doc_sec], dim=-1)
                if self.arch_variant == 'm5_base_native':
                    v_role_hyb = self.base.role_to_t1(z_role_out)
                    hyb_in = torch.cat([v_role_hyb, v_sec_attn, self.base.hybrid_scalar_mlp(hyb_scalars)], dim=-1)
                else:
                    hyb_in = torch.cat([z_role_out, v_sec_attn, hyb_scalars], dim=-1)
                hybrid_logit = self.base.hybrid_gate(hyb_in).squeeze(-1)
            else:
                sec_in = torch.cat([z_role_out, views['v_body_clean']], dim=-1)
                z_sec = F.normalize(z_role_out + self.base.sec_proj(sec_in), p=2, dim=-1, eps=1e-6)
                sec_l2_logits = self.sec_scale_val * torch.matmul(z_sec, self.w_l2_T)
                hybrid_logit = self.base.hybrid_gate(sec_in).squeeze(-1)

        if self.enable_quality_flag:
            qf_logits = self._forward_quality_flag_onnx(
                h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits
            )
        else:
            qf_logits = torch.zeros((B, len(QUALITY_FLAG_LABELS)), dtype=torch.float32, device=h.device)

        # Span proposal branch on refined token features (if cross-conditioned)
        D = h.size(-1)
        h_span_flat = self.base.refine_span_hidden(h.float().reshape(B * K, L, D), z_role_out, B, K)
        h_span_out = h_span_flat.reshape(B, K, L, D)
        zf = zone_logits.float().reshape(B * K, L, NUM_LATENT_ZONES)

        sh = self.base.span_head
        bio_logits = sh.bio_head(h_span_flat)
        q = sh.rope(sh.q_proj(h_span_flat))
        k = sh.rope(sh.k_proj(h_span_flat))
        b_start = bio_logits[..., 1] - bio_logits[..., 0]
        b_end = torch.maximum(bio_logits[..., 1], bio_logits[..., 2]) - bio_logits[..., 0]
        inv_pen = F.relu(torch.logsumexp(zf[..., :2], dim=-1) - torch.logsumexp(zf[..., 2:], dim=-1))

        W = self.max_width
        pad_w = W - 1
        k_pad = F.pad(k, (0, 0, 0, pad_w), value=0.0)
        b_end_pad = F.pad(b_end, (0, pad_w), value=-1e4)
        inv_end_pad = F.pad(inv_pen, (0, pad_w), value=0.0)

        cm_3d = chunk_mask[:, :, None] > 0
        valid_pos = ((is_body_mask > 0) & (attention_mask > 0) & cm_3d).reshape(B * K, L)
        v_end_pad = F.pad(valid_pos.float(), (0, pad_w), value=0.0) > 0.5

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
            l2_logits,
            l1_logits,
            sec_l2_logits,
            hybrid_logit,
            ind_logits,
            sen_has_logit,
            sen_cls_logits,
            sen_coral_logits,
            mgr_logits,
            ai_logits,
            qf_logits,
            zone_logits,
            bio_logits.reshape(B, K, L, 3),
            banded_scores.reshape(B, K, L, W),
            h_span_out,
            z_role_out,
        )


def _export_span_heads_v97_npz(base: XDataUnifiedModelV95, out_path: Path) -> None:
    sh = base.span_head
    lin1 = sh.span_mlp[0]
    ln = sh.span_mlp[2]
    cat_w = F.normalize(sh.cat_weight.detach().float(), dim=-1).cpu().numpy()
    cat_scale = float(sh.cat_log_scale.detach().float().exp().clamp(max=64.0).item())
    with torch.no_grad():
        w_emb = sh.width_norm(sh.width_emb.weight.detach().float()).cpu().numpy()
    if isinstance(sh.latent_zone_proj, nn.Sequential):
        lz_lin = sh.latent_zone_proj[0]
        lz_ln = sh.latent_zone_proj[1]
        lz_extras = {
            'lz_weight': lz_lin.weight.detach().float().cpu().numpy(),
            'lz_bias': lz_lin.bias.detach().float().cpu().numpy(),
            'lz_has_ln_gelu': np.array([1], dtype=np.int64),
            'lz_ln_weight': lz_ln.weight.detach().float().cpu().numpy(),
            'lz_ln_bias': lz_ln.bias.detach().float().cpu().numpy(),
        }
    else:
        lz_extras = {
            'lz_weight': sh.latent_zone_proj.weight.detach().float().cpu().numpy(),
            'lz_bias': sh.latent_zone_proj.bias.detach().float().cpu().numpy(),
            'lz_has_ln_gelu': np.array([0], dtype=np.int64),
            'lz_ln_weight': np.ones((sh.latent_zone_proj.out_features,), dtype=np.float32),
            'lz_ln_bias': np.zeros((sh.latent_zone_proj.out_features,), dtype=np.float32),
        }
    np.savez(
        out_path,
        width_emb=w_emb,
        **lz_extras,
        mlp_weight=lin1.weight.detach().float().cpu().numpy(),
        mlp_bias=lin1.bias.detach().float().cpu().numpy(),
        ln_weight=ln.weight.detach().float().cpu().numpy(),
        ln_bias=ln.bias.detach().float().cpu().numpy(),
        cat_weight_norm=cat_w,
        cat_scale=np.array([cat_scale], dtype=np.float32),
        assert_weight=sh.assert_head.weight.detach().float().cpu().numpy(),
        assert_bias=sh.assert_head.bias.detach().float().cpu().numpy(),
    )


def _softmax_np(arr: np.ndarray) -> np.ndarray:
    m = arr.max(axis=-1, keepdims=True)
    ex = np.exp(arr - m)
    return ex / np.maximum(1e-12, ex.sum(axis=-1, keepdims=True))


def _erf_approx_np(x: np.ndarray) -> np.ndarray:
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf_approx_np(x / math.sqrt(2.0)))


def _numpy_span_details_v97(
    h_row: np.ndarray,
    z_logits_row: np.ndarray,
    s_idx: np.ndarray,
    e_idx: np.ndarray,
    sp_weights: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    L, D = h_row.shape
    zp = _softmax_np(z_logits_row.astype(np.float32))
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
    lz = np.concatenate([z_span, z_clause], axis=-1).astype(np.float32) @ sp_weights['lz_weight'].T + sp_weights['lz_bias']
    if int(sp_weights.get('lz_has_ln_gelu', [0])[0]) == 1:
        lz_mean = lz.mean(axis=-1, keepdims=True)
        lz_var = lz.var(axis=-1, keepdims=True)
        lz = ((lz - lz_mean) / np.sqrt(lz_var + 1e-5)) * sp_weights['lz_ln_weight'] + sp_weights['lz_ln_bias']
        lz = _gelu_np(lz)

    x = np.concatenate([h_s, h_e, h_mean, h_left, h_right, w_emb, lz], axis=-1).astype(np.float32)
    z = _gelu_np(x @ sp_weights['mlp_weight'].T + sp_weights['mlp_bias'])
    mean = z.mean(axis=-1, keepdims=True)
    var = z.var(axis=-1, keepdims=True)
    feat = ((z - mean) / np.sqrt(var + 1e-5)) * sp_weights['ln_weight'] + sp_weights['ln_bias']
    feat_norm = feat / np.maximum(1e-12, np.linalg.norm(feat, axis=-1, keepdims=True))
    cat_logits = float(sp_weights['cat_scale'][0]) * (feat_norm @ sp_weights['cat_weight_norm'].T)
    assert_logits = feat @ sp_weights['assert_weight'].T + sp_weights['assert_bias']
    return cat_logits, assert_logits


def partition_outlier_nodes_v97(fp32_onnx_path: Path) -> dict[str, list[str]]:
    """Identify FFN output.dense outlier nodes & non-encoder task head nodes to keep in FP32."""
    proto = onnx.load(str(fp32_onnx_path))
    all_mm = [n.name for n in proto.graph.node if n.op_type in ('MatMul', 'Gemm') and n.name]
    head_nodes: list[str] = []
    ffn_out_nodes: list[str] = []
    for name in all_mm:
        low = name.lower()
        if any(k in low for k in _HEAD_NODE_KEYWORDS) or 'encoder' not in low:
            head_nodes.append(name)
        elif ('/output/dense/' in low or '/output/dense_' in low) and '/attention/' not in low:
            ffn_out_nodes.append(name)
    head_set = set(head_nodes)
    ffn_set = set(ffn_out_nodes)
    excluded = sorted(head_set | ffn_set)
    encoder_all = [n for n in all_mm if n not in head_set]
    encoder_clean = [n for n in all_mm if n not in head_set and n not in ffn_set]
    return {
        'all_mm': all_mm,
        'head_nodes': head_nodes,
        'ffn_out_nodes': ffn_out_nodes,
        'excluded': excluded,
        'encoder_all_to_quantize': encoder_all,
        'encoder_to_quantize': encoder_clean,
    }


def _convert_gemm_to_matmul_safe(proto: onnx.ModelProto) -> onnx.ModelProto:
    """Safely rewrite Gemm nodes to MatMul(+Add) without double-transposing shared weights."""
    init_map = {init.name: init for init in proto.graph.initializer}
    transposed_map: dict[str, str] = {}
    new_nodes: list[onnx.NodeProto] = []

    for node in proto.graph.node:
        if node.op_type != 'Gemm':
            new_nodes.append(node)
            continue
        alpha = 1.0
        beta = 1.0
        trans_a = 0
        trans_b = 0
        for attr in node.attribute:
            if attr.name == 'alpha':
                alpha = float(onnx.helper.get_attribute_value(attr))
            elif attr.name == 'beta':
                beta = float(onnx.helper.get_attribute_value(attr))
            elif attr.name == 'transA':
                trans_a = int(onnx.helper.get_attribute_value(attr))
            elif attr.name == 'transB':
                trans_b = int(onnx.helper.get_attribute_value(attr))
        if alpha != 1.0 or beta != 1.0 or trans_a != 0:
            new_nodes.append(node)
            continue

        weight_name = node.input[1]
        if trans_b == 1:
            if weight_name in init_map:
                if weight_name not in transposed_map:
                    trans_name = f'{weight_name}__transB'
                    arr_t = np.ascontiguousarray(onnx.numpy_helper.to_array(init_map[weight_name]).T)
                    proto.graph.initializer.append(onnx.numpy_helper.from_array(arr_t, name=trans_name))
                    transposed_map[weight_name] = trans_name
                b_input = transposed_map[weight_name]
            else:
                b_input = f'{weight_name}__Transposed'
                new_nodes.append(
                    onnx.helper.make_node(
                        'Transpose',
                        inputs=[weight_name],
                        outputs=[b_input],
                        name=f'{node.name}_Transpose' if node.name else '',
                        perm=[1, 0],
                    )
                )
        else:
            b_input = weight_name

        has_bias = len(node.input) > 2 and bool(node.input[2])
        mm_out = f'{node.output[0]}_MatMul' if has_bias else node.output[0]
        new_nodes.append(
            onnx.helper.make_node(
                'MatMul',
                inputs=[node.input[0], b_input],
                outputs=[mm_out],
                name=f'{node.name}_MatMul' if node.name else '',
            )
        )
        if has_bias:
            new_nodes.append(
                onnx.helper.make_node(
                    'Add',
                    inputs=[mm_out, node.input[2]],
                    outputs=list(node.output),
                    name=f'{node.name}_Add' if node.name else '',
                )
            )

    proto.graph.ClearField('node')
    proto.graph.node.extend(new_nodes)

    if transposed_map:
        still_used = {inp for n in proto.graph.node for inp in n.input}
        unreferenced = set(transposed_map.keys()) - still_used
        if unreferenced:
            kept_inits = [init for init in proto.graph.initializer if init.name not in unreferenced]
            proto.graph.ClearField('initializer')
            proto.graph.initializer.extend(kept_inits)
            kept_inputs = [vi for vi in proto.graph.input if vi.name not in unreferenced]
            proto.graph.ClearField('input')
            proto.graph.input.extend(kept_inputs)

    return onnx.shape_inference.infer_shapes(proto)


def quantize_per_channel_mixed_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    *,
    exclude_ffn_out: bool = True,
    reduce_range: bool = True,
    extra_exclude_patterns: tuple[str, ...] = (),
) -> dict[str, int | bool]:
    """Quantize encoder linear layers with per_channel=True QInt8 while keeping outlier/head nodes in FP32."""
    prequant_path = int8_onnx_path.with_suffix('.prequant.onnx')
    try:
        proto = _convert_gemm_to_matmul_safe(onnx.load(str(fp32_onnx_path)))
        onnx.save(proto, str(prequant_path))
        parts = partition_outlier_nodes_v97(prequant_path)
        nodes_to_exclude = list(parts['excluded'] if exclude_ffn_out else parts['head_nodes'])
        nodes_to_quantize = list(parts['encoder_to_quantize'] if exclude_ffn_out else parts['encoder_all_to_quantize'])
        if extra_exclude_patterns:
            patterns_low = tuple(p.lower() for p in extra_exclude_patterns if p)
            kept_quantize: list[str] = []
            extra_excluded: list[str] = []
            for name in nodes_to_quantize:
                low = name.lower()
                if any(pat in low for pat in patterns_low):
                    extra_excluded.append(name)
                else:
                    kept_quantize.append(name)
            nodes_to_quantize = kept_quantize
            nodes_to_exclude = sorted(set(nodes_to_exclude) | set(extra_excluded))
        quantize_dynamic(
            model_input=str(prequant_path),
            model_output=str(int8_onnx_path),
            op_types_to_quantize=['MatMul'],
            per_channel=True,
            reduce_range=reduce_range,
            weight_type=QuantType.QInt8,
            nodes_to_quantize=nodes_to_quantize,
            nodes_to_exclude=nodes_to_exclude,
            extra_options={
                'MatMulConstBOnly': True,
                'DefaultTensorType': onnx.TensorProto.FLOAT,
            },
        )
    finally:
        prequant_path.unlink(missing_ok=True)
    return {
        'total_matmul_gemm': len(parts['all_mm']),
        'quantized_encoder_nodes': len(nodes_to_quantize),
        'excluded_fp32_nodes': len(nodes_to_exclude),
        'head_nodes': len(parts['head_nodes']),
        'ffn_out_nodes': len(parts['ffn_out_nodes']),
        'reduce_range': bool(reduce_range),
    }


def build_calibration_from_report(report: dict | None, *, default_max_windows: int = MAX_WINDOWS_V9_INFER) -> dict:
    """Convert a V9.5/V9.6/V9.7 training evaluation report into production ONNX manifest calibration."""
    report = report or {}
    c64 = dict(report.get('calibration_float64') or {})
    dev_cal = dict(report.get('dev_calibration') or {})
    f1_cal = dict(dev_cal.get('dev_best_f1') or {})
    thr_ascii = float(f1_cal.get('thr_ascii', 0.0))
    thr_cjk = float(f1_cal.get('thr_cjk', 0.25))

    def _sigmoid(logit: float) -> float:
        return round(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))), 4)

    return {
        'backbone': (report.get('config_flags') or {}).get('backbone') or BACKBONE,
        'max_windows': int(default_max_windows),
        'max_window_tokens': MAX_WINDOW_TOKENS_V7,
        'overlap_chars': WINDOW_OVERLAP_CHARS_V9,
        't2': round(float(c64.get('t2', 1.12)), 4),
        't1': round(float(c64.get('t1', 1.18)), 4),
        'alpha': round(float(c64.get('alpha', 0.0)), 4),
        'thr_ascii': round(thr_ascii, 3),
        'thr_cjk': round(thr_cjk, 3),
        'settle_thr_ascii': _sigmoid(thr_ascii + 1.10),
        'settle_thr_cjk': _sigmoid(thr_cjk + 0.85),
        'grey_thr_ascii': _sigmoid(thr_ascii - 0.65),
        'grey_thr_cjk': _sigmoid(thr_cjk - 0.90),
        'zero_skill_max_bio_prob': 0.08,
        'zero_skill_max_span_prob': 0.18,
        'max_invalid_zone_prob': 0.45,
        'max_negated_zone_prob': 0.55,
        'lzone_negated_idx': 1,
        'span_thresholds': {
            'ascii_settle_min_prob': _sigmoid(thr_ascii),
            'cjk_settle_min_prob': _sigmoid(thr_cjk),
        },
        'tier1_thresholds': {
            'qf_non_jd_min': 0.70,
            'qf_mismatch_min': 0.78,
            'hybrid_min_prob': float(dev_cal.get('hybrid_gate_thr', 0.60)),
            'sen_has_signal_min': float(dev_cal.get('sen_has_thr', 0.30)),
        },
        'hybrid_gate_thr': float(dev_cal.get('hybrid_gate_thr', 0.45)),
        'sen_has_thr': float(dev_cal.get('sen_has_thr', 0.55)),
        'ai_bias': [float(x) for x in (dev_cal.get('ai_bias_dev') or [0.0, 0.0, 0.0, 0.0])],
        'qf_mismatch_thr': 0.65,
        'qf_nonjd_thr': max(0.35, float(dev_cal.get('qf_thr_dev', 0.35))),
        'oot_energy_green_max': -2.5,
        'oot_energy_red_min': 1.0,
        'risk_coverage_thresholds': {
            'green_l2_min': 0.82,
            'green_l1_min': 0.90,
            'green_l1_paired_l2_min': 0.68,
            'green_margin_min': 0.15,
            'green_oot_max': 0.16,
            'red_oot_min': 0.78,
            'red_l2_max': 0.22,
        },
    }


def export_v97_onnx_bundle(
    model: XDataUnifiedModelV95,
    tokenizer_path: str | Path,
    out_dir: str | Path,
    *,
    vocab: dict,
    taxonomy_json_path: str | Path = V4_TAX_JSON_PATH,
    lexicon_path: str | Path | None = LEXICON_V8_PATH,
    model_name: str = 'xdata-unified-onnx-v97',
    onnx_filename: str = 'xdata_unified_v97_int8.onnx',
    report: dict | None = None,
    quantize_word_embeddings: bool = True,
    exclude_ffn_out: bool = True,
    reduce_range: bool = True,
    keep_fp32: bool = False,
    acl_calibration_arrays: dict[str, np.ndarray] | None = None,
    acl_calibration_meta: dict | None = None,
) -> dict:
    """Export any V9.5/V9.6/V9.7 model to a self-contained Per-Channel Mixed INT8 ONNX bundle."""
    t0 = time.time()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    model.eval()

    wrapper = OnnxUnifiedWrapperV97(model, quantize_word_embeddings=quantize_word_embeddings).cpu().eval()
    fp32_name = (
        onnx_filename[: -len('_int8.onnx')] + '_fp32.onnx'
        if onnx_filename.endswith('_int8.onnx')
        else onnx_filename.replace('.onnx', '_fp32.onnx')
    )
    fp32_onnx = out_root / fp32_name
    if fp32_onnx.name == onnx_filename:
        fp32_onnx = out_root / ('fp32_' + onnx_filename)
    int8_onnx = out_root / onnx_filename

    d_ids = torch.ones((2, 2, 16), dtype=torch.long)
    d_attn = torch.ones((2, 2, 16), dtype=torch.long)
    d_attn[1, 0, 10:] = 0
    d_attn[0, 1, 12:] = 0
    d_it = torch.zeros((2, 2, 16), dtype=torch.long); d_it[:, :, 1:4] = 1
    d_ib = torch.zeros((2, 2, 16), dtype=torch.long); d_ib[:, :, 5:15] = 1
    d_ib = d_ib * d_attn
    d_cm = torch.ones((2, 2), dtype=torch.long)
    d_cm[1, 1] = 0
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)
    d_co_ids = torch.ones((2, 8), dtype=torch.long)
    d_co_attn = torch.ones((2, 8), dtype=torch.long)
    d_co_attn[1, 4:] = 0
    d_ind_ids = torch.ones((2, 8), dtype=torch.long)
    d_ind_attn = torch.ones((2, 8), dtype=torch.long)
    d_ind_attn[0, 5:] = 0
    d_hco = torch.tensor([1.0, 0.0], dtype=torch.float32)
    d_hind = torch.tensor([1.0, 0.0], dtype=torch.float32)

    input_names = [
        'input_ids', 'attention_mask', 'is_title_mask', 'is_body_mask', 'chunk_mask', 'has_title',
        'co_input_ids', 'co_attention_mask', 'ind_input_ids', 'ind_attention_mask', 'has_co', 'has_ind_raw',
    ]
    output_names = [
        'role_l2_logits', 'role_l1_logits', 'sec_l2_logits', 'hybrid_logit',
        'industry_logits', 'seniority_has_logit', 'seniority_cls_logits', 'seniority_coral_logits',
        'manager_logits', 'ai_logits', 'quality_flag_logits',
        'zone_logits', 'bio_logits', 'banded_span_scores', 'hidden_states', 'z_doc',
    ]
    dynamic_axes = {
        'input_ids': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'attention_mask': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'is_title_mask': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'is_body_mask': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'chunk_mask': {0: 'batch', 1: 'chunks'},
        'has_title': {0: 'batch'},
        'co_input_ids': {0: 'batch', 1: 'meta_seq'},
        'co_attention_mask': {0: 'batch', 1: 'meta_seq'},
        'ind_input_ids': {0: 'batch', 1: 'meta_seq'},
        'ind_attention_mask': {0: 'batch', 1: 'meta_seq'},
        'has_co': {0: 'batch'},
        'has_ind_raw': {0: 'batch'},
        'role_l2_logits': {0: 'batch'},
        'role_l1_logits': {0: 'batch'},
        'sec_l2_logits': {0: 'batch'},
        'hybrid_logit': {0: 'batch'},
        'industry_logits': {0: 'batch'},
        'seniority_has_logit': {0: 'batch'},
        'seniority_cls_logits': {0: 'batch'},
        'seniority_coral_logits': {0: 'batch'},
        'manager_logits': {0: 'batch'},
        'ai_logits': {0: 'batch'},
        'quality_flag_logits': {0: 'batch'},
        'zone_logits': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'bio_logits': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'banded_span_scores': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'hidden_states': {0: 'batch', 1: 'chunks', 2: 'seq'},
        'z_doc': {0: 'batch'},
    }

    export_kwargs = {}
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        export_kwargs['dynamo'] = False

    torch.onnx.export(
        wrapper,
        (d_ids, d_attn, d_it, d_ib, d_cm, d_ht, d_co_ids, d_co_attn, d_ind_ids, d_ind_attn, d_hco, d_hind),
        str(fp32_onnx),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        **export_kwargs,
    )

    # Parity verification across distinct dynamic shapes & missing metadata mask
    rng = np.random.default_rng(2028)
    v_cap = max(16, int(model.encoder.config.vocab_size) - 1)
    p_ids = torch.tensor(rng.integers(3, v_cap, size=(3, 2, 21)), dtype=torch.long)
    p_attn = torch.ones((3, 2, 21), dtype=torch.long)
    p_attn[1, 0, 15:] = 0
    p_attn[2, 1, 10:] = 0
    p_it = torch.zeros((3, 2, 21), dtype=torch.long); p_it[:, :, 1:5] = 1
    p_ib = torch.zeros((3, 2, 21), dtype=torch.long); p_ib[:, :, 5:15] = 1
    p_ib = p_ib * p_attn
    p_cm = torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.long)
    p_ht = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
    p_co_ids = torch.tensor(rng.integers(3, v_cap, size=(3, 12)), dtype=torch.long)
    p_co_attn = torch.ones((3, 12), dtype=torch.long); p_co_attn[2, 2:] = 0
    p_ind_ids = torch.tensor(rng.integers(3, v_cap, size=(3, 12)), dtype=torch.long)
    p_ind_attn = torch.ones((3, 12), dtype=torch.long); p_ind_attn[1, 2:] = 0
    p_hco = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
    p_hind = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)

    parity_inputs = (p_ids, p_attn, p_it, p_ib, p_cm, p_ht, p_co_ids, p_co_attn, p_ind_ids, p_ind_attn, p_hco, p_hind)
    with torch.no_grad():
        expected = [t.numpy() for t in wrapper(*parity_inputs)]
    fp32_sess = ort.InferenceSession(str(fp32_onnx), providers=['CPUExecutionProvider'])
    sess_input_names = {inp.name for inp in fp32_sess.get_inputs()}
    ort_feeds = {name: val.numpy() for name, val in zip(input_names, parity_inputs) if name in sess_input_names}
    converted = fp32_sess.run(None, ort_feeds)
    for out_meta, ref_arr, ort_arr in zip(fp32_sess.get_outputs(), expected, converted):
        np.testing.assert_allclose(ort_arr, ref_arr, atol=1e-3, rtol=1e-4, err_msg=f'FP32 parity failed: {out_meta.name}')
    del fp32_sess

    # Export & verify Stage-2 NumPy span head weights
    span_npz_path = out_root / 'span_heads.npz'
    _export_span_heads_v97_npz(model, span_npz_path)
    sp_weights = dict(np.load(str(span_npz_path)))
    h_p = torch.tensor(expected[14][0, 0], dtype=torch.float32)
    zl_p = torch.tensor(expected[11][0, 0], dtype=torch.float32)
    s_idx = torch.tensor([5, 7, 9], dtype=torch.long)
    e_idx = torch.tensor([6, 9, 10], dtype=torch.long)
    with torch.no_grad():
        pt_cat, pt_asrt = model.span_head.forward_span_details(
            h_p.unsqueeze(0), zl_p.unsqueeze(0), torch.zeros_like(s_idx), s_idx, e_idx
        )
    np_cat, np_asrt = _numpy_span_details_v97(h_p.numpy(), zl_p.numpy(), s_idx.numpy(), e_idx.numpy(), sp_weights)
    np.testing.assert_allclose(np_cat, pt_cat.numpy(), atol=1e-4, rtol=1e-4, err_msg='Stage2 cat parity')
    np.testing.assert_allclose(np_asrt, pt_asrt.numpy(), atol=1e-4, rtol=1e-4, err_msg='Stage2 assert parity')

    quant_stats = quantize_per_channel_mixed_int8(
        fp32_onnx, int8_onnx, exclude_ffn_out=exclude_ffn_out, reduce_range=reduce_range
    )

    # Copy tokenizer.json if available
    tok_src = Path(tokenizer_path)
    tok_json = tok_src / 'tokenizer.json' if tok_src.is_dir() else tok_src
    if tok_json.is_file():
        shutil.copy2(tok_json, out_root / 'tokenizer.json')

    v4_data = json.loads(Path(taxonomy_json_path).read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)
    lexicon = json.loads(Path(lexicon_path).read_text(encoding='utf-8')) if lexicon_path and Path(lexicon_path).is_file() else {}
    calib_cfg = build_calibration_from_report(report)

    acl_meta = dict(acl_calibration_meta or {})
    if acl_calibration_arrays:
        acl_fn = str(acl_meta.get('acl_calibration_file') or 'acl_calibration.npz')
        acl_meta['acl_calibration_file'] = acl_fn
        np.savez(out_root / acl_fn, **{k: np.asarray(v, dtype=np.float32) for k, v in acl_calibration_arrays.items()})
        for k in ('conformal', 'osr_calibration', 'multiview_calibration'):
            if k in acl_meta:
                calib_cfg[k] = acl_meta[k]

    manifest = {
        'schema_version': 2,
        'model_name': model_name,
        'onnx_filename': onnx_filename,
        'version': 'v97',
        'arch_variant': model.arch_variant,
        'chunker_version': 'v9_sp_dychunk',
        'taxonomy_version': v4_idx.version,
        'taxonomy_fingerprint': v4_idx.fingerprint,
        'num_oot_protos': int(model.role_head.w_oot.shape[0]),
        'skill_categories': list(SKILL_CATEGORIES_V8),
        'skill_assertions': list(SKILL_ASSERTIONS),
        'tier1_vocab': {
            'industry_labels': list(INDUSTRY_LABELS),
            'seniority_spec_labels': list(SENIORITY_SPEC_LABELS),
            'seniority_all_labels': list(SENIORITY_ALL_LABELS),
            'manager_labels': list(MANAGER_LABELS),
            'ai_adoption_labels': list(AI_ADOPTION_LABELS),
            'quality_flag_labels': list(QUALITY_FLAG_LABELS),
        },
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
    for k in ('acl_calibration_file', 'conformal', 'osr_calibration', 'multiview_calibration'):
        if k in acl_meta:
            manifest[k] = acl_meta[k]
    (out_root / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')

    if not keep_fp32 and fp32_onnx.exists():
        fp32_onnx.unlink()

    return {
        'model_name': model_name,
        'out_dir': str(out_root),
        'int8_mb': round(int8_onnx.stat().st_size / (1024 * 1024), 2),
        'quant_stats': quant_stats,
        'elapsed_sec': round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Export V9.5/V9.6/V9.7 checkpoint to Per-Channel Mixed INT8 ONNX')
    parser.add_argument('--ckpt', type=Path, required=True, help='Path to .pt checkpoint')
    parser.add_argument('--arch', default='m5_base_native',
                        choices=('m1_naive_flat', 'm2_zone_routed', 'm3_cross_conditioned', 'm4_attn_routed', 'm5_base_native'))
    parser.add_argument('--backbone', default='intfloat/multilingual-e5-base')
    parser.add_argument('--report-json', type=Path, default=None, help='Training eval report JSON for calibration')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_BUNDLE_V97_DIR)
    parser.add_argument('--model-name', default='xdata-unified-onnx-v97')
    parser.add_argument('--onnx-filename', default='xdata_unified_v97_int8.onnx')
    parser.add_argument('--no-company-meta', action='store_true')
    parser.add_argument('--no-quality-flag', action='store_true')
    parser.add_argument('--enable-cross-cond', action='store_true')
    parser.add_argument('--keep-fp32', action='store_true')
    parser.add_argument('--taxonomy-csv', type=Path, default=V4_TAX_CSV_PATH, help='Taxonomy CSV path (V4 or V5)')
    parser.add_argument('--taxonomy-json', type=Path, default=V4_TAX_JSON_PATH, help='Taxonomy JSON path (V4 or V5)')
    parser.add_argument('--lexicon-json', type=Path, default=LEXICON_V8_PATH, help='Approved skill lexicon JSON path')
    parser.add_argument('--dev-splits-jsonl', type=Path, default=None, help='Optional splits JSONL for dev ACL calibration')
    parser.add_argument('--acl-threads', type=int, default=4)
    args = parser.parse_args()

    report = json.loads(args.report_json.read_text(encoding='utf-8')) if args.report_json and args.report_json.is_file() else None
    vocab = load_taxonomy_vocab(args.taxonomy_csv)
    tok_dir = CKPT_DIR / 'tokenizer'
    if not (tok_dir / 'tokenizer.json').is_file():
        tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
        tok_dir.mkdir(parents=True, exist_ok=True)
        tok.save_pretrained(str(tok_dir))

    model = XDataUnifiedModelV95(
        args.backbone,
        num_l2=len(vocab['l2_labels']),
        num_l1=len(vocab['l1_labels']),
        num_oot_protos=NUM_OOT_PROTOS_V6,
        num_skill_cats=len(SKILL_CATEGORIES_V8),
        arch_variant=args.arch,
        backbone_from_config=True,
        enable_cross_cond=args.enable_cross_cond,
        use_company_meta=not args.no_company_meta,
        enable_quality_flag=not args.no_quality_flag,
    )
    sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        sd = sd['model_state_dict']
    model.load_state_dict(sd, strict=True)

    summary = export_v97_onnx_bundle(
        model,
        tok_dir,
        args.out_dir,
        vocab=vocab,
        taxonomy_json_path=args.taxonomy_json,
        lexicon_path=args.lexicon_json,
        model_name=args.model_name,
        onnx_filename=args.onnx_filename,
        report=report,
        keep_fp32=args.keep_fp32,
    )
    if args.dev_splits_jsonl and args.dev_splits_jsonl.is_file():
        from build_v97_acl_calibration import calibrate_onnx_bundle_on_dev

        acl_summary = calibrate_onnx_bundle_on_dev(
            args.out_dir,
            args.dev_splits_jsonl,
            args.ckpt,
            threads=args.acl_threads,
        )
        summary['acl_calibration'] = acl_summary
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
