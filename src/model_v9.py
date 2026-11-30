"""XData V9 Architecture (SP-DyChunk):
Upgrades V8 to handle arbitrary K windows (K > 4, e.g. K=6..12) efficiently in O(K*L^2 + K^2):
1. Rotary Chunk Positional Encoding (ChunkRoPE) inside a 2-layer Pre-LN CrossChunkTransformer
   so cross-chunk document reasoning extrapolates smoothly to longer unseen K at inference.
2. Zone-Gated Hierarchical Chunk Attention Pooling in RoleHead: weights each window's summary
   by learned relevance + per-window non-noise zone density (1 - p(NOISE)), preventing long
   boilerplate windows from diluting the document representation.
3. 100% ONNX dynamic-axis compatible (chunks axis {1: 'chunks'} supports arbitrary K at CPU INT8 runtime).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from model import SKILL_ASSERTIONS, SinusoidalRoPE
from model_v7 import BandedSpanHeadV7, LatentZoneSalienceHead
from raw_chunker import NUM_LATENT_ZONES
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8


class RotaryCrossChunkFusionV9(nn.Module):
    """2-layer Pre-LN Cross-Chunk Transformer with 1D RoPE over window positions (supports optional bottleneck)."""

    def __init__(
        self,
        hidden_size: int = 384,
        num_heads: int = 6,
        num_layers: int = 2,
        use_chunk_rope: bool = True,
        *,
        bottleneck_dim: int | None = None,
        ctx_gate_init: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        cc_dim = int(bottleneck_dim) if bottleneck_dim is not None else hidden_size
        self.cc_dim = cc_dim
        self.num_heads = max(4, cc_dim // 64) if bottleneck_dim is not None else num_heads
        self.head_dim = cc_dim // self.num_heads
        self.use_chunk_rope = use_chunk_rope
        if bottleneck_dim is not None:
            self.in_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, cc_dim))
            self.out_proj = nn.Linear(cc_dim, hidden_size)
        else:
            self.in_proj = None
            self.out_proj = None
        self.chunk_rope = SinusoidalRoPE(self.head_dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'norm1': nn.LayerNorm(cc_dim),
                'q': nn.Linear(cc_dim, cc_dim),
                'k': nn.Linear(cc_dim, cc_dim),
                'v': nn.Linear(cc_dim, cc_dim),
                'o': nn.Linear(cc_dim, cc_dim),
                'norm2': nn.LayerNorm(cc_dim),
                'ffn': nn.Sequential(
                    nn.Linear(cc_dim, cc_dim * 2),
                    nn.GELU(),
                    nn.Linear(cc_dim * 2, cc_dim),
                ),
            })
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(cc_dim)
        self.ctx_gate = nn.Parameter(torch.full((hidden_size,), float(ctx_gate_init)))

    def forward(
        self,
        h_local: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, K, L, D = h_local.shape
        hf = h_local.float()
        attn_f = attention_mask.unsqueeze(-1).float()
        v_mean = (hf * attn_f).sum(dim=2) / attn_f.sum(dim=2).clamp(min=1.0)
        x = 0.5 * hf[:, :, 0, :] + 0.5 * v_mean  # (B, K, D)
        if self.in_proj is not None:
            x = self.in_proj(x)

        H, Dh = self.num_heads, self.head_dim
        cc_dim = H * Dh
        safe_cm = torch.cat([torch.ones_like(chunk_mask[:, :1]), chunk_mask[:, 1:]], dim=1)
        cm_k = safe_cm[:, None, None, :] > 0

        for layer in self.layers:
            xn = layer['norm1'](x)
            q = layer['q'](xn).view(B, K, H, Dh).transpose(1, 2)  # (B, H, K, Dh)
            k = layer['k'](xn).view(B, K, H, Dh).transpose(1, 2)
            v = layer['v'](xn).view(B, K, H, Dh).transpose(1, 2)
            # Apply 1D RoPE along chunk axis K for relative chunk-order awareness
            if self.use_chunk_rope:
                q = self.chunk_rope(q.reshape(B * H, K, Dh)).view(B, H, K, Dh)
                k = self.chunk_rope(k.reshape(B * H, K, Dh)).view(B, H, K, Dh)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh)
            scores = scores.masked_fill(~cm_k, -1e4)
            weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(weights, v).transpose(1, 2).reshape(B, K, cc_dim)
            x = x + layer['o'](attn_out)
            x = x + layer['ffn'](layer['norm2'](x))

        c_global = self.final_norm(x)
        if self.out_proj is not None:
            c_global = self.out_proj(c_global)
        gate = torch.tanh(self.ctx_gate.float()).view(1, 1, 1, D)
        h_fused = hf + gate * c_global.unsqueeze(2)
        return h_fused * chunk_mask.float().view(B, K, 1, 1)


class ZoneGatedRoleHeadV9(nn.Module):
    """Long-context Role Head with Zone-Gated Chunk Attention Pooling + 24 Spherical OOT Prototypes."""

    def __init__(
        self,
        hidden_size: int = 384,
        num_l2: int = 81,
        num_l1: int = 16,
        num_oot_protos: int = 24,
        *,
        role_dim: int | None = None,
        fusion_dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.role_dim = int(role_dim) if role_dim is not None else int(hidden_size)
        self.attn_scorer = nn.Linear(hidden_size, 2)
        self.chunk_scorer = nn.Linear(hidden_size, 1)
        self.salience_scale = nn.Parameter(torch.tensor(1.0))
        self.chunk_salience_scale = nn.Parameter(torch.tensor(1.0))
        in_dim = hidden_size * 4 + 1  # [v_title, v_body_0, v_body_1, v_chunk_gated, has_title]
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, self.role_dim),
            nn.LayerNorm(self.role_dim),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(self.role_dim, self.role_dim),
        )
        self.w_l2 = nn.Parameter(torch.randn(num_l2, self.role_dim) * 0.05)
        self.w_l1 = nn.Parameter(torch.randn(num_l1, self.role_dim) * 0.05)
        self.w_oot = nn.Parameter(torch.randn(num_oot_protos, self.role_dim) * 0.05)
        self.log_scale_l2 = nn.Parameter(torch.tensor(math.log(20.0)))
        self.log_scale_l1 = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(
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

        zone_probs_4d = torch.softmax(zone_logits.float(), dim=-1)  # (B, K, L, Z)
        valid_sal_4d = (1.0 - zone_probs_4d[..., 0]).clamp(min=1e-4)  # non-NOISE prob

        sal_bias = self.salience_scale.float().clamp(min=0.0, max=4.0) * torch.log(valid_sal_4d.reshape(B, K * L)).unsqueeze(-1)
        scores = (self.attn_scorer(h_flat) + sal_bias).masked_fill(~body_flat.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=1)  # (B, K*L, 2)
        v_body = torch.bmm(weights.transpose(1, 2), h_flat).reshape(B, D * 2)

        # Zone-Gated Hierarchical Chunk Pooling (replaces naive uniform mean over K chunks!)
        attn_4d_f = attn_3d.float()
        chunk_non_noise = (valid_sal_4d * attn_4d_f).sum(dim=2) / attn_4d_f.sum(dim=2).clamp(min=1.0)  # (B, K)
        chunk_cls = hf[:, :, 0, :]  # (B, K, D)
        c_scores = self.chunk_scorer(chunk_cls).squeeze(-1) + self.chunk_salience_scale.float().clamp(0.0, 4.0) * torch.log(chunk_non_noise.clamp(min=1e-4))
        c_scores = c_scores.masked_fill(chunk_mask <= 0, -1e4)
        c_weights = torch.softmax(c_scores, dim=1).unsqueeze(-1)  # (B, K, 1)
        v_chunk_gated = (chunk_cls * c_weights).sum(dim=1)  # (B, D)

        fused = self.fusion(torch.cat([v_title, v_body, v_chunk_gated, has_title.float().unsqueeze(-1)], dim=-1))
        z = F.normalize(fused, p=2, dim=-1)

        w_l2_n = F.normalize(self.w_l2.float(), p=2, dim=-1)
        w_l1_n = F.normalize(self.w_l1.float(), p=2, dim=-1)
        w_oot_n = F.normalize(self.w_oot.float(), p=2, dim=-1)

        cos_l2 = torch.matmul(z, w_l2_n.t())
        cos_l1 = torch.matmul(z, w_l1_n.t())
        cos_oot_all = torch.matmul(z, w_oot_n.t())
        cos_oot_max = cos_oot_all.max(dim=-1, keepdim=True).values

        scale_l2 = self.log_scale_l2.float().exp().clamp(max=64.0)
        scale_l1 = self.log_scale_l1.float().exp().clamp(max=64.0)
        l2_logits = scale_l2 * torch.cat([cos_l2, cos_oot_max], dim=-1)
        l1_logits = scale_l1 * torch.cat([cos_l1, cos_oot_max], dim=-1)
        return l2_logits, l1_logits, cos_l2, z


class XDataUnifiedModelV9(nn.Module):
    """XData V9 Unified Long-Context Architecture (SP-DyChunk: RoPE Cross-Chunk + Zone-Gated Chunk Pooling)."""

    def __init__(
        self,
        backbone_name: str,
        num_l2: int = 81,
        num_l1: int = 16,
        num_oot_protos: int = 24,
        num_skill_cats: int = len(SKILL_CATEGORIES_V8),
        num_assertions: int = len(SKILL_ASSERTIONS),
        *,
        backbone_from_config: bool = False,
        base_native: bool = False,
    ):
        super().__init__()
        if backbone_from_config:
            config = AutoConfig.from_pretrained(backbone_name, local_files_only=True)
            try:
                self.encoder = AutoModel.from_config(config, attn_implementation='eager')
            except TypeError:
                self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = int(self.encoder.config.hidden_size)
        self.hidden_size = hidden
        if base_native:
            cc_bn = 256 if hidden > 512 else None
            self.cross_chunk = RotaryCrossChunkFusionV9(
                hidden_size=hidden,
                num_heads=(max(4, cc_bn // 64) if cc_bn else max(6, hidden // 64)),
                num_layers=2,
                bottleneck_dim=cc_bn,
                ctx_gate_init=0.10,
            )
            self.zone_head = LatentZoneSalienceHead(hidden_size=hidden, num_zones=NUM_LATENT_ZONES)
            self.role_head = ZoneGatedRoleHeadV9(
                hidden_size=hidden,
                num_l2=num_l2,
                num_l1=num_l1,
                num_oot_protos=num_oot_protos,
                role_dim=min(512, hidden),
                fusion_dropout=0.20,
            )
            self.span_head = BandedSpanHeadV7(
                hidden_size=hidden,
                num_cats=num_skill_cats,
                num_asserts=num_assertions,
                gp_dim=(96 if hidden > 512 else 64),
                span_hidden=(384 if hidden > 512 else 256),
                aux_dim=(64 if hidden > 512 else 32),
                span_dropout=0.15,
                norm_aux=True,
            )
        else:
            self.cross_chunk = RotaryCrossChunkFusionV9(hidden_size=hidden, num_heads=max(6, hidden // 64), num_layers=2)
            self.zone_head = LatentZoneSalienceHead(hidden_size=hidden, num_zones=NUM_LATENT_ZONES)
            self.role_head = ZoneGatedRoleHeadV9(
                hidden_size=hidden,
                num_l2=num_l2,
                num_l1=num_l1,
                num_oot_protos=num_oot_protos,
            )
            self.span_head = BandedSpanHeadV7(
                hidden_size=hidden,
                num_cats=num_skill_cats,
                num_asserts=num_assertions,
            )

    def encode_windows(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, L = input_ids.shape
        h_local = self.encoder(
            input_ids=input_ids.reshape(B * K, L),
            attention_mask=attention_mask.reshape(B * K, L),
        ).last_hidden_state.reshape(B, K, L, -1)
        h_fused = self.cross_chunk(h_local, attention_mask, chunk_mask)
        zone_logits = self.zone_head(h_fused)
        return h_fused, zone_logits

    def encode_windows_frozen_encoder(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen backbone in no_grad while keeping CrossChunk + ZoneHead trainable for LP-FT warmup."""
        B, K, L = input_ids.shape
        with torch.no_grad():
            h_local = self.encoder(
                input_ids=input_ids.reshape(B * K, L),
                attention_mask=attention_mask.reshape(B * K, L),
            ).last_hidden_state.reshape(B, K, L, -1).detach()
        h_fused = self.cross_chunk(h_local, attention_mask, chunk_mask)
        zone_logits = self.zone_head(h_fused)
        return h_fused, zone_logits

    def forward_role(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, zone_logits = self.encode_windows(input_ids, attention_mask, chunk_mask)
        l2_l, l1_l, cos_l2, z = self.role_head(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)
        return l2_l, l1_l, cos_l2, z, zone_logits

    def forward_all(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
    ):
        B, K, L = input_ids.shape
        h, zone_logits = self.encode_windows(input_ids, attention_mask, chunk_mask)
        l2_logits, l1_logits, cos_l2, z_doc = self.role_head(
            h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits,
        )
        attn_flat = (attention_mask * chunk_mask[:, :, None]).reshape(B * K, L)
        body_flat = (is_body_mask * chunk_mask[:, :, None]).reshape(B * K, L)
        band_scores, bio_logits, valid_band = self.span_head.forward_proposal(
            h.reshape(B * K, L, -1),
            attn_flat,
            body_flat,
            zone_logits.reshape(B * K, L, NUM_LATENT_ZONES),
        )
        W = band_scores.shape[-1]
        return (
            h,
            zone_logits,
            band_scores.reshape(B, K, L, W),
            bio_logits.reshape(B, K, L, 3),
            valid_band.reshape(B, K, L, W),
            l2_logits,
            l1_logits,
            cos_l2,
            z_doc,
        )
