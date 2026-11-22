"""v7 Unified Architecture: Full-Text Multi-Window Cross-Chunk Fusion, Learned Zone Salience, Banded Pointer, and PU Loss."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from model import SKILL_ASSERTIONS, SKILL_CATEGORIES, SinusoidalRoPE
from raw_chunker import MAX_SPAN_WIDTH_V7, NUM_LATENT_ZONES


class CrossChunkContextFusion(nn.Module):
    """Lightweight global self-attention exchanging job-level context across all K text windows."""

    def __init__(self, hidden_size: int = 384, num_heads: int = 6):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        # Zero-init gate ensures clean identity behavior at warm-start Step 0
        self.ctx_gate = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self,
        h_local: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> torch.Tensor:
        # h_local: (B, K, L, D), attention_mask: (B, K, L), chunk_mask: (B, K)
        B, K, L, D = h_local.shape
        hf = h_local.float()
        attn_f = attention_mask.unsqueeze(-1).float()
        v_mean = (hf * attn_f).sum(dim=2) / attn_f.sum(dim=2).clamp(min=1.0)
        c_in = 0.5 * hf[:, :, 0, :] + 0.5 * v_mean  # (B, K, D)

        H, Dh = self.num_heads, self.head_dim
        q = self.q_proj(c_in).view(B, K, H, Dh).transpose(1, 2)  # (B, H, K, Dh)
        k = self.k_proj(c_in).view(B, K, H, Dh).transpose(1, 2)
        v = self.v_proj(c_in).view(B, K, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh)
        safe_cm = torch.cat([torch.ones_like(chunk_mask[:, :1]), chunk_mask[:, 1:]], dim=1)
        cm_k = safe_cm[:, None, None, :] > 0
        scores = scores.masked_fill(~cm_k, -1e4)
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v).transpose(1, 2).reshape(B, K, D)
        c_global = self.norm(c_in + self.out_proj(out))  # (B, K, D)

        gate = torch.tanh(self.ctx_gate.float()).view(1, 1, 1, D)
        h_fused = hf + gate * c_global.unsqueeze(2)
        return h_fused * chunk_mask.float().view(B, K, 1, 1)


class LatentZoneSalienceHead(nn.Module):
    """Predicts 5-class semantic token role: 0=NOISE, 1=NEGATED, 2=DUTY, 3=REQ_REQUIRED, 4=REQ_PREFERRED."""

    def __init__(self, hidden_size: int = 384, num_zones: int = NUM_LATENT_ZONES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, num_zones),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h.float())


class CrossChunkSalienceRoleHead(nn.Module):
    """Full-document attentive pooling weighted by learned LatentZoneSalience + 24 OOT prototypes."""

    def __init__(
        self,
        hidden_size: int = 384,
        num_l2: int = 63,
        num_l1: int = 12,
        num_oot_protos: int = 24,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.attn_scorer = nn.Linear(hidden_size, 2)
        self.salience_scale = nn.Parameter(torch.tensor(1.0))
        in_dim = hidden_size * 4 + 1  # [v_title, v_body_0, v_body_1, v_cls, has_title]
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
        )
        self.w_l2 = nn.Parameter(torch.randn(num_l2, hidden_size) * 0.05)
        self.w_l1 = nn.Parameter(torch.randn(num_l1, hidden_size) * 0.05)
        self.w_oot = nn.Parameter(torch.randn(num_oot_protos, hidden_size) * 0.05)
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

        zone_probs = torch.softmax(zone_logits.float().reshape(B, K * L, NUM_LATENT_ZONES), dim=-1)
        valid_salience = (1.0 - zone_probs[..., 0]).clamp(min=1e-4)
        sal_bias = self.salience_scale.float().clamp(min=0.0, max=4.0) * torch.log(valid_salience).unsqueeze(-1)
        scores = (self.attn_scorer(h_flat) + sal_bias).masked_fill(~body_flat.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=1)  # (B, K*L, 2)
        v_body = torch.bmm(weights.transpose(1, 2), h_flat).reshape(B, D * 2)

        cm_f = chunk_mask.float().unsqueeze(-1)  # (B, K, 1)
        v_cls = (hf[:, :, 0, :] * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp(min=1.0)

        joint = torch.cat([v_title, v_body, v_cls, has_title.float().unsqueeze(-1)], dim=-1)
        z = F.normalize(self.fusion(joint), dim=-1)

        cos_l2 = torch.matmul(z, F.normalize(self.w_l2.float(), dim=-1).T)
        cos_l1 = torch.matmul(z, F.normalize(self.w_l1.float(), dim=-1).T)
        cos_oot = torch.matmul(z, F.normalize(self.w_oot.float(), dim=-1).T).max(dim=-1, keepdim=True).values

        scale_l2 = self.log_scale_l2.float().exp().clamp(max=64.0)
        scale_l1 = self.log_scale_l1.float().exp().clamp(max=64.0)
        l2_logits = scale_l2 * torch.cat([cos_l2, cos_oot], dim=-1)
        l1_logits = scale_l1 * torch.cat([cos_l1, cos_oot], dim=-1)
        return l2_logits, l1_logits, cos_l2, z


class BandedSpanHeadV7(nn.Module):
    """O(N * L * W) banded RoPE biaffine span proposer + semantic latent-zone Stage-2 classifier."""

    def __init__(
        self,
        hidden_size: int = 384,
        num_cats: int = len(SKILL_CATEGORIES),
        num_asserts: int = len(SKILL_ASSERTIONS),
        max_width: int = MAX_SPAN_WIDTH_V7,
        *,
        gp_dim: int = 64,
        span_hidden: int = 256,
        aux_dim: int = 32,
        span_dropout: float = 0.1,
        norm_aux: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_width = max_width
        self.gp_dim = int(gp_dim)
        self.span_hidden = int(span_hidden)

        self.bio_head = nn.Linear(hidden_size, 3)
        self.q_proj = nn.Linear(hidden_size, self.gp_dim)
        self.k_proj = nn.Linear(hidden_size, self.gp_dim)
        self.rope = SinusoidalRoPE(self.gp_dim)
        self.invalid_zone_pen = nn.Parameter(torch.tensor(1.5))

        self.width_emb = nn.Embedding(max_width, aux_dim)
        self.width_norm = nn.LayerNorm(aux_dim) if norm_aux else nn.Identity()
        self.latent_zone_proj = (
            nn.Sequential(
                nn.Linear(NUM_LATENT_ZONES * 2, aux_dim),
                nn.LayerNorm(aux_dim),
                nn.GELU(),
            )
            if norm_aux else nn.Linear(NUM_LATENT_ZONES * 2, aux_dim)
        )
        span_in_dim = hidden_size * 5 + aux_dim * 2
        self.span_mlp = nn.Sequential(
            nn.Linear(span_in_dim, self.span_hidden),
            nn.GELU(),
            nn.LayerNorm(self.span_hidden),
            nn.Dropout(span_dropout),
        )
        self.cat_weight = nn.Parameter(torch.randn(num_cats, self.span_hidden) * 0.05)
        self.cat_log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.assert_head = nn.Linear(self.span_hidden, num_asserts)

    def forward_proposal(
        self,
        h_flat: torch.Tensor,
        attn_flat: torch.Tensor,
        body_flat: torch.Tensor,
        zone_logits_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = h_flat.float()
        N, L, _ = hf.shape
        W = self.max_width

        bio_logits = self.bio_head(hf)
        q = self.rope(self.q_proj(hf))
        k = self.rope(self.k_proj(hf))

        b_start = bio_logits[..., 1] - bio_logits[..., 0]
        b_end = torch.maximum(bio_logits[..., 1], bio_logits[..., 2]) - bio_logits[..., 0]

        zf = zone_logits_flat.float()
        invalid_pen = F.relu(torch.logsumexp(zf[..., :2], dim=-1) - torch.logsumexp(zf[..., 2:], dim=-1))

        pad_w = W - 1
        k_pad = F.pad(k, (0, 0, 0, pad_w), value=0.0)
        b_end_pad = F.pad(b_end, (0, pad_w), value=-1e4)
        inv_end_pad = F.pad(invalid_pen, (0, pad_w), value=0.0)
        valid_pos = (body_flat > 0) & (attn_flat > 0)
        v_end_pad = F.pad(valid_pos.float(), (0, pad_w), value=0.0) > 0.5

        # Gather shifted bands [0 .. W-1] using static negative end slices so ONNX traces dynamically for any L
        k_band = torch.stack([k_pad[:, w: (-(pad_w - w) if w < pad_w else None), :] for w in range(W)], dim=2)
        b_end_band = torch.stack([b_end_pad[:, w: (-(pad_w - w) if w < pad_w else None)] for w in range(W)], dim=2)
        inv_end_band = torch.stack([inv_end_pad[:, w: (-(pad_w - w) if w < pad_w else None)] for w in range(W)], dim=2)
        v_end_band = torch.stack([v_end_pad[:, w: (-(pad_w - w) if w < pad_w else None)] for w in range(W)], dim=2)

        s_band = (q.unsqueeze(2) * k_band).sum(dim=-1) / math.sqrt(self.gp_dim)
        pen_scale = self.invalid_zone_pen.float().clamp(min=0.0, max=5.0)
        banded_scores = (
            s_band
            + 0.5 * (b_start.unsqueeze(-1) + b_end_band)
            - pen_scale * 0.5 * (invalid_pen.unsqueeze(-1) + inv_end_band)
        )
        valid_band = valid_pos.unsqueeze(-1) & v_end_band
        banded_scores = banded_scores.masked_fill(~valid_band, -1e4)
        return banded_scores, bio_logits, valid_band

    def forward_span_details(
        self,
        h_flat: torch.Tensor,
        zone_logits_flat: torch.Tensor,
        b_idx: torch.Tensor,
        s_idx: torch.Tensor,
        e_idx: torch.Tensor,
        *,
        attn_flat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hf = h_flat.float()
        zp = torch.softmax(zone_logits_flat.float(), dim=-1)
        N, L, D = hf.shape

        h_s = hf[b_idx, s_idx]
        h_e = hf[b_idx, e_idx]
        if attn_flat is not None:
            m_f = (attn_flat > 0).float()
            hf_m = hf * m_f.unsqueeze(-1)
            zp_m = zp * m_f.unsqueeze(-1)
            cumsum_m = torch.cat([torch.zeros((N, 1), device=hf.device, dtype=torch.float32), m_f.cumsum(dim=1)], dim=1)
            cumsum_h = torch.cat([torch.zeros((N, 1, D), device=hf.device, dtype=torch.float32), hf_m.cumsum(dim=1)], dim=1)
            cumsum_z = torch.cat([torch.zeros((N, 1, NUM_LATENT_ZONES), device=hf.device, dtype=torch.float32), zp_m.cumsum(dim=1)], dim=1)

            def _seg_den(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return (cumsum_m[b_idx, b] - cumsum_m[b_idx, a]).clamp(min=1.0).unsqueeze(-1)
        else:
            cumsum_h = torch.cat([torch.zeros((N, 1, D), device=hf.device, dtype=torch.float32), hf.cumsum(dim=1)], dim=1)
            cumsum_z = torch.cat([torch.zeros((N, 1, NUM_LATENT_ZONES), device=hf.device, dtype=torch.float32), zp.cumsum(dim=1)], dim=1)

            def _seg_den(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return (b - a).clamp(min=1).unsqueeze(-1).float()

        lengths = _seg_den(s_idx, e_idx + 1)
        h_mean = (cumsum_h[b_idx, e_idx + 1] - cumsum_h[b_idx, s_idx]) / lengths
        z_span = (cumsum_z[b_idx, e_idx + 1] - cumsum_z[b_idx, s_idx]) / lengths

        left_s = (s_idx - 6).clamp(min=0)
        left_e = s_idx
        h_left = (cumsum_h[b_idx, left_e] - cumsum_h[b_idx, left_s]) / _seg_den(left_s, left_e)

        right_s = (e_idx + 1).clamp(max=L)
        right_e = (e_idx + 7).clamp(max=L)
        h_right = (cumsum_h[b_idx, right_e] - cumsum_h[b_idx, right_s]) / _seg_den(right_s, right_e)

        ctx_s = (s_idx - 6).clamp(min=0)
        ctx_e = (e_idx + 7).clamp(max=L)
        z_clause = (cumsum_z[b_idx, ctx_e] - cumsum_z[b_idx, ctx_s]) / _seg_den(ctx_s, ctx_e)

        widths = (e_idx - s_idx).clamp(min=0, max=self.max_width - 1)
        w_emb = self.width_norm(self.width_emb(widths).float())
        lz_emb = self.latent_zone_proj(torch.cat([z_span, z_clause], dim=-1))

        feat = self.span_mlp(torch.cat([h_s, h_e, h_mean, h_left, h_right, w_emb, lz_emb], dim=-1))
        feat_norm = F.normalize(feat, dim=-1)
        w_norm = F.normalize(self.cat_weight.float(), dim=-1)
        cat_logits = self.cat_log_scale.float().exp().clamp(max=64.0) * torch.matmul(feat_norm, w_norm.T)
        assert_logits = self.assert_head(feat)
        return cat_logits, assert_logits


class XDataUnifiedModelV7(nn.Module):
    """End-to-end raw-text multi-window unified model without runtime rule preprocessing."""

    def __init__(
        self,
        backbone_name: str = 'intfloat/multilingual-e5-small',
        num_l2: int = 63,
        num_l1: int = 12,
        num_oot_protos: int = 24,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.encoder = AutoModel.from_pretrained(backbone_name, attn_implementation='eager').float()
        hid = self.encoder.config.hidden_size
        self.cross_chunk = CrossChunkContextFusion(hid, num_heads=6)
        self.zone_head = LatentZoneSalienceHead(hid, num_zones=NUM_LATENT_ZONES)
        self.span_head = BandedSpanHeadV7(hid)
        self.role_head = CrossChunkSalienceRoleHead(
            hid, num_l2=num_l2, num_l1=num_l1, num_oot_protos=num_oot_protos
        )

    def encode_windows(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, L = input_ids.shape
        flat_ids = input_ids.reshape(B * K, L)
        flat_mask = attention_mask.reshape(B * K, L)
        # Keep token 0 valid inside padded chunks so attention softmax never sees an all-zero row
        safe_mask = torch.cat([torch.ones_like(flat_mask[:, :1]), flat_mask[:, 1:]], dim=1)
        h_local = self.encoder(input_ids=flat_ids, attention_mask=safe_mask).last_hidden_state.reshape(B, K, L, -1)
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
        l2_l, l1_l, cos_l2, z = self.role_head(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)
        h_flat = h.reshape(B * K, L, -1)
        z_flat = zone_logits.reshape(B * K, L, NUM_LATENT_ZONES)
        attn_flat = (attention_mask * chunk_mask[:, :, None]).reshape(B * K, L)
        body_flat = (is_body_mask * chunk_mask[:, :, None]).reshape(B * K, L)
        banded_scores, bio_logits, valid_band = self.span_head.forward_proposal(h_flat, attn_flat, body_flat, z_flat)
        return (
            h,
            zone_logits,
            banded_scores.reshape(B, K, L, self.span_head.max_width),
            bio_logits.reshape(B, K, L, 3),
            valid_band.reshape(B, K, L, self.span_head.max_width),
            l2_l,
            l1_l,
            cos_l2,
            z,
        )


def banded_pu_global_pointer_loss(
    y_true: torch.Tensor,
    banded_scores: torch.Tensor,
    valid_band_mask: torch.Tensor,
    pu_ignore_mask: torch.Tensor,
    noise_neg_mask: torch.Tensor,
    *,
    pos_margin: float = 0.25,
) -> torch.Tensor:
    """Asymmetric Positive-Unlabeled banded ZLPR loss: no penalty on PU lexicon terms, strict push on NOISE/NEGATED."""
    pos_b = (y_true > 0.5) & valid_band_mask
    neg_b = (y_true < 0.5) & valid_band_mask & (~pu_ignore_mask)

    N = banded_scores.size(0)
    sf = banded_scores.float().reshape(N, -1)
    pb = pos_b.reshape(N, -1)
    nb = neg_b.reshape(N, -1)
    nm = noise_neg_mask.reshape(N, -1).float()

    pos_logits = -(sf - pos_margin)
    pos_logits = pos_logits.masked_fill(~pb, -1e4)

    neg_logits = sf + 0.35 * nm
    neg_logits = neg_logits.masked_fill(~nb, -1e4)

    zeros = torch.zeros((N, 1), device=sf.device, dtype=torch.float32)
    loss_pos = torch.logsumexp(torch.cat([pos_logits, zeros], dim=-1), dim=-1)
    loss_neg = torch.logsumexp(torch.cat([neg_logits, zeros], dim=-1), dim=-1)
    return (loss_pos + loss_neg).mean()


def warm_start_v7_from_v6(model_v7: XDataUnifiedModelV7, v6_sd: dict[str, torch.Tensor]) -> tuple[int, int]:
    """Warm-start encoder, role_head (all 24 OOT protos), and span_head cleanly from v6 checkpoint."""
    cur_sd = model_v7.state_dict()
    loaded = 0
    total = len(cur_sd)
    for k, v in v6_sd.items():
        if k in cur_sd and cur_sd[k].shape == v.shape:
            cur_sd[k] = v.float().clone()
            loaded += 1
        elif k == 'span_head.span_mlp.0.weight' and k in cur_sd:
            # Copy context+width columns [0:1952] cleanly; keep latent_zone_proj cols zero/small
            with torch.no_grad():
                w_new = cur_sd[k].clone()
                w_new[:, :1952] = v.float()[:, :1952]
                cur_sd[k] = w_new
                loaded += 1
    model_v7.load_state_dict(cur_sd, strict=True)
    return loaded, total
