"""XData V9.5 Multi-Task Tier-1 Extension Architectures (built cleanly on XData V9 SP-DyChunk).

Supports 4 controlled architectural regimes for empirical ablation on Kaggle T4:
  - m1_naive_flat       : Baseline flat heads reading shared z_doc only (independent 81-class secondary,
                          flat 7-class seniority, flat 3-class manager, flat 18-class industry, flat 4-class AI).
  - m2_zone_routed      : Zone-Routed Structured Multi-Task Architecture:
                          * IndustryHead reads [z_doc, v_noise_company_pool, v_all_mean] (preserves company-intro!)
                          * SeniorityHead: HasSignal Gate (BCE) + 6-class CORAL Ordinal + CE reading [v_title, v_req, z_doc]
                          * ManagerHead: 3-class Logit-Adjusted CE reading [v_title, v_duties, z_doc]
                          * AIAdoptionHead: 4-class Ordinal Logit-Adjusted CE reading [v_req, v_duties, v_title] (NO NOISE!)
                          * SecondaryRoleHead: Residual Dual-Query z_sec sharing spherical w_l2 prototypes + Hybrid Gate
  - m3_cross_conditioned: Builds on m2_zone_routed + Bidirectional Cross-Task Conditioning:
                          * Projects soft Industry (18d) + Seniority (6+1d) + Manager (3d) posteriors into a
                            zero-gate-initialized residual refinement on z_doc before Role classification.
                          * Adds Context-Gated Residual refinement on token features before SpanHead.
  - m4_attn_routed      : Attention-Query Zone-Routed + Uncertainty-Aware Hybrid Gate:
                          * Adds 5 task-specific 2-query attention pools over token states h (with zone masks
                            strictly isolating AI attention from NOISE/NEGATED and solving industry dilution).
                          * Adds primary-uncertainty & secondary-compatibility scalars into HybridGate.
                          * Optionally enables m3 cross-task conditioning via `enable_cross_cond=True`.

All variants load existing XData V9 (SP-DyChunk) weights cleanly via `load_v9_base_weights()` with zero breaking changes.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SKILL_ASSERTIONS
from model_v9 import XDataUnifiedModelV9
from raw_chunker import NUM_LATENT_ZONES
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

SENIORITY_SPEC_LABELS = ('intern', 'entry', 'mid', 'senior', 'lead_principal', 'manager_director')
SENIORITY_ALL_LABELS = SENIORITY_SPEC_LABELS + ('unspecified',)
MANAGER_LABELS = ('false', 'true', 'unspecified')
INDUSTRY_LABELS = (
    'semiconductor_ic',
    'electronics_hardware_mfg',
    'industrial_traditional_mfg',
    'software_internet_ai',
    'gaming_web3_entertainment',
    'finance_insurance_banking',
    'ecommerce_retail_wholesale',
    'fnb_hospitality_travel',
    'healthcare_biotech_pharma',
    'construction_realestate_mep',
    'logistics_transport_auto',
    'media_marketing_creative',
    'education_research_training',
    'professional_legal_hr_consulting',
    'energy_green_utilities',
    'consumer_lifestyle_services',
    'agriculture_public_npo',
    'other_or_unknown',
)
AI_ADOPTION_LABELS = ('none', 'ai_user', 'ai_integrator', 'ai_builder')
QUALITY_FLAG_LABELS = ('clean', 'title_body_mismatch', 'non_jd_or_malformed')


def _masked_zone_pool(h_flat: torch.Tensor, attn_flat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted average over K*L tokens with safe fallback when zone mass is tiny."""
    w = (weights * attn_flat.float()).clamp(min=0.0)
    denom = w.sum(dim=1, keepdim=True)
    fallback = attn_flat.float() / attn_flat.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    use_fb = (denom < 1e-3).float()
    w_norm = (1.0 - use_fb) * (w / denom.clamp(min=1e-3)) + use_fb * fallback
    return F.normalize(torch.bmm(w_norm.unsqueeze(1), h_flat).squeeze(1), p=2, dim=-1, eps=1e-6)


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.15, *, multi_sample_dropout: bool = False):
        super().__init__()
        self.multi_sample_dropout = multi_sample_dropout
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        if multi_sample_dropout:
            self.ms_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.multi_sample_dropout or not self.training:
            return self.net(x)
        h = self.net[2](self.net[1](self.net[0](x)))
        out_layer = self.net[4]
        return torch.stack([out_layer(d(h)) for d in self.ms_drops], dim=0).mean(dim=0)


class _MultiQueryAttnPool(nn.Module):
    """Lightweight multi-query additive attention pooling over token states with optional zone weighting."""

    def __init__(self, dim: int, n_queries: int = 2, hidden: int = 128, out_dim: int | None = None):
        super().__init__()
        self.out_dim = int(out_dim) if out_dim is not None else int(dim)
        self.key_proj = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.query_scores = nn.Linear(hidden, n_queries, bias=False)
        self.out_proj = nn.Linear(dim * n_queries, self.out_dim)

    def forward(
        self,
        h_flat: torch.Tensor,
        attn_flat: torch.Tensor,
        token_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hf = h_flat.float()
        valid = attn_flat.bool()
        scores = self.query_scores(self.key_proj(hf))
        if token_weight is not None:
            tw = token_weight.float().clamp(min=0.0, max=1.0)
            strict_valid = valid & (tw > 0.05)
            valid = torch.where(strict_valid.any(dim=1, keepdim=True), strict_valid, valid)
            scores = scores + 0.5 * torch.log(tw.clamp(min=1e-3)).unsqueeze(-1)
        safe_valid = torch.where(valid.any(dim=1, keepdim=True), valid, torch.ones_like(valid))
        scores = scores.masked_fill(~safe_valid.unsqueeze(-1), -1e4)
        alpha = torch.softmax(scores, dim=1)
        pooled = torch.einsum('bnq,bnd->bqd', alpha, hf).reshape(hf.size(0), -1)
        return F.normalize(self.out_proj(pooled), p=2, dim=-1, eps=1e-6)


class XDataUnifiedModelV95(XDataUnifiedModelV9):
    """Unified V9.5 Multi-Task Model adding all 5 Tier-1 Heads onto XData V9 SP-DyChunk."""

    def __init__(
        self,
        backbone_name: str,
        num_l2: int = 81,
        num_l1: int = 16,
        num_oot_protos: int = 24,
        num_skill_cats: int = len(SKILL_CATEGORIES_V8),
        num_assertions: int = len(SKILL_ASSERTIONS),
        *,
        arch_variant: str = 'm2_zone_routed',
        backbone_from_config: bool = False,
        multi_sample_dropout: bool = False,
        enable_cross_cond: bool = False,
        use_company_meta: bool = False,
        enable_quality_flag: bool = False,
    ):
        super().__init__(
            backbone_name,
            num_l2=num_l2,
            num_l1=num_l1,
            num_oot_protos=num_oot_protos,
            num_skill_cats=num_skill_cats,
            num_assertions=num_assertions,
            backbone_from_config=backbone_from_config,
            base_native=(arch_variant == 'm5_base_native'),
        )
        assert arch_variant in ('m1_naive_flat', 'm2_zone_routed', 'm3_cross_conditioned', 'm4_attn_routed', 'm5_base_native'), arch_variant
        self.arch_variant = arch_variant
        self.multi_sample_dropout = multi_sample_dropout
        self.use_cross_cond = (arch_variant == 'm3_cross_conditioned') or (arch_variant in ('m4_attn_routed', 'm5_base_native') and bool(enable_cross_cond))
        self.use_company_meta = bool(use_company_meta) and (arch_variant in ('m4_attn_routed', 'm5_base_native'))
        self.enable_quality_flag = bool(enable_quality_flag)
        D = self.hidden_size
        role_dim = self.role_head.role_dim
        self.num_l2 = num_l2
        self.num_l1 = num_l1

        if arch_variant == 'm1_naive_flat':
            self.industry_head = nn.Linear(D, len(INDUSTRY_LABELS))
            self.seniority_flat_head = nn.Linear(D, len(SENIORITY_ALL_LABELS))
            self.manager_head = nn.Linear(D, len(MANAGER_LABELS))
            self.ai_head = nn.Linear(D, len(AI_ADOPTION_LABELS))
            self.sec_flat_head = nn.Linear(D, num_l2)
            self.hybrid_gate = nn.Linear(D, 1)
        elif arch_variant == 'm5_base_native':
            v_dim = 256
            pool_hidden = 192
            head_hidden = 384
            drop = 0.20
            self.ind_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=pool_hidden, out_dim=v_dim)
            self.sen_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=pool_hidden, out_dim=v_dim)
            self.mgr_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=pool_hidden, out_dim=v_dim)
            self.ai_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=pool_hidden, out_dim=v_dim)
            self.sec_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=pool_hidden, out_dim=v_dim)

            self.view_proj = nn.Sequential(nn.Linear(D, v_dim), nn.LayerNorm(v_dim), nn.GELU())
            self.role_to_t1 = nn.Sequential(nn.Linear(role_dim, v_dim), nn.LayerNorm(v_dim), nn.GELU())
            if self.use_company_meta:
                self.meta_proj = nn.Sequential(nn.Linear(D, v_dim), nn.LayerNorm(v_dim))
                self.missing_co_emb = nn.Parameter(torch.randn(1, v_dim) * 0.05)
                self.missing_ind_raw_emb = nn.Parameter(torch.randn(1, v_dim) * 0.05)
                self.meta_flag_mlp = nn.Sequential(nn.Linear(2, 32), nn.LayerNorm(32), nn.GELU())

            ind_in_dim = (v_dim * 6 + 32) if self.use_company_meta else (v_dim * 4)
            self.industry_head = _MLPHead(ind_in_dim, head_hidden, len(INDUSTRY_LABELS), dropout=drop, multi_sample_dropout=multi_sample_dropout)
            self.seniority_trunk = nn.Sequential(
                nn.Linear(v_dim * 4, head_hidden),
                nn.LayerNorm(head_hidden),
                nn.GELU(),
                nn.Dropout(drop),
            )
            self.seniority_has_gate = nn.Linear(head_hidden, 1)
            self.seniority_cls_head = nn.Linear(head_hidden, len(SENIORITY_SPEC_LABELS))
            self.seniority_coral_w = nn.Linear(head_hidden, 1, bias=False)
            self.seniority_coral_bias = nn.Parameter(torch.linspace(1.2, -1.2, len(SENIORITY_SPEC_LABELS) - 1))
            if multi_sample_dropout:
                self.seniority_ms_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])
            self.manager_head = _MLPHead(v_dim * 4, head_hidden, len(MANAGER_LABELS), dropout=drop, multi_sample_dropout=multi_sample_dropout)
            self.ai_head = _MLPHead(v_dim * 4, head_hidden, len(AI_ADOPTION_LABELS), dropout=drop, multi_sample_dropout=multi_sample_dropout)
            self.sec_proj = nn.Sequential(
                nn.Linear(role_dim + v_dim * 2, role_dim),
                nn.LayerNorm(role_dim),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(role_dim, role_dim),
            )
            self.sec_scale = nn.Parameter(torch.tensor(math.log(16.0)))
            self.hybrid_scalar_mlp = nn.Sequential(nn.Linear(4, 32), nn.LayerNorm(32), nn.GELU())
            self.hybrid_gate = _MLPHead(v_dim * 2 + 32, 256, 1, dropout=drop, multi_sample_dropout=multi_sample_dropout)
        elif arch_variant == 'm4_attn_routed':
            self.ind_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=128)
            self.sen_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=128)
            self.mgr_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=128)
            self.ai_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=128)
            self.sec_attn_pool = _MultiQueryAttnPool(D, n_queries=2, hidden=128)

            ind_in_dim = (D * 6 + 2) if self.use_company_meta else (D * 4)
            ind_hidden = 384 if self.use_company_meta else 320
            self.industry_head = _MLPHead(ind_in_dim, ind_hidden, len(INDUSTRY_LABELS), dropout=0.15, multi_sample_dropout=multi_sample_dropout)
            self.seniority_trunk = nn.Sequential(
                nn.Linear(D * 4, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.seniority_has_gate = nn.Linear(256, 1)
            self.seniority_cls_head = nn.Linear(256, len(SENIORITY_SPEC_LABELS))
            self.seniority_coral_w = nn.Linear(256, 1, bias=False)
            self.seniority_coral_bias = nn.Parameter(torch.linspace(1.2, -1.2, len(SENIORITY_SPEC_LABELS) - 1))
            if multi_sample_dropout:
                self.seniority_ms_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])
            self.manager_head = _MLPHead(D * 4, 256, len(MANAGER_LABELS), dropout=0.15, multi_sample_dropout=multi_sample_dropout)
            self.ai_head = _MLPHead(D * 4, 256, len(AI_ADOPTION_LABELS), dropout=0.15, multi_sample_dropout=multi_sample_dropout)
            self.sec_proj = nn.Sequential(
                nn.Linear(D * 3, D),
                nn.LayerNorm(D),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(D, D),
            )
            self.sec_scale = nn.Parameter(torch.tensor(math.log(16.0)))
            self.hybrid_gate = _MLPHead(D * 2 + 4, 192, 1, dropout=0.15, multi_sample_dropout=multi_sample_dropout)
        else:
            self.industry_head = _MLPHead(D * 3, 256, len(INDUSTRY_LABELS), dropout=0.15, multi_sample_dropout=multi_sample_dropout)
            self.seniority_trunk = nn.Sequential(
                nn.Linear(D * 3, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            self.seniority_has_gate = nn.Linear(256, 1)
            self.seniority_cls_head = nn.Linear(256, len(SENIORITY_SPEC_LABELS))
            self.seniority_coral_w = nn.Linear(256, 1, bias=False)
            self.seniority_coral_bias = nn.Parameter(torch.linspace(1.2, -1.2, len(SENIORITY_SPEC_LABELS) - 1))
            if multi_sample_dropout:
                self.seniority_ms_drops = nn.ModuleList([nn.Dropout(p) for p in (0.10, 0.15, 0.20, 0.25, 0.30)])
            self.manager_head = _MLPHead(D * 3, 192, len(MANAGER_LABELS), dropout=0.15, multi_sample_dropout=multi_sample_dropout)
            # AI head STRICTLY excludes NOISE zone (company intro)!
            self.ai_head = _MLPHead(D * 3, 192, len(AI_ADOPTION_LABELS), dropout=0.15, multi_sample_dropout=multi_sample_dropout)
            self.sec_proj = nn.Sequential(
                nn.Linear(D * 2, D),
                nn.LayerNorm(D),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(D, D),
            )
            self.sec_scale = nn.Parameter(torch.tensor(math.log(16.0)))
            self.hybrid_gate = _MLPHead(D * 2, 192, 1, dropout=0.15, multi_sample_dropout=multi_sample_dropout)

        if self.use_cross_cond:
            cond_in = len(INDUSTRY_LABELS) + len(SENIORITY_SPEC_LABELS) + 1 + len(MANAGER_LABELS)
            self.role_cond_net = nn.Sequential(
                nn.Linear(cond_in, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, role_dim),
            )
            self.role_cond_gate = nn.Parameter(torch.tensor(0.0))
            self.span_ctx_refine = nn.Sequential(
                nn.Linear(D + role_dim, D),
                nn.LayerNorm(D),
                nn.GELU(),
                nn.Linear(D, D),
            )
            self.span_ctx_gate = nn.Parameter(torch.tensor(0.0))

        if self.enable_quality_flag:
            if arch_variant == 'm5_base_native':
                self.qf_proj = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128))
                self.qf_scalar_mlp = nn.Sequential(nn.Linear(6, 32), nn.LayerNorm(32), nn.GELU())
                self.quality_flag_head = _MLPHead(
                    128 * 4 + 32, 192, len(QUALITY_FLAG_LABELS),
                    dropout=0.25, multi_sample_dropout=multi_sample_dropout,
                )
                self.qf_scalar_skip = nn.Linear(6, len(QUALITY_FLAG_LABELS))
            else:
                self.quality_flag_head = _MLPHead(
                    D * 4 + 6, 256, len(QUALITY_FLAG_LABELS),
                    dropout=0.15, multi_sample_dropout=multi_sample_dropout,
                )

    def load_v9_base_weights(self, state_dict: dict) -> tuple[list[str], list[str]]:
        """Load pre-trained XData V9 (SP-DyChunk) weights cleanly while leaving new Tier-1 heads fresh."""
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        return missing, unexpected

    def tier1_head_parameters(self) -> list[nn.Parameter]:
        """Return ONLY newly added Tier-1 / cross-conditioning parameters for Stage-1 Head Warmup."""
        base_prefixes = ('encoder.', 'cross_chunk.', 'zone_head.', 'role_head.', 'span_head.')
        return [p for n, p in self.named_parameters() if not n.startswith(base_prefixes)]

    def all_non_encoder_parameters(self) -> list[nn.Parameter]:
        """Return ALL non-backbone parameters (CrossChunk, Zone, Role, Span, Tier-1, QF) for LP-FT warmup."""
        return [p for n, p in self.named_parameters() if not n.startswith('encoder.')]

    def _extract_zone_views(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
        zone_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute zero-cost zone-routed document embeddings from already-encoded h & zone_logits."""
        B, K, L, D = h.shape
        hf = h.float().reshape(B, K * L, D)
        cm_3d = chunk_mask[:, :, None] > 0
        attn_flat = ((attention_mask > 0) & cm_3d).reshape(B, K * L)
        ht_b = has_title[:, None] > 0.5
        title_flat = (is_title_mask > 0).reshape(B, K * L) & attn_flat & ht_b

        zp = torch.softmax(zone_logits.float().reshape(B, K * L, NUM_LATENT_ZONES), dim=-1)
        # Zones: 0=NOISE(company intro/benefits), 1=NEGATED, 2=REQ, 3=DUTIES, 4=SOFT
        v_all = _masked_zone_pool(hf, attn_flat, torch.ones_like(zp[..., 0]))
        v_noise = _masked_zone_pool(hf, attn_flat, zp[..., 0])
        v_req = _masked_zone_pool(hf, attn_flat, zp[..., 2] + 0.35 * zp[..., 4])
        v_duties = _masked_zone_pool(hf, attn_flat, zp[..., 3] + 0.25 * zp[..., 2])
        v_body_clean = _masked_zone_pool(hf, attn_flat, 1.0 - zp[..., 0] - zp[..., 1])

        t_f = title_flat.unsqueeze(-1).float()
        v_title_raw = (hf * t_f).sum(dim=1) / t_f.sum(dim=1).clamp(min=1.0)
        v_title = F.normalize(v_title_raw, p=2, dim=-1, eps=1e-6) * ht_b.float()

        return {
            'v_all': v_all,
            'v_noise': v_noise,
            'v_req': v_req,
            'v_duties': v_duties,
            'v_body_clean': v_body_clean,
            'v_title': v_title,
            'hf': hf,
            'attn_flat': attn_flat,
            'zp': zp,
        }

    def encode_short_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode short metadata strings (company_name / industry_raw) via shared backbone mean pooling."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        m = (attention_mask > 0).float().unsqueeze(-1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        v = F.normalize(pooled, p=2, dim=-1, eps=1e-6)
        valid_seq = ((attention_mask > 0).sum(dim=1, keepdim=True) > 2).float()
        return v * valid_seq

    def _forward_quality_flag(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
        zone_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 3-class data-quality flag logits from title/body contrast + structural zone fractions."""
        valid_tok = attention_mask.float() * chunk_mask.unsqueeze(-1).float()
        ht_f = (has_title.float() > 0.5).float()
        t_mask = valid_tok * (is_title_mask > 0).float() * ht_f.view(-1, 1, 1)
        b_mask = valid_tok * (is_title_mask == 0).float()
        h_f = h.float()
        t_den = t_mask.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
        b_den = b_mask.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
        v_t = (h_f * t_mask.unsqueeze(-1)).sum(dim=(1, 2)) / t_den
        v_b = (h_f * b_mask.unsqueeze(-1)).sum(dim=(1, 2)) / b_den
        cos_tb = F.cosine_similarity(v_t, v_b, dim=-1, eps=1e-6).unsqueeze(-1) * ht_f.unsqueeze(-1)
        n_t_log = torch.log1p(t_mask.sum(dim=(1, 2))).unsqueeze(-1) / 4.0
        n_b_log = torch.log1p(b_mask.sum(dim=(1, 2))).unsqueeze(-1) / 6.0
        z_p_det = torch.softmax(zone_logits.float().detach(), dim=-1)
        duty_req_frac = ((z_p_det[..., 2] + z_p_det[..., 3]) * b_mask).sum(dim=(1, 2)).unsqueeze(-1) / b_den
        noise_frac = ((z_p_det[..., 0] + z_p_det[..., 1]) * b_mask).sum(dim=(1, 2)).unsqueeze(-1) / b_den
        scalars = torch.cat([cos_tb, ht_f.unsqueeze(-1), n_b_log, n_t_log, duty_req_frac, noise_frac], dim=-1)
        if self.arch_variant == 'm5_base_native':
            vt_n = F.normalize(v_t, p=2, dim=-1, eps=1e-6) * ht_f.unsqueeze(-1)
            vb_n = F.normalize(v_b, p=2, dim=-1, eps=1e-6)
            u_t = self.qf_proj(vt_n)
            u_b = self.qf_proj(vb_n)
            sc_emb = self.qf_scalar_mlp(scalars)
            qf_in = torch.cat([u_t, u_b, u_t * u_b, (u_t - u_b).abs(), sc_emb], dim=-1)
            return self.quality_flag_head(qf_in) + self.qf_scalar_skip(scalars)
        qf_in = torch.cat([v_t, v_b, v_t * v_b, (v_t - v_b).abs(), scalars], dim=-1)
        return self.quality_flag_head(qf_in)

    def forward_tier1_and_role(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
        zone_logits: torch.Tensor,
        *,
        v_co: torch.Tensor | None = None,
        v_ind_raw: torch.Tensor | None = None,
        has_co: torch.Tensor | None = None,
        has_ind_raw: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single forward pass computing Role + ALL Tier-1 (and optional Quality Flag) predictions."""
        l2_logits, l1_logits, cos_l2, z_doc = self.role_head(
            h.float(), attention_mask, is_title_mask, chunk_mask, has_title, zone_logits.float(),
        )
        views = self._extract_zone_views(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)

        if self.arch_variant == 'm1_naive_flat':
            res = {
                'l2_logits': l2_logits,
                'l1_logits': l1_logits,
                'cos_l2': cos_l2,
                'z_doc': z_doc,
                'industry_logits': self.industry_head(z_doc),
                'seniority_flat_logits': self.seniority_flat_head(z_doc),
                'manager_logits': self.manager_head(z_doc),
                'ai_logits': self.ai_head(z_doc),
                'sec_l2_logits': self.sec_flat_head(z_doc),
                'hybrid_logit': self.hybrid_gate(z_doc).squeeze(-1),
            }
            if self.enable_quality_flag:
                res['quality_flag_logits'] = self._forward_quality_flag(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)
            return res

        if self.arch_variant == 'm5_base_native':
            hf, attn_flat, zp = views['hf'], views['attn_flat'], views['zp']
            non_noise_w = (1.0 - zp[..., 0]).clamp(min=0.0, max=1.0)
            clean_w = (1.0 - zp[..., 0] - zp[..., 1]).clamp(min=0.0, max=1.0)
            v_ind_attn = self.ind_attn_pool(hf, attn_flat, None)
            v_sen_attn = self.sen_attn_pool(hf, attn_flat, non_noise_w)
            v_mgr_attn = self.mgr_attn_pool(hf, attn_flat, non_noise_w)
            v_ai_attn = self.ai_attn_pool(hf, attn_flat, clean_w)
            v_sec_attn = self.sec_attn_pool(hf, attn_flat, clean_w)

            v_zrole = self.role_to_t1(z_doc)
            v_all_p = F.normalize(self.view_proj(views['v_all']), p=2, dim=-1, eps=1e-6)
            v_noise_p = F.normalize(self.view_proj(views['v_noise']), p=2, dim=-1, eps=1e-6)
            v_req_p = F.normalize(self.view_proj(views['v_req']), p=2, dim=-1, eps=1e-6)
            v_duties_p = F.normalize(self.view_proj(views['v_duties']), p=2, dim=-1, eps=1e-6)
            v_title_p = F.normalize(self.view_proj(views['v_title']), p=2, dim=-1, eps=1e-6) * has_title.float().unsqueeze(-1)
            v_body_clean_p = F.normalize(self.view_proj(views['v_body_clean']), p=2, dim=-1, eps=1e-6)

            if self.use_company_meta:
                B_m = z_doc.shape[0]
                v_dim = v_zrole.shape[-1]
                hc = torch.zeros((B_m, 1), device=z_doc.device, dtype=torch.float32) if has_co is None else has_co.float().view(B_m, 1)
                hi = torch.zeros((B_m, 1), device=z_doc.device, dtype=torch.float32) if has_ind_raw is None else has_ind_raw.float().view(B_m, 1)
                vc_proj = (
                    F.normalize(self.meta_proj(v_co.float()), p=2, dim=-1, eps=1e-6)
                    if v_co is not None else torch.zeros((B_m, v_dim), device=z_doc.device, dtype=torch.float32)
                )
                vi_proj = (
                    F.normalize(self.meta_proj(v_ind_raw.float()), p=2, dim=-1, eps=1e-6)
                    if v_ind_raw is not None else torch.zeros((B_m, v_dim), device=z_doc.device, dtype=torch.float32)
                )
                miss_c = F.normalize(self.missing_co_emb.float(), p=2, dim=-1, eps=1e-6).expand(B_m, -1)
                miss_i = F.normalize(self.missing_ind_raw_emb.float(), p=2, dim=-1, eps=1e-6).expand(B_m, -1)
                vc_feat = hc * vc_proj + (1.0 - hc) * miss_c
                vi_feat = hi * vi_proj + (1.0 - hi) * miss_i
                flag_emb = self.meta_flag_mlp(torch.cat([hc, hi], dim=-1))
                ind_logits = self.industry_head(torch.cat([v_zrole, v_ind_attn, v_noise_p, v_all_p, vc_feat, vi_feat, flag_emb], dim=-1))
            else:
                ind_logits = self.industry_head(torch.cat([v_zrole, v_ind_attn, v_noise_p, v_all_p], dim=-1))
            sen_in = torch.cat([v_title_p, v_sen_attn, v_req_p, v_zrole], dim=-1)
            mgr_in = torch.cat([v_title_p, v_mgr_attn, v_duties_p, v_zrole], dim=-1)
            ai_in = torch.cat([v_ai_attn, v_req_p, v_duties_p, v_title_p], dim=-1)
        elif self.arch_variant == 'm4_attn_routed':
            hf, attn_flat, zp = views['hf'], views['attn_flat'], views['zp']
            non_noise_w = (1.0 - zp[..., 0]).clamp(min=0.0, max=1.0)
            clean_w = (1.0 - zp[..., 0] - zp[..., 1]).clamp(min=0.0, max=1.0)
            v_ind_attn = self.ind_attn_pool(hf, attn_flat, None)
            v_sen_attn = self.sen_attn_pool(hf, attn_flat, non_noise_w)
            v_mgr_attn = self.mgr_attn_pool(hf, attn_flat, non_noise_w)
            v_ai_attn = self.ai_attn_pool(hf, attn_flat, clean_w)
            v_sec_attn = self.sec_attn_pool(hf, attn_flat, clean_w)

            if self.use_company_meta:
                B_m, D_m = z_doc.shape
                hc = torch.zeros((B_m, 1), device=z_doc.device, dtype=torch.float32) if has_co is None else has_co.float().view(B_m, 1)
                hi = torch.zeros((B_m, 1), device=z_doc.device, dtype=torch.float32) if has_ind_raw is None else has_ind_raw.float().view(B_m, 1)
                vc = torch.zeros((B_m, D_m), device=z_doc.device, dtype=torch.float32) if v_co is None else (v_co.float() * hc)
                vi = torch.zeros((B_m, D_m), device=z_doc.device, dtype=torch.float32) if v_ind_raw is None else (v_ind_raw.float() * hi)
                ind_logits = self.industry_head(torch.cat([z_doc, v_ind_attn, views['v_noise'], views['v_all'], vc, vi, hc, hi], dim=-1))
            else:
                ind_logits = self.industry_head(torch.cat([z_doc, v_ind_attn, views['v_noise'], views['v_all']], dim=-1))
            sen_in = torch.cat([views['v_title'], v_sen_attn, views['v_req'], z_doc], dim=-1)
            mgr_in = torch.cat([views['v_title'], v_mgr_attn, views['v_duties'], z_doc], dim=-1)
            ai_in = torch.cat([v_ai_attn, views['v_req'], views['v_duties'], views['v_title']], dim=-1)
        else:
            ind_logits = self.industry_head(torch.cat([z_doc, views['v_noise'], views['v_all']], dim=-1))
            sen_in = torch.cat([views['v_title'], views['v_req'], z_doc], dim=-1)
            mgr_in = torch.cat([views['v_title'], views['v_duties'], z_doc], dim=-1)
            ai_in = torch.cat([views['v_req'], views['v_duties'], views['v_title']], dim=-1)

        if self.multi_sample_dropout and self.training:
            sen_base = self.seniority_trunk[2](self.seniority_trunk[1](self.seniority_trunk[0](sen_in)))
            sen_branches = [d(sen_base) for d in self.seniority_ms_drops]
            sen_has_logit = torch.stack([self.seniority_has_gate(b).squeeze(-1) for b in sen_branches], dim=0).mean(dim=0)
            sen_cls_logits = torch.stack([self.seniority_cls_head(b) for b in sen_branches], dim=0).mean(dim=0)
            sen_coral_base = torch.stack([self.seniority_coral_w(b) for b in sen_branches], dim=0).mean(dim=0)
            sen_coral_logits = sen_coral_base + self.seniority_coral_bias.unsqueeze(0)
        else:
            sen_h = self.seniority_trunk(sen_in)
            sen_has_logit = self.seniority_has_gate(sen_h).squeeze(-1)
            sen_cls_logits = self.seniority_cls_head(sen_h)
            sen_coral_logits = self.seniority_coral_w(sen_h) + self.seniority_coral_bias.unsqueeze(0)

        mgr_logits = self.manager_head(mgr_in)
        ai_logits = self.ai_head(ai_in)

        if self.use_cross_cond:
            cond_vec = torch.cat([
                torch.softmax(ind_logits, dim=-1),
                torch.softmax(sen_cls_logits, dim=-1),
                torch.sigmoid(sen_has_logit).unsqueeze(-1),
                torch.softmax(mgr_logits, dim=-1),
            ], dim=-1)
            z_delta = self.role_cond_net(cond_vec)
            gate = torch.tanh(self.role_cond_gate.float())
            z_refined = F.normalize(z_doc + gate * z_delta, p=2, dim=-1, eps=1e-6)

            w_l2_n = F.normalize(self.role_head.w_l2.float(), p=2, dim=-1)
            w_l1_n = F.normalize(self.role_head.w_l1.float(), p=2, dim=-1)
            w_oot_n = F.normalize(self.role_head.w_oot.float(), p=2, dim=-1)
            cos_l2 = torch.matmul(z_refined, w_l2_n.t())
            cos_l1 = torch.matmul(z_refined, w_l1_n.t())
            cos_oot_max = torch.matmul(z_refined, w_oot_n.t()).max(dim=-1, keepdim=True).values
            scale_l2 = self.role_head.log_scale_l2.float().exp().clamp(max=64.0)
            scale_l1 = self.role_head.log_scale_l1.float().exp().clamp(max=64.0)
            l2_logits = scale_l2 * torch.cat([cos_l2, cos_oot_max], dim=-1)
            l1_logits = scale_l1 * torch.cat([cos_l1, cos_oot_max], dim=-1)
            z_role_out = z_refined
        else:
            z_role_out = z_doc

        w_l2_n = F.normalize(self.role_head.w_l2.float(), p=2, dim=-1)
        sec_scale = self.sec_scale.float().exp().clamp(max=48.0)
        if self.arch_variant in ('m4_attn_routed', 'm5_base_native'):
            v_bc = v_body_clean_p if self.arch_variant == 'm5_base_native' else views['v_body_clean']
            sec_in = torch.cat([z_role_out, v_bc, v_sec_attn], dim=-1)
            z_sec = F.normalize(z_role_out + self.sec_proj(sec_in), p=2, dim=-1, eps=1e-6)
            sec_cos_all = torch.matmul(z_sec, w_l2_n.t())
            sec_l2_logits = sec_scale * sec_cos_all

            p_l2_det = torch.softmax(l2_logits[:, :self.num_l2].detach().float(), dim=-1)
            l2_ent = -(p_l2_det * torch.log(p_l2_det.clamp(min=1e-7))).sum(dim=-1, keepdim=True) / math.log(float(self.num_l2))
            top2_cos = torch.topk(cos_l2.detach().float(), k=2, dim=-1).values
            l2_margin = top2_cos[:, 0:1] - top2_cos[:, 1:2]
            pred_p = cos_l2.detach().argmax(dim=-1)
            sec_cos_masked = sec_cos_all.scatter(1, pred_p.unsqueeze(1), -1.0)
            max_sec_cos = sec_cos_masked.max(dim=-1, keepdim=True).values
            div_doc_sec = 1.0 - (z_role_out.detach() * z_sec).sum(dim=-1, keepdim=True)
            hyb_scalars = torch.cat([l2_ent, l2_margin, max_sec_cos, div_doc_sec], dim=-1)
            if self.arch_variant == 'm5_base_native':
                v_role_hyb = self.role_to_t1(z_role_out)
                hyb_in = torch.cat([v_role_hyb, v_sec_attn, self.hybrid_scalar_mlp(hyb_scalars)], dim=-1)
            else:
                hyb_in = torch.cat([z_role_out, v_sec_attn, hyb_scalars], dim=-1)
            hybrid_logit = self.hybrid_gate(hyb_in).squeeze(-1)
        else:
            sec_in = torch.cat([z_role_out, views['v_body_clean']], dim=-1)
            z_sec = F.normalize(z_role_out + self.sec_proj(sec_in), p=2, dim=-1, eps=1e-6)
            sec_l2_logits = sec_scale * torch.matmul(z_sec, w_l2_n.t())
            hybrid_logit = self.hybrid_gate(sec_in).squeeze(-1)

        res = {
            'l2_logits': l2_logits,
            'l1_logits': l1_logits,
            'cos_l2': cos_l2,
            'z_doc': z_role_out,
            'industry_logits': ind_logits,
            'seniority_has_logit': sen_has_logit,
            'seniority_cls_logits': sen_cls_logits,
            'seniority_coral_logits': sen_coral_logits,
            'manager_logits': mgr_logits,
            'ai_logits': ai_logits,
            'sec_l2_logits': sec_l2_logits,
            'hybrid_logit': hybrid_logit,
        }
        if self.enable_quality_flag:
            res['quality_flag_logits'] = self._forward_quality_flag(
                h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits,
            )
        return res

    def refine_span_hidden(self, h_flat: torch.Tensor, z_doc: torch.Tensor, B: int, K: int) -> torch.Tensor:
        """When cross-conditioning is active, inject document-level role/domain context into token states before SpanHead."""
        if not self.use_cross_cond:
            return h_flat
        L = h_flat.shape[1]
        D_r = z_doc.shape[-1]
        z_exp = z_doc.detach().unsqueeze(1).unsqueeze(2).expand(B, K, L, D_r).reshape(B * K, L, D_r)
        delta = self.span_ctx_refine(torch.cat([h_flat, z_exp], dim=-1))
        return h_flat + torch.tanh(self.span_ctx_gate.float()) * delta

    def forward_role(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, zone_logits = self.encode_windows(input_ids, attention_mask, chunk_mask)
        if self.use_cross_cond:
            out = self.forward_tier1_and_role(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)
            return out['l2_logits'], out['l1_logits'], out['cos_l2'], out['z_doc'], zone_logits
        l2_l, l1_l, cos_l2, z = self.role_head(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)
        return l2_l, l1_l, cos_l2, z, zone_logits

    def forward_all_v95(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        chunk_mask: torch.Tensor,
        has_title: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, K, L = input_ids.shape
        h, zone_logits = self.encode_windows(input_ids, attention_mask, chunk_mask)
        out = self.forward_tier1_and_role(h, attention_mask, is_title_mask, chunk_mask, has_title, zone_logits)
        attn_flat = (attention_mask * chunk_mask[:, :, None]).reshape(B * K, L)
        body_flat = (is_body_mask * chunk_mask[:, :, None]).reshape(B * K, L)
        h_span = self.refine_span_hidden(h.float().reshape(B * K, L, -1), out['z_doc'], B, K)
        band_scores, bio_logits, valid_band = self.span_head.forward_proposal(
            h_span, attn_flat, body_flat, zone_logits.float().reshape(B * K, L, NUM_LATENT_ZONES),
        )
        W = band_scores.shape[-1]
        out.update({
            'h': h,
            'zone_logits': zone_logits,
            'band_scores': band_scores.reshape(B, K, L, W),
            'bio_logits': bio_logits.reshape(B, K, L, 3),
            'valid_band': valid_band.reshape(B, K, L, W),
        })
        return out
