"""Mac-optimized unified architecture: Skill Span Extractor + Hierarchical Job Classifier."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from condenser import ZONE_DUTIES, ZONE_REQ, ZONE_TITLE

SKILL_CATEGORIES = (
    'business',
    'cloud',
    'data',
    'database',
    'design',
    'devops',
    'framework',
    'hardware',
    'language',
    'office',
    'other',
    'security',
    'soft_skill',
)
SKILL_CAT_TO_IDX = {c: i for i, c in enumerate(SKILL_CATEGORIES)}

SKILL_ASSERTIONS = ('required', 'preferred', 'mentioned')
SKILL_ASSERT_TO_IDX = {a: i for i, a in enumerate(SKILL_ASSERTIONS)}

MAX_SPAN_WIDTH = 14


def load_taxonomy_vocab(taxonomy_csv: str | Path) -> dict:
    """Build deterministic L1/L2 vocabularies and parent mapping from job_role_taxonomy.csv."""
    with Path(taxonomy_csv).open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    role_to_family: dict[str, str] = {}
    role_labels: dict[str, str] = {}
    family_labels: dict[str, str] = {}
    aliases_by_role: dict[str, list[str]] = {}
    for row in rows:
        rid = row['role_id']
        fam = row['role_family']
        role_to_family[rid] = fam
        role_labels[rid] = row['role_label']
        family_labels[fam] = row['role_family_label']
        aliases_by_role.setdefault(rid, []).append(row['title_alias'])

    l2_labels = sorted(role_to_family.keys())
    l1_labels = sorted(family_labels.keys())
    l2_to_idx = {r: i for i, r in enumerate(l2_labels)}
    l1_to_idx = {f: i for i, f in enumerate(l1_labels)}
    parent_l1_idx = [l1_to_idx[role_to_family[r]] for r in l2_labels]

    return {
        'l2_labels': l2_labels,
        'l1_labels': l1_labels,
        'l2_to_idx': l2_to_idx,
        'l1_to_idx': l1_to_idx,
        'parent_l1_idx': parent_l1_idx,
        'role_to_family': role_to_family,
        'role_labels': role_labels,
        'family_labels': family_labels,
        'aliases_by_role': aliases_by_role,
    }


def build_role_prototype_texts(vocab: dict, criteria: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
    """Construct bilingual semantic prototype descriptions for E5 initialization."""
    criteria = criteria or {}
    l2_texts: list[str] = []
    for rid in vocab['l2_labels']:
        fam = vocab['role_to_family'][rid]
        fam_zh = vocab['family_labels'][fam]
        role_zh = vocab['role_labels'][rid]
        aliases = sorted(set(vocab['aliases_by_role'].get(rid, ())))[:10]
        crit = criteria.get(rid, '')
        txt = f'passage: {fam_zh} ({fam}) | {role_zh} ({rid}) | 職稱: {", ".join(aliases)}'
        if crit:
            txt += f' | {crit}'
        l2_texts.append(txt)

    l1_texts: list[str] = []
    for fam in vocab['l1_labels']:
        fam_zh = vocab['family_labels'][fam]
        child_zh = [vocab['role_labels'][r] for r in vocab['l2_labels'] if vocab['role_to_family'][r] == fam][:12]
        l1_texts.append(f'passage: {fam_zh} ({fam}) | 代表職種: {", ".join(child_zh)}')
    return l2_texts, l1_texts


def build_oot_prototype_texts() -> list[str]:
    """Construct 8 bilingual out-of-taxonomy prototype anchors outside the 63-role taxonomy."""
    return [
        'passage: 資訊不足 (unknown) | 保全員、機動保全、社區保全、大樓警衛、門禁巡邏、安全維護',
        'passage: 資訊不足 (unknown) | 清潔員、清潔人員、環境清潔、洗碗工、家事服務、清潔打掃',
        'passage: 資訊不足 (unknown) | 司機、大貨車司機、聯結車司機、小客車駕駛、外送員、宅配駕駛',
        'passage: 資訊不足 (unknown) | 美甲師、美睫師、美髮師、髮型師、美容師、芳療師、寵物美容師',
        'passage: 資訊不足 (unknown) | 水電師傅、水電技師、木工、泥作師傅、油漆工、鐵工、裝潢學徒',
        'passage: 資訊不足 (unknown) | 救生員、健身教練、游泳教練、瑜珈老師、才藝舞蹈教練',
        'passage: 資訊不足 (unknown) | 居家照顧服務員、居服員、照服員、看護、禮儀師、殯葬服務',
        'passage: 資訊不足 (unknown) | 派報員、舉牌工讀生、臨時工、發傳單、神秘客稽核',
    ]


class SinusoidalRoPE(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        L = x.size(1)
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        freqs = torch.einsum('l,d->ld', pos, self.inv_freq.to(device=x.device, dtype=torch.float32))
        sin = freqs.sin()[None, :, :]
        cos = freqs.cos()[None, :, :]
        xf = x.float()
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
        return out


class FactorizedSpanHead(nn.Module):
    """2-stage factorized skill extractor: Class-agnostic proposal + Fine-grained Cat/Assertion."""

    def __init__(self, hidden_size: int = 384, num_cats: int = len(SKILL_CATEGORIES), num_asserts: int = len(SKILL_ASSERTIONS), max_width: int = MAX_SPAN_WIDTH):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_width = max_width
        self.gp_dim = 64

        # Stage 1: boundary BIO + single-channel RoPE biaffine scorer
        self.bio_head = nn.Linear(hidden_size, 3)
        self.q_proj = nn.Linear(hidden_size, self.gp_dim)
        self.k_proj = nn.Linear(hidden_size, self.gp_dim)
        self.rope = SinusoidalRoPE(self.gp_dim)

        # Stage 2: context-windowed sparse span feature MLP -> cosine cat_head + assertion head
        self.width_emb = nn.Embedding(max_width, 32)
        self.zone_emb = nn.Embedding(4, 16)
        self.clause_assert_emb = nn.Embedding(3, 16)
        span_in_dim = hidden_size * 5 + 32 + 16 + 16
        self.span_mlp = nn.Sequential(
            nn.Linear(span_in_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.1),
        )
        self.cat_weight = nn.Parameter(torch.randn(num_cats, 256) * 0.05)
        self.cat_log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.assert_head = nn.Linear(256, num_asserts)

    def forward_proposal(self, h: torch.Tensor, attention_mask: torch.Tensor, body_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hf = h.float()
        bio_logits = self.bio_head(hf)  # (B, L, 3)
        q = self.rope(self.q_proj(hf))  # (B, L, 64)
        k = self.rope(self.k_proj(hf))  # (B, L, 64)
        s_biaffine = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.gp_dim)

        b_start = bio_logits[..., 1] - bio_logits[..., 0]
        b_end = torch.maximum(bio_logits[..., 1], bio_logits[..., 2]) - bio_logits[..., 0]
        span_scores = s_biaffine + 0.5 * (b_start[:, :, None] + b_end[:, None, :])

        L = h.size(1)
        idx = torch.arange(L, device=h.device)
        diff = idx[None, :] - idx[:, None]
        tri_mask = (diff >= 0) & (diff < self.max_width)
        valid_body = body_mask.bool() & attention_mask.bool()
        valid_mask = tri_mask[None, :, :] & valid_body[:, :, None] & valid_body[:, None, :]
        span_scores = span_scores.masked_fill(~valid_mask, -1e4)
        return span_scores, bio_logits

    def forward_span_details(
        self,
        h: torch.Tensor,
        b_idx: torch.Tensor,
        s_idx: torch.Tensor,
        e_idx: torch.Tensor,
        span_zones: torch.Tensor,
        clause_asserts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify fine-grained category (13-way) and assertion (3-way) using span + +-6 token clause context."""
        hf = h.float()
        B, L, D = hf.shape
        h_s = hf[b_idx, s_idx]
        h_e = hf[b_idx, e_idx]
        cumsum = torch.cat([torch.zeros((B, 1, D), device=hf.device, dtype=torch.float32), hf.cumsum(dim=1)], dim=1)
        lengths = (e_idx - s_idx + 1).clamp(min=1).unsqueeze(-1).float()
        h_mean = (cumsum[b_idx, e_idx + 1] - cumsum[b_idx, s_idx]) / lengths

        # Left and right 6-token local context windows in O(1) via cumsum
        left_s = (s_idx - 6).clamp(min=0)
        left_e = s_idx
        h_left = (cumsum[b_idx, left_e] - cumsum[b_idx, left_s]) / (left_e - left_s).clamp(min=1).unsqueeze(-1).float()

        right_s = (e_idx + 1).clamp(max=L)
        right_e = (e_idx + 7).clamp(max=L)
        h_right = (cumsum[b_idx, right_e] - cumsum[b_idx, right_s]) / (right_e - right_s).clamp(min=1).unsqueeze(-1).float()

        widths = (e_idx - s_idx).clamp(min=0, max=self.max_width - 1)
        w_emb = self.width_emb(widths).float()
        z_emb = self.zone_emb(span_zones.clamp(min=0, max=3)).float()
        if clause_asserts is None:
            clause_asserts = torch.full_like(widths, 2)
        ca_emb = self.clause_assert_emb(clause_asserts.clamp(min=0, max=2)).float()

        feat = self.span_mlp(torch.cat([h_s, h_e, h_mean, h_left, h_right, w_emb, z_emb, ca_emb], dim=-1))
        feat_norm = F.normalize(feat, dim=-1)
        w_norm = F.normalize(self.cat_weight.float(), dim=-1)
        cat_logits = self.cat_log_scale.float().exp().clamp(max=64.0) * torch.matmul(feat_norm, w_norm.T)
        assert_logits = self.assert_head(feat)
        return cat_logits, assert_logits


class DualZoneRoleHead(nn.Module):
    """Dual-zone attentive pooling + prototype-anchored hierarchical cosine classifier with OOT reject head."""

    def __init__(self, hidden_size: int = 384, num_l2: int = 63, num_l1: int = 12, num_oot_protos: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.attn_scorer = nn.Linear(hidden_size, 2)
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

    def init_from_prototypes(self, p2: torch.Tensor, p1: torch.Tensor):
        with torch.no_grad():
            self.w_l2.copy_(F.normalize(p2.float(), dim=-1))
            self.w_l1.copy_(F.normalize(p1.float(), dim=-1))

    def init_oot_prototypes(self, p_oot: torch.Tensor):
        with torch.no_grad():
            self.w_oot.copy_(F.normalize(p_oot.float(), dim=-1))

    def forward(self, h: torch.Tensor, attention_mask: torch.Tensor, zone_ids: torch.Tensor, has_title: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = h.float()
        attn = attention_mask.bool()
        title_mask = attn & (zone_ids == ZONE_TITLE) & (has_title[:, None] > 0.5)
        body_mask = attn & ((zone_ids == ZONE_DUTIES) | (zone_ids == ZONE_REQ))
        # Fallback if a very short sample has no explicit body_mask tokens
        fallback_mask = attn & ~body_mask.any(dim=1, keepdim=True)
        body_mask = body_mask | fallback_mask

        t_f = title_mask.unsqueeze(-1).float()
        v_title = (hf * t_f).sum(dim=1) / t_f.sum(dim=1).clamp(min=1.0)
        v_title = v_title * (has_title[:, None] > 0.5).float()

        scores = self.attn_scorer(hf).masked_fill(~body_mask.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=1)  # (B, L, 2)
        v_body = torch.einsum('blh,bln->bnh', hf, weights).reshape(hf.size(0), self.hidden_size * 2)
        v_cls = hf[:, 0, :]

        joint = torch.cat([v_title, v_body, v_cls, has_title.float().unsqueeze(-1)], dim=-1)
        z = F.normalize(self.fusion(joint), dim=-1)

        cos_l2 = torch.matmul(z, F.normalize(self.w_l2.float(), dim=-1).T)
        cos_l1 = torch.matmul(z, F.normalize(self.w_l1.float(), dim=-1).T)
        cos_oot = torch.matmul(z, F.normalize(self.w_oot.float(), dim=-1).T).max(dim=-1, keepdim=True).values

        scale_l2 = self.log_scale_l2.float().exp().clamp(max=64.0)
        scale_l1 = self.log_scale_l1.float().exp().clamp(max=64.0)
        l2_logits = scale_l2 * torch.cat([cos_l2, cos_oot], dim=-1)
        l1_logits = scale_l1 * torch.cat([cos_l1, cos_oot], dim=-1)
        return l2_logits, l1_logits, cos_l2


class XDataMacUnifiedModel(nn.Module):
    """Shared lightweight E5-small encoder with Factorized Skill Extractor and Hierarchical Role Classifier."""

    def __init__(self, backbone_name: str = 'intfloat/multilingual-e5-small', num_l2: int = 63, num_l1: int = 12):
        super().__init__()
        self.backbone_name = backbone_name
        self.encoder = AutoModel.from_pretrained(backbone_name).float()
        hid = self.encoder.config.hidden_size
        self.span_head = FactorizedSpanHead(hid)
        self.role_head = DualZoneRoleHead(hid, num_l2=num_l2, num_l1=num_l1)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def forward_role(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, zone_ids: torch.Tensor, has_title: torch.Tensor):
        h = self.encode(input_ids, attention_mask)
        return self.role_head(h, attention_mask, zone_ids, has_title)

    def forward_span(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        body_mask: torch.Tensor,
        span_indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        h = self.encode(input_ids, attention_mask)
        span_scores, bio_logits = self.span_head.forward_proposal(h, attention_mask, body_mask)
        if span_indices is None:
            return h, span_scores, bio_logits
        b_idx, s_idx, e_idx, s_zones = span_indices
        cat_logits, assert_logits = self.span_head.forward_span_details(h, b_idx, s_idx, e_idx, s_zones)
        return span_scores, bio_logits, cat_logits, assert_logits

    def forward_all(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, zone_ids: torch.Tensor, body_mask: torch.Tensor, has_title: torch.Tensor):
        h = self.encode(input_ids, attention_mask)
        span_scores, bio_logits = self.span_head.forward_proposal(h, attention_mask, body_mask)
        l2_logits, l1_logits, _ = self.role_head(h, attention_mask, zone_ids, has_title)
        return h, span_scores, bio_logits, l2_logits, l1_logits


def build_sibling_mask(parent_l1_idx: list[int], device: torch.device | None = None) -> torch.Tensor:
    """Boolean (C2, C2) matrix True iff two distinct roles share the same L1 role_family."""
    p = torch.tensor(parent_l1_idx, dtype=torch.long)
    n = p.numel()
    eye = torch.eye(n, dtype=torch.bool)
    mask = (p[:, None] == p[None, :]) & ~eye
    return mask.to(device) if device is not None else mask


def sibling_margin_loss(cos_l2: torch.Tensor, y_l2: torch.Tensor, sibling_mask: torch.Tensor, *, margin: float = 0.18) -> torch.Tensor:
    """Push true role cosine similarity above hardest intra-family sibling by at least margin."""
    num_in_tax = sibling_mask.size(0)
    valid = y_l2 < num_in_tax
    if not valid.any():
        return cos_l2.new_zeros(())
    y_v = y_l2[valid]
    c_v = cos_l2[valid]
    row_sibs = sibling_mask[y_v]  # (Bv, C2)
    has_sib = row_sibs.any(dim=-1)
    if not has_sib.any():
        return cos_l2.new_zeros(())
    pos_cos = c_v[torch.arange(c_v.size(0), device=c_v.device), y_v]
    neg_sib_cos = c_v.masked_fill(~row_sibs, -1e4).max(dim=-1).values
    losses = F.relu(margin - (pos_cos - neg_sib_cos))
    return losses[has_sib].mean()


def oot_orthogonality_loss(w_oot: torch.Tensor) -> torch.Tensor:
    """Keep the 8 out-of-taxonomy prototype vectors mutually diverse."""
    wn = F.normalize(w_oot.float(), dim=-1)
    gram = torch.matmul(wn, wn.T)
    eye = torch.eye(gram.size(0), device=gram.device, dtype=torch.bool)
    off = gram.masked_fill(eye, 0.0)
    return (off ** 2).mean()


def global_pointer_binary_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """ZLPR circle loss over upper-triangle valid span positions (B, L, L)."""
    yt = y_true.reshape(y_true.size(0), -1).float()
    yp = y_pred.reshape(y_pred.size(0), -1).float()
    yp = (1.0 - 2.0 * yt) * yp
    y_pred_neg = yp - yt * 1e12
    y_pred_pos = yp - (1.0 - yt) * 1e12
    zeros = torch.zeros_like(yp[..., :1])
    return (torch.logsumexp(torch.cat([y_pred_neg, zeros], dim=-1), dim=-1)
            + torch.logsumexp(torch.cat([y_pred_pos, zeros], dim=-1), dim=-1)).mean()
