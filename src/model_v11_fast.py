"""XData V11 Fast Architecture: Speculative Early-Layer Sentence Pruning + 5 E2E Optimizations.

Implements the complete V11 speed & accuracy architecture without altering V9.5–V10.0 contracts:
  - Optimization #1: Configurable depth (6L/8L/12L) & FFN width (e.g. 3072->2048), importance-based
    teacher-to-student initialization, layer+logit+span distillation loss, and `OutlierClippedQATLinear`
    for outlier-safe full-encoder INT8 quantization (including FFN `output.dense`).
  - Optimization #2: Native 2D active-window packing `[N_win, L]` across `RotaryCrossChunkFusionV11`
    and vectorized segment-doc pooling (eliminates 28%–42% rectangular `[B, K, L]` padding waste).
  - Optimization #3: Consumes strict sentence-aligned tokens (`sentence_ids`) from `raw_chunker_v11`.
  - Optimization #4: Standalone 2-layer `LightweightMetaEncoder` + `MetaEmbeddingCache` LRU wrapper,
    completely decoupled from the main backbone (fixes the 3x-traced FP32 encoder ONNX bug).
  - Optimization #5a: `SharedMultiQueryAttnPool` combining 5 Tier-1 task pools into one fused projection.
  - Scheme A: Differentiable `EarlyZoneGate` after `split_layer` (Layer 2/3) with `v_pruned_noise`
    residual bypass to `Industry` & `QualityFlag` heads, `compact_kept_tokens` for inference compute
    skipping, and 6x asymmetric recall-weighted `compute_speculative_gate_loss`.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, XLMRobertaConfig

from model import SKILL_ASSERTIONS
from model_v7 import BandedSpanHeadV7, LatentZoneSalienceHead
from model_v95_tier1 import (
    AI_ADOPTION_LABELS,
    INDUSTRY_LABELS,
    MANAGER_LABELS,
    QUALITY_FLAG_LABELS,
    SENIORITY_SPEC_LABELS,
    _MLPHead,
)
from raw_chunker import NUM_LATENT_ZONES
from raw_chunker_v11 import MAX_SENTS_PER_WINDOW
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _doc_onehot(doc_ids: torch.Tensor, num_docs: int) -> torch.Tensor:
    """Return `[N_win, B]` float32 segment indicator matrix (100% ONNX opset-17 safe)."""
    d_arange = torch.arange(num_docs, device=doc_ids.device, dtype=doc_ids.dtype)
    return (doc_ids.unsqueeze(1) == d_arange.unsqueeze(0)).float()


def _apply_indexed_rope(x: torch.Tensor, pos_ids: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply 1D RoPE indexed by explicit integer `pos_ids` `[N]` to `x` `[N, H, Dh]`."""
    freqs = torch.outer(pos_ids.float(), inv_freq.to(device=x.device, dtype=torch.float32))  # [N, Dh/2]
    sin = freqs.sin().unsqueeze(1)  # [N, 1, Dh/2]
    cos = freqs.cos().unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.reshape(xf.shape)


@dataclass
class V11ModelConfig:
    backbone_name: str = 'intfloat/multilingual-e5-base'
    backbone_from_config: bool = True
    vocab_size: int = 50000
    num_layers: int = 6
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_attention_heads: int = 12
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    pad_token_id: int = 1

    split_layer: int = 2
    enable_early_gate: bool = True
    early_gate_threshold: float = 0.35
    early_gate_min_keep_ratio: float = 0.25
    max_sents_per_window: int = MAX_SENTS_PER_WINDOW

    meta_num_layers: int = 2
    meta_hidden_size: int = 256
    meta_intermediate_size: int = 512
    meta_num_heads: int = 4
    meta_max_position_embeddings: int = 72

    use_shared_mq_pool: bool = True
    tier1_pool_mode: str = 'shared'
    tier1_pool_queries: int = 2
    ffn_outlier_clip_val: float | None = 6.0
    ffn_keep_clip_on_export: bool = False
    fp32_last_n_ffn_output: int = 0
    fp32_ffn_output_layers: tuple[int, ...] = ()
    fp32_attn_output_layers: tuple[int, ...] = ()
    wrap_attn_output_qat: bool = False
    enable_ffn_qat: bool = False
    span_refiner_mode: str = 'mlp'
    span_refiner_dim: int = 256
    span_refiner_rope: bool = False
    span_skip_layer: int | None = None
    qf_duty_cos_features: bool = False

    num_l2: int = 93
    num_l1: int = 16
    num_oot_protos: int = 24
    num_skill_cats: int = len(SKILL_CATEGORIES_V8)
    num_assertions: int = len(SKILL_ASSERTIONS)
    role_dim: int | None = None
    use_company_meta: bool = True
    enable_quality_flag: bool = True
    enable_cross_cond: bool = True
    multi_sample_dropout: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V11ModelConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid}
        for key in ('fp32_ffn_output_layers', 'fp32_attn_output_layers'):
            if key in filtered and isinstance(filtered[key], (list, tuple)):
                filtered[key] = tuple(int(x) for x in filtered[key])
        return cls(**filtered)


class _ClippedLinearExport(nn.Module):
    """Pure ONNX opset-17 `Clip -> MatMul -> Add` wrapper preserving FFN activation clipping."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, clip_val: float):
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.weight = nn.Parameter(weight.detach().float().clone())
        self.bias = nn.Parameter(bias.detach().float().clone()) if bias is not None else None
        self.clip_val = float(clip_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float().clamp(-self.clip_val, self.clip_val)
        bf = self.bias.float() if self.bias is not None else None
        return F.linear(xf, self.weight.float(), bf).to(orig_dtype)


class OutlierClippedQATLinear(nn.Module):
    """Linear layer with outlier activation clipping + dynamic-INT8 QAT fake-quantization.

    Eliminates post-GELU activation spikes in FFN `output.dense` so ORT dynamic INT8
    quantization stays accurate across all encoder layers.
    """

    def __init__(
        self,
        linear: nn.Linear,
        *,
        clip_val: float | None = 6.0,
        reduce_range: bool = True,
        qat_enabled: bool = False,
        keep_clip_on_export: bool = False,
    ):
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.weight = nn.Parameter(linear.weight.detach().float().clone())
        self.bias = nn.Parameter(linear.bias.detach().float().clone()) if linear.bias is not None else None
        self.clip_val = float(clip_val) if clip_val is not None else None
        self.qmax_w = 64.0 if reduce_range else 127.0
        self.qat_enabled = bool(qat_enabled)
        self.keep_clip_on_export = bool(keep_clip_on_export)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        if self.clip_val is not None and (self.qat_enabled or self.keep_clip_on_export):
            xf = xf.clamp(-self.clip_val, self.clip_val)
        if not self.qat_enabled:
            return F.linear(xf, self.weight.float(), self.bias.float() if self.bias is not None else None).to(orig_dtype)

        # Dynamic asymmetric per-tensor fake quantization (mirrors ORT dynamic uint8 activations)
        a_min = torch.minimum(xf.detach().amin(), torch.zeros((), device=xf.device, dtype=xf.dtype))
        a_max = torch.maximum(xf.detach().amax(), torch.tensor(1e-5, device=xf.device, dtype=xf.dtype))
        a_scale = ((a_max - a_min) / 255.0).clamp(min=1e-7)
        a_zp = (-a_min / a_scale).round().clamp(0.0, 255.0)
        x_q = (_ste_round(xf / a_scale + a_zp).clamp(0.0, 255.0) - a_zp) * a_scale

        # Per-channel symmetric weight fake quantization
        wf = self.weight.float()
        w_scale = wf.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-7) / self.qmax_w
        w_q = _ste_round(wf / w_scale).clamp(-self.qmax_w, self.qmax_w) * w_scale
        bf = self.bias.float() if self.bias is not None else None
        return F.linear(x_q, w_q, bf).to(orig_dtype)

    def to_export_linear(self) -> nn.Module:
        """Fold learned weights into a pure `nn.Linear` (or `_ClippedLinearExport` when enabled) for ONNX export."""
        if self.keep_clip_on_export and self.clip_val is not None:
            return _ClippedLinearExport(self.weight, self.bias, self.clip_val)
        lin = nn.Linear(self.in_features, self.out_features, bias=(self.bias is not None))
        with torch.no_grad():
            lin.weight.copy_(self.weight.detach().float())
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.detach().float())
        return lin


def _iter_encoder_linear_slots(encoder: nn.Module, *, only_ffn_output: bool = False):
    layers = encoder.encoder.layer if hasattr(encoder, 'encoder') else encoder.layer
    for layer in layers:
        if only_ffn_output:
            yield layer.output, 'dense'
        else:
            for parent, attr in (
                (layer.attention.self, 'query'),
                (layer.attention.self, 'key'),
                (layer.attention.self, 'value'),
                (layer.attention.output, 'dense'),
                (layer.intermediate, 'dense'),
                (layer.output, 'dense'),
            ):
                yield parent, attr


def attach_v11_ffn_qat(
    model: nn.Module,
    *,
    clip_val: float = 6.0,
    wrap_all_encoder_linears: bool = False,
    qat_enabled: bool = True,
    keep_clip_on_export: bool = False,
    skip_last_n_layers: int = 0,
    skip_ffn_layers: tuple[int, ...] | list[int] = (),
    wrap_attn_output: bool = False,
    skip_attn_output_layers: tuple[int, ...] | list[int] = (),
    attn_clip_val: float | None = None,
) -> int:
    """Wrap FFN `output.dense` (and optionally `attention.output.dense`, or all encoder Linears) with `OutlierClippedQATLinear`."""
    layers = model.encoder.encoder.layer if hasattr(model.encoder, 'encoder') else model.encoder.layer
    n_layers = len(layers)
    cutoff = max(0, n_layers - int(skip_last_n_layers)) if skip_last_n_layers > 0 else n_layers
    skip_ffn_set = {int(x) for x in skip_ffn_layers}
    skip_attn_set = {int(x) for x in skip_attn_output_layers}
    eff_attn_clip = clip_val if attn_clip_val is None else attn_clip_val
    replaced = 0
    for l_idx, layer in enumerate(layers):
        if wrap_all_encoder_linears:
            if l_idx >= cutoff:
                continue
            slots = (
                (layer.attention.self, 'query', None),
                (layer.attention.self, 'key', None),
                (layer.attention.self, 'value', None),
                (layer.attention.output, 'dense', clip_val),
                (layer.intermediate, 'dense', clip_val),
                (layer.output, 'dense', clip_val),
            )
        else:
            slot_list: list[tuple[nn.Module, str, float | None]] = []
            skip_this_ffn = (l_idx in skip_ffn_set) if skip_ffn_set else (skip_last_n_layers > 0 and l_idx >= cutoff)
            if not skip_this_ffn:
                slot_list.append((layer.output, 'dense', clip_val))
            if wrap_attn_output and l_idx not in skip_attn_set:
                slot_list.append((layer.attention.output, 'dense', eff_attn_clip))
            slots = tuple(slot_list)
        for parent, attr, c_val in slots:
            mod = getattr(parent, attr)
            if isinstance(mod, nn.Linear):
                setattr(
                    parent,
                    attr,
                    OutlierClippedQATLinear(
                        mod,
                        clip_val=c_val,
                        qat_enabled=qat_enabled,
                        keep_clip_on_export=keep_clip_on_export,
                    ),
                )
                replaced += 1
            elif isinstance(mod, OutlierClippedQATLinear):
                mod.qat_enabled = qat_enabled
                mod.keep_clip_on_export = bool(keep_clip_on_export)
    return replaced


def set_v11_qat_mode(model: nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, OutlierClippedQATLinear):
            mod.qat_enabled = bool(enabled)


def fold_v11_qat_for_export(model: nn.Module) -> int:
    """Convert `OutlierClippedQATLinear` modules back to plain `nn.Linear` prior to ONNX export."""
    folded = 0
    for parent, attr in _iter_encoder_linear_slots(model.encoder, only_ffn_output=False):
        mod = getattr(parent, attr)
        if isinstance(mod, OutlierClippedQATLinear):
            setattr(parent, attr, mod.to_export_linear())
            folded += 1
    return folded


class LightweightMetaEncoder(nn.Module):
    """Standalone 2-layer encoder for `company_name` & `industry_raw` (decoupled from main backbone)."""

    def __init__(
        self,
        *,
        vocab_size: int = 50000,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_attention_heads: int = 4,
        intermediate_size: int = 512,
        max_position_embeddings: int = 72,
        pad_token_id: int = 1,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        cfg = XLMRobertaConfig(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            num_hidden_layers=int(num_layers),
            num_attention_heads=int(num_attention_heads),
            intermediate_size=int(intermediate_size),
            max_position_embeddings=int(max_position_embeddings),
            type_vocab_size=1,
            pad_token_id=int(pad_token_id),
        )
        try:
            self.encoder = AutoModel.from_config(cfg, attn_implementation='eager')
        except TypeError:
            self.encoder = AutoModel.from_config(cfg)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        m = (attention_mask > 0).float().unsqueeze(-1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        v = F.normalize(pooled, p=2, dim=-1, eps=1e-6)
        valid_seq = ((attention_mask > 0).sum(dim=1, keepdim=True) > 2).float()
        return v * valid_seq


class MetaEmbeddingCache:
    """In-memory LRU cache avoiding repeat inference on popular companies and industry labels."""

    def __init__(self, max_size: int = 16384):
        self.max_size = max(1, int(max_size))
        self._cache: OrderedDict[str, torch.Tensor | Any] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def normalize_key(text: str | None) -> str:
        return ' '.join((text or '').strip().lower().split())

    def get(self, key: str) -> Any | None:
        nk = self.normalize_key(key)
        if not nk:
            return None
        val = self._cache.get(nk)
        if val is None:
            self.misses += 1
            return None
        self._cache.move_to_end(nk)
        self.hits += 1
        return val

    def put(self, key: str, value: Any) -> None:
        nk = self.normalize_key(key)
        if not nk:
            return
        if nk in self._cache:
            self._cache.move_to_end(nk)
        self._cache[nk] = value
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            'size': len(self._cache),
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': float(self.hits / total) if total > 0 else 0.0,
        }


class RotaryCrossChunkFusionV11(nn.Module):
    """Native 2D active-window Cross-Chunk Transformer using `doc_ids` segment masks & `win_pos_ids` RoPE."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        *,
        bottleneck_dim: int | None = 256,
        ctx_gate_init: float = 0.10,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        cc_dim = int(bottleneck_dim) if bottleneck_dim is not None else int(hidden_size)
        self.cc_dim = cc_dim
        self.num_heads = max(4, cc_dim // 64)
        self.head_dim = cc_dim // self.num_heads
        if bottleneck_dim is not None:
            self.in_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, cc_dim))
            self.out_proj = nn.Linear(cc_dim, hidden_size)
        else:
            self.in_proj = None
            self.out_proj = None
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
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
        doc_ids: torch.Tensor,
        win_pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        N_win, _, D = h_local.shape
        hf = h_local.float()
        attn_f = (attention_mask > 0).float().unsqueeze(-1)
        v_mean = (hf * attn_f).sum(dim=1) / attn_f.sum(dim=1).clamp(min=1.0)
        x = 0.5 * hf[:, 0, :] + 0.5 * v_mean  # [N_win, D]
        if self.in_proj is not None:
            x = self.in_proj(x)

        H, Dh = self.num_heads, self.head_dim
        cc_dim = H * Dh
        same_doc = (doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0))  # [N_win, N_win]
        attn_bias = (~same_doc).float() * (-1e4)
        attn_bias = attn_bias.unsqueeze(0)  # [1, N_win, N_win]

        for layer in self.layers:
            xn = layer['norm1'](x)
            q = layer['q'](xn).view(N_win, H, Dh)
            k = layer['k'](xn).view(N_win, H, Dh)
            v = layer['v'](xn).view(N_win, H, Dh).permute(1, 0, 2)  # [H, N_win, Dh]
            q = _apply_indexed_rope(q, win_pos_ids, self.inv_freq).permute(1, 0, 2)
            k = _apply_indexed_rope(k, win_pos_ids, self.inv_freq).permute(1, 0, 2)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh)
            scores = scores + attn_bias
            weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(weights, v).permute(1, 0, 2).reshape(N_win, cc_dim)
            x = x + layer['o'](attn_out)
            x = x + layer['ffn'](layer['norm2'](x))

        c_global = self.final_norm(x)
        if self.out_proj is not None:
            c_global = self.out_proj(c_global)
        gate = torch.tanh(self.ctx_gate.float()).view(1, 1, D)
        return hf + gate * c_global.unsqueeze(1)


class ZoneGatedRoleHeadV11(nn.Module):
    """Native 2D active-window Role Head with Zone-Gated Hierarchical Chunk Pooling."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_l2: int = 93,
        num_l1: int = 16,
        num_oot_protos: int = 24,
        *,
        role_dim: int | None = None,
        fusion_dropout: float = 0.20,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.role_dim = int(role_dim) if role_dim is not None else min(512, int(hidden_size))
        self.attn_scorer = nn.Linear(hidden_size, 2)
        self.chunk_scorer = nn.Linear(hidden_size, 1)
        self.salience_scale = nn.Parameter(torch.tensor(1.0))
        self.chunk_salience_scale = nn.Parameter(torch.tensor(1.0))
        in_dim = hidden_size * 4 + 1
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
        doc_ids: torch.Tensor,
        has_title: torch.Tensor,
        zone_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N_win, L, D = h.shape
        B = has_title.shape[0]
        hf = h.float()
        doc_oh = _doc_onehot(doc_ids, B)  # [N_win, B]
        ht_b = has_title.float().view(B, 1)

        attn_b = attention_mask > 0
        title_mask = ((is_title_mask > 0) & attn_b).float()
        body_b = (is_title_mask == 0) & attn_b
        has_body_win = body_b.any(dim=1, keepdim=True)
        body_b = body_b | (attn_b & ~has_body_win)

        # Title mean across all active windows of each doc
        t_win_sum = torch.matmul(title_mask.unsqueeze(1), hf).squeeze(1)  # [N_win, D]
        t_win_cnt = title_mask.sum(dim=1, keepdim=True)  # [N_win, 1]
        v_title = (torch.matmul(doc_oh.t(), t_win_sum) / torch.matmul(doc_oh.t(), t_win_cnt).clamp(min=1.0)) * ht_b

        zone_probs = torch.softmax(zone_logits.float(), dim=-1)  # [N_win, L, Z]
        valid_sal = (1.0 - zone_probs[..., 0]).clamp(min=1e-4)

        sal_bias = self.salience_scale.float().clamp(0.0, 4.0) * torch.log(valid_sal).unsqueeze(-1)
        tok_scores = (self.attn_scorer(hf) + sal_bias).masked_fill(~body_b.unsqueeze(-1), -1e4)  # [N_win, L, 2]

        # Numerically stable segment softmax over (windows in doc b) x L tokens
        s_win_max = tok_scores.max(dim=1).values  # [N_win, 2]
        doc_oh_t = doc_oh.t().unsqueeze(-1)  # [B, N_win, 1]
        m_doc = (s_win_max.unsqueeze(0) * doc_oh_t + (-1e4) * (1.0 - doc_oh_t)).max(dim=1).values  # [B, 2]
        m_win = torch.matmul(doc_oh, m_doc).unsqueeze(1)  # [N_win, 1, 2]
        w_unnorm = torch.exp((tok_scores - m_win).clamp(min=-60.0, max=0.0)) * body_b.unsqueeze(-1).float()
        w_win_sum = w_unnorm.sum(dim=1)  # [N_win, 2]
        w_doc_sum = torch.matmul(doc_oh.t(), w_win_sum).clamp(min=1e-9).unsqueeze(-1)  # [B, 2, 1]
        vw_body = torch.matmul(w_unnorm.transpose(1, 2), hf)  # [N_win, 2, D]
        v_body = (torch.matmul(doc_oh.t(), vw_body.reshape(N_win, 2 * D)).reshape(B, 2, D) / w_doc_sum).reshape(B, 2 * D)

        # Zone-gated hierarchical chunk pooling per doc
        attn_f = attn_b.float()
        chunk_non_noise = (valid_sal * attn_f).sum(dim=1) / attn_f.sum(dim=1).clamp(min=1.0)  # [N_win]
        chunk_cls = hf[:, 0, :]  # [N_win, D]
        c_scores = self.chunk_scorer(chunk_cls).squeeze(-1) + self.chunk_salience_scale.float().clamp(0.0, 4.0) * torch.log(chunk_non_noise.clamp(min=1e-4))
        doc_oh_t2 = doc_oh.t()
        mc_doc = (c_scores.unsqueeze(0) * doc_oh_t2 + (-1e4) * (1.0 - doc_oh_t2)).max(dim=1).values  # [B]
        mc_win = torch.matmul(doc_oh, mc_doc)  # [N_win]
        c_unnorm = torch.exp((c_scores - mc_win).clamp(min=-60.0, max=0.0))  # [N_win]
        c_doc_sum = torch.matmul(doc_oh.t(), c_unnorm).clamp(min=1e-9).unsqueeze(-1)  # [B, 1]
        v_chunk_gated = torch.matmul(doc_oh.t(), chunk_cls * c_unnorm.unsqueeze(-1)) / c_doc_sum

        fused = self.fusion(torch.cat([v_title, v_body, v_chunk_gated, ht_b], dim=-1))
        z = F.normalize(fused, p=2, dim=-1, eps=1e-6)

        w_l2_n = F.normalize(self.w_l2.float(), p=2, dim=-1)
        w_l1_n = F.normalize(self.w_l1.float(), p=2, dim=-1)
        w_oot_n = F.normalize(self.w_oot.float(), p=2, dim=-1)

        cos_l2 = torch.matmul(z, w_l2_n.t())
        cos_l1 = torch.matmul(z, w_l1_n.t())
        cos_oot_max = torch.matmul(z, w_oot_n.t()).max(dim=-1, keepdim=True).values

        scale_l2 = self.log_scale_l2.float().exp().clamp(max=64.0)
        scale_l1 = self.log_scale_l1.float().exp().clamp(max=64.0)
        l2_logits = scale_l2 * torch.cat([cos_l2, cos_oot_max], dim=-1)
        l1_logits = scale_l1 * torch.cat([cos_l1, cos_oot_max], dim=-1)
        return l2_logits, l1_logits, cos_l2, z


class SharedMultiQueryAttnPool(nn.Module):
    """Fused 5-task x 2-query additive attention pool over `[N_win, L, D]` tokens (Optimization #5a)."""

    TASK_NAMES = ('ind', 'sen', 'mgr', 'ai', 'sec')

    def __init__(self, dim: int = 768, hidden: int = 192, out_dim: int = 256, n_queries_per_task: int = 2):
        super().__init__()
        self.dim = int(dim)
        self.n_q = int(n_queries_per_task)
        self.n_tasks = len(self.TASK_NAMES)
        total_q = self.n_tasks * self.n_q
        self.key_proj = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh())
        self.query_scores = nn.Linear(hidden, total_q, bias=False)
        self.out_projs = nn.ModuleDict({
            t: nn.Linear(dim * self.n_q, out_dim) for t in self.TASK_NAMES
        })

    def forward(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        doc_oh: torch.Tensor,
        task_weights: tuple[torch.Tensor | None, ...],
    ) -> dict[str, torch.Tensor]:
        N_win, L, D = h.shape
        B = doc_oh.shape[1]
        hf = h.float()
        valid_f = (attention_mask > 0).float()  # [N_win, L]
        base_scores = self.query_scores(self.key_proj(hf))  # [N_win, L, total_q]

        # Build per-task float valid masks and additive log zone biases (avoids bool Where ops in ORT)
        valid_q_list: list[torch.Tensor] = []
        bias_q_list: list[torch.Tensor] = []
        for tw in task_weights:
            if tw is None:
                vqf = valid_f
                bq = torch.zeros_like(hf[..., 0])
            else:
                twf = tw.float().clamp(min=0.0, max=1.0)
                strict_f = valid_f * (twf > 0.05).float()
                has_strict = (torch.matmul(doc_oh.t(), strict_f.sum(dim=1, keepdim=True)) > 0.5).float()  # [B, 1]
                doc_has_strict = torch.matmul(doc_oh, has_strict)  # [N_win, 1]
                vqf = doc_has_strict * strict_f + (1.0 - doc_has_strict) * valid_f
                bq = 0.5 * torch.log(twf.clamp(min=1e-3))
            valid_q_list.extend([vqf] * self.n_q)
            bias_q_list.extend([bq] * self.n_q)

        valid_all_f = torch.stack(valid_q_list, dim=-1)  # [N_win, L, total_q]
        bias_all = torch.stack(bias_q_list, dim=-1)
        scores = (base_scores + bias_all) * valid_all_f + (-1e4) * (1.0 - valid_all_f)

        s_win_max = scores.max(dim=1).values  # [N_win, total_q]
        doc_oh_t = doc_oh.t().unsqueeze(-1)  # [B, N_win, 1]
        m_doc = (s_win_max.unsqueeze(0) * doc_oh_t + (-1e4) * (1.0 - doc_oh_t)).max(dim=1).values  # [B, total_q]
        m_win = torch.matmul(doc_oh, m_doc).unsqueeze(1)
        w_unnorm = torch.exp((scores - m_win).clamp(min=-60.0, max=0.0)) * valid_all_f
        w_doc_sum = torch.matmul(doc_oh.t(), w_unnorm.sum(dim=1)).clamp(min=1e-9)  # [B, total_q]

        pooled_win = torch.matmul(w_unnorm.transpose(1, 2), hf)  # [N_win, total_q, D]
        total_q = self.n_tasks * self.n_q
        pooled_doc = torch.matmul(doc_oh.t(), pooled_win.reshape(N_win, total_q * D)).reshape(B, total_q, D)
        pooled_doc = pooled_doc / w_doc_sum.unsqueeze(-1)

        out: dict[str, torch.Tensor] = {}
        for ti, name in enumerate(self.TASK_NAMES):
            sl = pooled_doc[:, ti * self.n_q: (ti + 1) * self.n_q, :].reshape(B, self.n_q * D)
            out[name] = F.normalize(self.out_projs[name](sl), p=2, dim=-1, eps=1e-6)
        return out

    def query_orthogonality_loss(self) -> torch.Tensor:
        """Mean squared off-diagonal cosine similarity across each task's attention queries."""
        w_all = self.query_scores.weight.float()
        if self.n_q <= 1:
            return w_all.new_zeros(())
        eye = torch.eye(self.n_q, device=w_all.device, dtype=torch.bool)
        losses: list[torch.Tensor] = []
        for ti in range(self.n_tasks):
            w = w_all[ti * self.n_q: (ti + 1) * self.n_q]
            wn = F.normalize(w, p=2, dim=-1, eps=1e-6)
            gram = torch.matmul(wn, wn.t())
            losses.append((gram[~eye] ** 2).mean())
        return torch.stack(losses).mean()


class PerTaskMultiQueryAttnPool(nn.Module):
    """Decoupled per-task multi-query attention pool (5 dedicated LayerNorm+GELU projections)."""

    TASK_NAMES = ('ind', 'sen', 'mgr', 'ai', 'sec')

    def __init__(self, dim: int = 768, hidden: int = 192, out_dim: int = 256, n_queries_per_task: int = 3):
        super().__init__()
        self.dim = int(dim)
        self.n_q = int(n_queries_per_task)
        self.key_projs = nn.ModuleDict({
            t: nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU())
            for t in self.TASK_NAMES
        })
        self.query_scores = nn.ModuleDict({
            t: nn.Linear(hidden, self.n_q, bias=False)
            for t in self.TASK_NAMES
        })
        self.out_projs = nn.ModuleDict({
            t: nn.Linear(dim * self.n_q, out_dim)
            for t in self.TASK_NAMES
        })

    def forward(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        doc_oh: torch.Tensor,
        task_weights: tuple[torch.Tensor | None, ...],
    ) -> dict[str, torch.Tensor]:
        N_win, L, D = h.shape
        B = doc_oh.shape[1]
        hf = h.float()
        valid_f = (attention_mask > 0).float()
        doc_oh_t = doc_oh.t().unsqueeze(-1)  # [B, N_win, 1]
        out: dict[str, torch.Tensor] = {}

        for name, tw in zip(self.TASK_NAMES, task_weights):
            scores_raw = self.query_scores[name](self.key_projs[name](hf))  # [N_win, L, n_q]
            if tw is None:
                vqf = valid_f
                bq = torch.zeros_like(hf[..., 0])
            else:
                twf = tw.float().clamp(min=0.0, max=1.0)
                strict_f = valid_f * (twf > 0.05).float()
                has_strict = (torch.matmul(doc_oh.t(), strict_f.sum(dim=1, keepdim=True)) > 0.5).float()
                doc_has_strict = torch.matmul(doc_oh, has_strict)
                vqf = doc_has_strict * strict_f + (1.0 - doc_has_strict) * valid_f
                bq = 0.5 * torch.log(twf.clamp(min=1e-3))
            vqf_q = vqf.unsqueeze(-1)
            scores = (scores_raw + bq.unsqueeze(-1)) * vqf_q + (-1e4) * (1.0 - vqf_q)
            s_win_max = scores.max(dim=1).values  # [N_win, n_q]
            m_doc = (s_win_max.unsqueeze(0) * doc_oh_t + (-1e4) * (1.0 - doc_oh_t)).max(dim=1).values  # [B, n_q]
            m_win = torch.matmul(doc_oh, m_doc).unsqueeze(1)
            w_unnorm = torch.exp((scores - m_win).clamp(min=-60.0, max=0.0)) * vqf_q
            w_doc_sum = torch.matmul(doc_oh.t(), w_unnorm.sum(dim=1)).clamp(min=1e-9)  # [B, n_q]
            pooled_win = torch.matmul(w_unnorm.transpose(1, 2), hf)  # [N_win, n_q, D]
            pooled_doc = torch.matmul(doc_oh.t(), pooled_win.reshape(N_win, self.n_q * D)).reshape(B, self.n_q, D)
            pooled_doc = pooled_doc / w_doc_sum.unsqueeze(-1)
            out[name] = F.normalize(self.out_projs[name](pooled_doc.reshape(B, self.n_q * D)), p=2, dim=-1, eps=1e-6)
        return out

    def query_orthogonality_loss(self) -> torch.Tensor:
        """Mean squared off-diagonal cosine similarity across each task's attention queries."""
        first_w = next(iter(self.query_scores.values())).weight.float()
        if self.n_q <= 1:
            return first_w.new_zeros(())
        eye = torch.eye(self.n_q, device=first_w.device, dtype=torch.bool)
        losses: list[torch.Tensor] = []
        for name in self.TASK_NAMES:
            w = self.query_scores[name].weight.float()
            wn = F.normalize(w, p=2, dim=-1, eps=1e-6)
            gram = torch.matmul(wn, wn.t())
            losses.append((gram[~eye] ** 2).mean())
        return torch.stack(losses).mean()


class EarlyZoneGate(nn.Module):
    """Scheme A differentiable speculative sentence gate executed after Layer `split_layer`."""

    def __init__(self, hidden_size: int = 768, max_sents: int = MAX_SENTS_PER_WINDOW):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_sents = int(max_sents)
        # Features per sentence: [u_s (D), v_title_early (D), |u_s - v_t| (D), cos_sim (1), pos_frac (1), log_len (1)]
        in_dim = hidden_size * 3 + 3
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 64),
            nn.GELU(),
        )
        self.gate_head = nn.Linear(64, 1)
        # Slight positive bias (+0.6 -> ~64% keep at init) so initial E2E training avoids gradient collapse
        nn.init.constant_(self.gate_head.bias, 0.6)

    def forward(
        self,
        h_early: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        N_win, L, D = h_early.shape
        hf = h_early.float()
        attn_b = attention_mask > 0
        title_b = (is_title_mask > 0) & attn_b
        body_b = (is_body_mask > 0) & attn_b

        t_f = title_b.float().unsqueeze(-1)
        t_den = t_f.sum(dim=1).clamp(min=1.0)
        has_t = (t_f.sum(dim=1) > 0.5).float()
        v_title_early = ((hf * t_f).sum(dim=1) / t_den) * has_t  # [N_win, D]

        b_f = body_b.float().unsqueeze(-1)
        early_title_sum = (hf * t_f).sum(dim=1)  # [N_win, D]
        early_body_sum = (hf * b_f).sum(dim=1)  # [N_win, D]
        total_body_tok_count = b_f.sum(dim=1)  # [N_win, 1]

        s_range = torch.arange(1, self.max_sents + 1, device=sentence_ids.device, dtype=sentence_ids.dtype)
        is_sent_tok = body_b & (sentence_ids > 0)
        sent_tok_mask = (
            (sentence_ids.unsqueeze(1) == s_range.view(1, self.max_sents, 1))
            & is_sent_tok.unsqueeze(1)
        ).float()  # [N_win, S, L]

        sent_tok_counts = sent_tok_mask.sum(dim=-1, keepdim=True)  # [N_win, S, 1]
        sent_valid = (sent_tok_counts.squeeze(-1) > 0.5).float()  # [N_win, S]
        u_s = torch.matmul(sent_tok_mask, hf) / sent_tok_counts.clamp(min=1.0)  # [N_win, S, D]

        v_t_exp = v_title_early.unsqueeze(1).expand(-1, self.max_sents, -1)
        cos_tb = F.cosine_similarity(u_s, v_t_exp, dim=-1, eps=1e-6).unsqueeze(-1) * has_t.unsqueeze(1)
        num_sents_win = sent_valid.sum(dim=1, keepdim=True).clamp(min=1.0)  # [N_win, 1]
        pos_frac = (s_range.float().unsqueeze(0) / num_sents_win).clamp(max=1.0).unsqueeze(-1)
        log_len = torch.log1p(sent_tok_counts) / 5.0

        feat = torch.cat([u_s, v_t_exp, (u_s - v_t_exp).abs(), cos_tb, pos_frac, log_len], dim=-1)
        gate_h = self.proj(feat)
        sent_gate_logits = self.gate_head(gate_h).squeeze(-1)  # [N_win, S]
        sent_keep_probs = torch.sigmoid(sent_gate_logits)  # [N_win, S]

        tok_sent_keep = torch.matmul(sent_keep_probs.unsqueeze(1), sent_tok_mask).squeeze(1)  # [N_win, L]
        is_sent_f = is_sent_tok.float()
        tok_keep_prob = is_sent_f * tok_sent_keep + (1.0 - is_sent_f)

        # Pruned-noise bypass summary for Industry + QualityFlag heads
        prune_w = is_sent_f * (1.0 - tok_keep_prob)
        pruned_noise_sum = torch.matmul(prune_w.unsqueeze(1), hf).squeeze(1)  # [N_win, D]
        pruned_tok_count = prune_w.sum(dim=-1, keepdim=True)  # [N_win, 1]

        return {
            'sent_gate_logits': sent_gate_logits,
            'sent_keep_probs': sent_keep_probs,
            'sent_valid_mask': sent_valid,
            'tok_keep_prob': tok_keep_prob,
            'pruned_noise_sum': pruned_noise_sum,
            'pruned_tok_count': pruned_tok_count,
            'total_body_tok_count': total_body_tok_count,
            'early_body_sum': early_body_sum,
            'early_title_sum': early_title_sum,
        }


def compact_kept_tokens(
    h_early: torch.Tensor,
    attention_mask: torch.Tensor,
    is_title_mask: torch.Tensor,
    is_body_mask: torch.Tensor,
    tok_keep_prob: torch.Tensor,
    *,
    threshold: float = 0.35,
    min_keep_ratio: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Compact kept tokens into dense `[N_win, L_kept, D]` before running Layers `split_layer..L-1`."""
    N_win, L, D = h_early.shape
    attn_b = attention_mask > 0
    is_body_b = (is_body_mask > 0) & attn_b
    keep_bool = attn_b & ((~is_body_b) | (tok_keep_prob >= threshold))

    # Enforce per-window minimum kept body token floor via top-k scores
    if min_keep_ratio > 0.0:
        for wi in range(N_win):
            n_body = int(is_body_b[wi].sum().item())
            if n_body <= 0:
                continue
            min_body_keep = max(1, int(math.ceil(n_body * min_keep_ratio)))
            cur_body_keep = int((keep_bool[wi] & is_body_b[wi]).sum().item())
            if cur_body_keep < min_body_keep:
                body_scores = tok_keep_prob[wi].masked_fill(~is_body_b[wi], -1.0)
                top_idx = torch.topk(body_scores, k=min_body_keep).indices
                keep_bool[wi, top_idx] = True

    kept_counts = keep_bool.sum(dim=1)
    L_kept = max(1, int(kept_counts.max().item()))

    h_kept = torch.zeros((N_win, L_kept, D), device=h_early.device, dtype=h_early.dtype)
    kept_attn = torch.zeros((N_win, L_kept), device=attention_mask.device, dtype=attention_mask.dtype)
    kept_title = torch.zeros((N_win, L_kept), device=is_title_mask.device, dtype=is_title_mask.dtype)
    kept_body = torch.zeros((N_win, L_kept), device=is_body_mask.device, dtype=is_body_mask.dtype)
    kept_indices = torch.full((N_win, L_kept), -1, device=attention_mask.device, dtype=torch.long)

    for wi in range(N_win):
        idx = torch.nonzero(keep_bool[wi], as_tuple=False).squeeze(-1)
        k_n = int(idx.numel())
        if k_n > 0:
            h_kept[wi, :k_n] = h_early[wi, idx]
            kept_attn[wi, :k_n] = 1
            kept_title[wi, :k_n] = is_title_mask[wi, idx]
            kept_body[wi, :k_n] = is_body_mask[wi, idx]
            kept_indices[wi, :k_n] = idx

    return {
        'h_kept': h_kept,
        'kept_attn': kept_attn,
        'kept_title': kept_title,
        'kept_body': kept_body,
        'kept_indices': kept_indices,
        'token_keep_rate': float(kept_attn.sum().item() / max(1, int(attn_b.sum().item()))),
    }


def compute_speculative_gate_loss(
    sent_gate_logits: torch.Tensor,
    sent_keep_targets: torch.Tensor,
    sent_valid_mask: torch.Tensor,
    *,
    pos_weight: float = 2.8,
    target_keep_rate: float = 0.45,
    budget_weight: float = 4.0,
) -> dict[str, torch.Tensor | float]:
    """Asymmetric Recall-Weighted Sentence Gate Loss + One-Sided Budget Regularization."""
    valid = sent_valid_mask.float()
    probs = torch.sigmoid(sent_gate_logits.float())
    tgt = sent_keep_targets.float()

    # Binary CE with heavy penalty (`pos_weight`) when missing a skill-bearing sentence
    weights = torch.where(tgt > 0.5, torch.full_like(tgt, float(pos_weight)), torch.ones_like(tgt))
    bce_raw = F.binary_cross_entropy_with_logits(sent_gate_logits.float(), tgt, reduction='none')
    den = (weights * valid).sum().clamp(min=1.0)
    bce_loss = (bce_raw * weights * valid).sum() / den

    mean_keep = (probs * valid).sum() / valid.sum().clamp(min=1.0)
    excess = F.relu(mean_keep - float(target_keep_rate))
    budget_loss = excess.pow(2) + 0.1 * (mean_keep - float(target_keep_rate)).pow(2)
    total_loss = bce_loss + float(budget_weight) * budget_loss

    with torch.no_grad():
        pos_mask = (tgt > 0.5) & (valid > 0.5)
        n_pos = int(pos_mask.sum().item())
        if n_pos > 0:
            recalled = ((probs >= 0.35) & pos_mask).sum().item()
            pos_recall = float(recalled / n_pos)
            recalled_050 = ((probs >= 0.50) & pos_mask).sum().item()
            pos_recall_050 = float(recalled_050 / n_pos)
            missed_rate = float(1.0 - pos_recall)
        else:
            pos_recall = 1.0
            pos_recall_050 = 1.0
            missed_rate = 0.0

    return {
        'loss': total_loss,
        'bce_loss': bce_loss.detach(),
        'budget_loss': budget_loss.detach(),
        'mean_keep_rate': float(mean_keep.detach().item()),
        'pos_recall_at_035': pos_recall,
        'pos_recall_at_050': pos_recall_050,
        'missed_skill_sent_rate': missed_rate,
    }


def compute_v11_distillation_loss(
    student_out: dict[str, torch.Tensor],
    teacher_out: dict[str, torch.Tensor],
    *,
    temperature: float = 2.0,
    hidden_weight: float = 0.5,
    logit_weight: float = 1.0,
    span_weight: float = 0.5,
    meta_weight: float = 0.5,
    l2_logit_boost: float = 1.0,
    token_hidden_weight: float = 0.0,
    span_hidden_weight: float = 0.0,
    layer_align_pairs: tuple[tuple[int, int], ...] = (),
    layer_align_weight: float = 0.0,
    l7_var_reg_weight: float = 0.0,
    l7_var_target_std: float = 0.025,
    meta_distill_proj: nn.Module | None = None,
    has_co: torch.Tensor | None = None,
    has_ind_raw: torch.Tensor | None = None,
    valid_span_mask: torch.Tensor | None = None,
    valid_token_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Multi-task Logit + Representation + Zone/Span Proposal + Token Hidden + Meta Distillation from 12L Teacher."""
    T = float(temperature)
    kl_losses: list[torch.Tensor] = []
    kl_weights: list[float] = []
    for key in (
        'l2_logits',
        'l1_logits',
        'sec_l2_logits',
        'industry_logits',
        'seniority_cls_logits',
        'manager_logits',
        'ai_logits',
        'quality_flag_logits',
    ):
        if key in student_out and key in teacher_out and student_out[key].shape == teacher_out[key].shape:
            s_logp = F.log_softmax(student_out[key].float() / T, dim=-1)
            t_prob = F.softmax(teacher_out[key].detach().float() / T, dim=-1)
            kl_losses.append(F.kl_div(s_logp, t_prob, reduction='batchmean') * (T * T))
            kl_weights.append(float(l2_logit_boost) if key == 'l2_logits' else 1.0)

    for bce_key in ('hybrid_logit', 'seniority_has_logit', 'seniority_coral_logits'):
        if bce_key in student_out and bce_key in teacher_out and student_out[bce_key].shape == teacher_out[bce_key].shape:
            t_soft = torch.sigmoid(teacher_out[bce_key].detach().float() / T)
            kl_losses.append(F.binary_cross_entropy_with_logits(student_out[bce_key].float() / T, t_soft) * (T * T))
            kl_weights.append(1.0)

    if kl_losses:
        w_sum = max(1e-6, sum(kl_weights))
        logit_loss = sum(w * l for w, l in zip(kl_weights, kl_losses)) / w_sum
    else:
        logit_loss = torch.tensor(0.0, device=student_out['l2_logits'].device)

    def _masked_token_align(s_h: torch.Tensor, t_h: torch.Tensor) -> torch.Tensor:
        sn = F.normalize(s_h.float(), p=2, dim=-1, eps=1e-6)
        tn = F.normalize(t_h.detach().float(), p=2, dim=-1, eps=1e-6)
        per_tok = (1.0 - (sn * tn).sum(dim=-1)) + (sn - tn).pow(2).mean(dim=-1)
        if valid_token_mask is not None and valid_token_mask.shape == per_tok.shape:
            vm = valid_token_mask.float()
            return (per_tok * vm).sum() / vm.sum().clamp(min=1.0)
        return per_tok.mean()

    if 'z_doc' in student_out and 'z_doc' in teacher_out and student_out['z_doc'].shape == teacher_out['z_doc'].shape:
        z_s = F.normalize(student_out['z_doc'].float(), p=2, dim=-1)
        z_t = F.normalize(teacher_out['z_doc'].detach().float(), p=2, dim=-1)
        hidden_loss = (1.0 - (z_s * z_t).sum(dim=-1)).mean() + F.mse_loss(z_s, z_t)
    else:
        hidden_loss = torch.tensor(0.0, device=logit_loss.device)

    token_hidden_loss = torch.tensor(0.0, device=logit_loss.device)
    if float(token_hidden_weight) > 0.0 and 'h_fused' in student_out and 'h_fused' in teacher_out:
        if student_out['h_fused'].shape == teacher_out['h_fused'].shape:
            token_hidden_loss = _masked_token_align(student_out['h_fused'], teacher_out['h_fused'])

    span_hidden_loss = torch.tensor(0.0, device=logit_loss.device)
    if float(span_hidden_weight) > 0.0 and 'h_out' in student_out and 'h_span' in teacher_out:
        if student_out['h_out'].shape == teacher_out['h_span'].shape:
            span_hidden_loss = _masked_token_align(student_out['h_out'], teacher_out['h_span'])

    layer_align_loss = torch.tensor(0.0, device=logit_loss.device)
    if (
        float(layer_align_weight) > 0.0
        and layer_align_pairs
        and 'layer_hidden_states' in student_out
        and 'layer_hidden_states' in teacher_out
    ):
        s_hs = student_out['layer_hidden_states']
        t_hs = teacher_out['layer_hidden_states']
        pair_losses: list[torch.Tensor] = []
        for s_i, t_i in layer_align_pairs:
            if s_i in s_hs and t_i in t_hs and s_hs[s_i].shape == t_hs[t_i].shape:
                pair_losses.append(_masked_token_align(s_hs[s_i], t_hs[t_i]))
        if pair_losses:
            layer_align_loss = torch.stack(pair_losses).mean()

    l7_var_reg_loss = torch.tensor(0.0, device=logit_loss.device)
    if float(l7_var_reg_weight) > 0.0 and 'layer_hidden_states' in student_out and student_out['layer_hidden_states']:
        s_hs = student_out['layer_hidden_states']
        s_last = s_hs[max(s_hs.keys())].float()
        if valid_token_mask is not None and valid_token_mask.shape == s_last.shape[:2]:
            sel = s_last[valid_token_mask > 0]
            if sel.shape[0] < 4:
                sel = s_last.reshape(-1, s_last.shape[-1])
        else:
            sel = s_last.reshape(-1, s_last.shape[-1])
        if sel.shape[0] >= 2:
            tok_norm = F.normalize(sel, p=2, dim=-1, eps=1e-6)
            l7_var_reg_loss = F.relu(float(l7_var_target_std) - tok_norm.std(dim=0)).mean()

    span_parts: list[torch.Tensor] = []
    if 'banded_span_scores' in student_out and 'banded_span_scores' in teacher_out:
        sb = student_out['banded_span_scores'].float()
        tb = teacher_out['banded_span_scores'].detach().float()
        if sb.shape == tb.shape:
            mask = valid_span_mask.bool() if valid_span_mask is not None else (tb > -1e3)
            w = torch.ones_like(tb)
            w = torch.where(tb > -1.5, torch.full_like(tb, 6.0), w)
            w = torch.where(tb > -0.5, torch.full_like(tb, 20.0), w)
            hard_fp = (sb.detach() > -0.25) & (tb < -0.5)
            w = torch.where(hard_fp, torch.full_like(tb, 12.0), w)
            w = w * mask.float()
            l_reg = (F.smooth_l1_loss(sb, tb, reduction='none') * w).sum() / w.sum().clamp(min=1.0)
            pos_t = mask & (tb > -0.25)
            if pos_t.any():
                l_peak = (
                    F.binary_cross_entropy_with_logits(sb[pos_t], torch.sigmoid(tb[pos_t]))
                    + F.smooth_l1_loss(sb[pos_t], tb[pos_t])
                )
                l_band = l_reg + 1.2 * l_peak
            else:
                l_band = l_reg
            # Per-window Top-K boundary ranking KL (only windows with >= 2 valid cells)
            n_win_r = sb.shape[0]
            sb_flat = sb.reshape(n_win_r, -1)
            tb_flat = tb.reshape(n_win_r, -1)
            m_flat = mask.reshape(n_win_r, -1)
            valid_win_r = m_flat.sum(dim=1) >= 2
            if valid_win_r.any() and sb_flat.shape[1] >= 2:
                k_top = min(64, int(sb_flat.shape[1]))
                tb_masked = tb_flat[valid_win_r].masked_fill(~m_flat[valid_win_r], -1e4)
                top_idx = torch.topk(tb_masked, k=k_top, dim=-1).indices
                tb_top = torch.gather(tb_masked, 1, top_idx)
                sb_top = torch.gather(sb_flat[valid_win_r].masked_fill(~m_flat[valid_win_r], -1e4), 1, top_idx)
                t_rank = 1.5
                l_rank = F.kl_div(
                    F.log_softmax(sb_top / t_rank, dim=-1),
                    F.softmax(tb_top / t_rank, dim=-1),
                    reduction='batchmean',
                ) * (t_rank * t_rank)
                l_band = l_band + 0.5 * l_rank
            span_parts.append(l_band)

    for tok_key in ('zone_logits', 'bio_logits'):
        if tok_key in student_out and tok_key in teacher_out and student_out[tok_key].shape == teacher_out[tok_key].shape:
            s_t = F.log_softmax(student_out[tok_key].float() / T, dim=-1)
            t_t = F.softmax(teacher_out[tok_key].detach().float() / T, dim=-1)
            tok_kl = F.kl_div(s_t, t_t, reduction='none').sum(dim=-1) * (T * T)
            if tok_key == 'bio_logits':
                non_o = teacher_out['bio_logits'].detach().argmax(dim=-1) > 0
                w_tok = torch.where(non_o, torch.full_like(tok_kl, 8.0), torch.ones_like(tok_kl))
            else:
                w_tok = torch.ones_like(tok_kl)
            if valid_token_mask is not None and valid_token_mask.shape == tok_kl.shape:
                w_tok = w_tok * valid_token_mask.float()
            span_parts.append((tok_kl * w_tok).sum() / w_tok.sum().clamp(min=1.0))

    span_loss = torch.stack(span_parts).mean() if span_parts else torch.tensor(0.0, device=logit_loss.device)

    meta_parts: list[torch.Tensor] = []
    if meta_distill_proj is not None:
        for key, mask_t in (('v_co', has_co), ('v_ind_raw', has_ind_raw)):
            s_vec = student_out.get(key)
            t_vec = teacher_out.get(key)
            if s_vec is None or t_vec is None or s_vec.shape[0] != t_vec.shape[0]:
                continue
            p_s = F.normalize(meta_distill_proj(s_vec.float()), p=2, dim=-1)
            p_t = F.normalize(t_vec.detach().float(), p=2, dim=-1)
            if p_s.shape != p_t.shape:
                continue
            row_l = (1.0 - (p_s * p_t).sum(dim=-1)) + F.mse_loss(p_s, p_t, reduction='none').mean(dim=-1)
            if mask_t is not None and mask_t.shape[0] == row_l.shape[0]:
                m = (mask_t.float() > 0.5).float()
                if float(m.sum().item()) > 0.5:
                    meta_parts.append((row_l * m).sum() / m.sum().clamp(min=1.0))
            else:
                meta_parts.append(row_l.mean())
    meta_loss = torch.stack(meta_parts).mean() if meta_parts else torch.tensor(0.0, device=logit_loss.device)

    total = (
        float(logit_weight) * logit_loss
        + float(hidden_weight) * hidden_loss
        + float(span_weight) * span_loss
        + float(meta_weight) * meta_loss
        + float(token_hidden_weight) * token_hidden_loss
        + float(span_hidden_weight) * span_hidden_loss
        + float(layer_align_weight) * layer_align_loss
        + float(l7_var_reg_weight) * l7_var_reg_loss
    )
    return {
        'loss': total,
        'logit_loss': logit_loss.detach(),
        'hidden_loss': hidden_loss.detach(),
        'span_loss': span_loss.detach(),
        'meta_loss': meta_loss.detach(),
        'token_hidden_loss': token_hidden_loss.detach(),
        'span_hidden_loss': span_hidden_loss.detach(),
        'layer_align_loss': layer_align_loss.detach(),
        'l7_var_reg_loss': l7_var_reg_loss.detach(),
    }


def _select_layer_indices(teacher_layers: int, student_layers: int) -> list[int]:
    if student_layers >= teacher_layers:
        return list(range(teacher_layers))
    if student_layers == 1:
        return [teacher_layers - 1]
    return [round(i * (teacher_layers - 1) / (student_layers - 1)) for i in range(student_layers)]


def init_v11_student_from_teacher(
    student: XDataUnifiedModelV11Fast,
    teacher_or_state_dict: nn.Module | dict[str, torch.Tensor],
    *,
    old_to_new_vocab: list[int] | None = None,
    new_to_old_vocab: list[int] | None = None,
) -> dict[str, Any]:
    """Initialize compressed V11 student (6L/8L + FFN 2048 + 50K vocab) from 12L V10.0 teacher."""
    if isinstance(teacher_or_state_dict, nn.Module):
        t_sd = {k: v.detach().cpu() for k, v in teacher_or_state_dict.state_dict().items()}
    else:
        t_sd = teacher_or_state_dict.get('model_state_dict', teacher_or_state_dict)

    s_sd = student.state_dict()
    copied = 0
    pruned_ffn = 0
    vocab_gathered = 0

    # Infer teacher layer count
    layer_indices = set()
    for k in t_sd:
        if k.startswith('encoder.encoder.layer.'):
            parts = k.split('.')
            if parts[3].isdigit():
                layer_indices.add(int(parts[3]))
    t_num_layers = (max(layer_indices) + 1) if layer_indices else student.cfg.num_layers
    mapped_layers = _select_layer_indices(t_num_layers, student.cfg.num_layers)

    # Remap old_to_new -> new_to_old list if needed
    gather_idx: torch.Tensor | None = None
    if new_to_old_vocab is not None:
        gather_idx = torch.tensor(new_to_old_vocab, dtype=torch.long)
    elif old_to_new_vocab is not None:
        max_new = max(i for i in old_to_new_vocab if i >= 0)
        inv = [0] * (max_new + 1)
        for old_i, new_i in enumerate(old_to_new_vocab):
            if new_i >= 0:
                inv[new_i] = old_i
        gather_idx = torch.tensor(inv, dtype=torch.long)

    with torch.no_grad():
        # Embeddings & encoder non-layer weights
        for sk, sv in list(s_sd.items()):
            if sk == 'encoder.embeddings.word_embeddings.weight' and sk in t_sd:
                tw = t_sd[sk]
                if gather_idx is not None and gather_idx.numel() == sv.shape[0] and tw.shape[1] == sv.shape[1]:
                    s_sd[sk].copy_(tw[gather_idx])
                    vocab_gathered = int(sv.shape[0])
                    copied += 1
                elif tw.shape == sv.shape:
                    s_sd[sk].copy_(tw)
                    copied += 1
            elif sk.startswith('encoder.embeddings.') and sk in t_sd and t_sd[sk].shape == sv.shape:
                s_sd[sk].copy_(t_sd[sk])
                copied += 1
            elif not sk.startswith(('encoder.', 'meta_encoder.', 'meta_distill_proj.', 'early_zone_gate.', 'pruned_ind_bypass.', 'qf_early_skip.')):
                if sk in t_sd and t_sd[sk].shape == sv.shape:
                    s_sd[sk].copy_(t_sd[sk])
                    copied += 1

        # Initialize MetaEncoder word embeddings from SVD projection of Teacher word embeddings
        meta_svd_init = False
        meta_emb_key = 'meta_encoder.encoder.embeddings.word_embeddings.weight'
        t_we_key = 'encoder.embeddings.word_embeddings.weight'
        if meta_emb_key in s_sd and t_we_key in t_sd:
            mv = s_sd[meta_emb_key]
            tw = t_sd[t_we_key]
            dm = int(mv.shape[1])
            if gather_idx is not None and gather_idx.numel() == mv.shape[0] and tw.shape[1] >= dm:
                tw_s = tw[gather_idx].float()
            elif tw.shape[0] >= mv.shape[0] and tw.shape[1] >= dm:
                tw_s = tw[:mv.shape[0]].float()
            else:
                tw_s = None
            if tw_s is not None:
                cov = tw_s.T @ tw_s
                _, evecs = torch.linalg.eigh(cov)
                proj = evecs[:, -dm:].flip(dims=[1])
                meta_emb = tw_s @ proj
                t_std = float(tw_s.std().item())
                m_std = float(meta_emb.std().item())
                if t_std > 1e-6 and m_std > 1e-6:
                    meta_emb = meta_emb * (t_std / m_std)
                pad_id = int(student.cfg.pad_token_id)
                if 0 <= pad_id < meta_emb.shape[0]:
                    meta_emb[pad_id].zero_()
                mv.copy_(meta_emb.to(mv.dtype))
                meta_svd_init = True
                copied += 1

        # Layer-wise transfer + L2 importance-pruned FFN width compression (3072 -> 2048)
        for s_idx, t_idx in enumerate(mapped_layers):
            s_pref = f'encoder.encoder.layer.{s_idx}.'
            t_pref = f'encoder.encoder.layer.{t_idx}.'
            t_inter_w = t_sd.get(f'{t_pref}intermediate.dense.weight')
            t_inter_b = t_sd.get(f'{t_pref}intermediate.dense.bias')
            t_out_w = t_sd.get(f'{t_pref}output.dense.weight')
            t_out_b = t_sd.get(f'{t_pref}output.dense.bias')

            # Standard attention & LayerNorm params
            for sk in list(s_sd.keys()):
                if not sk.startswith(s_pref):
                    continue
                suffix = sk[len(s_pref):]
                if suffix.startswith(('intermediate.dense.', 'output.dense.')):
                    continue
                tk = f'{t_pref}{suffix}'
                if tk in t_sd and t_sd[tk].shape == s_sd[sk].shape:
                    s_sd[sk].copy_(t_sd[tk])
                    copied += 1

            # FFN params (with magnitude pruning when student_intermediate < teacher_intermediate)
            s_inter_key = f'{s_pref}intermediate.dense.weight'
            if s_inter_key in s_sd and t_inter_w is not None and t_out_w is not None:
                s_inter_dim = s_sd[s_inter_key].shape[0]
                t_inter_dim = t_inter_w.shape[0]
                if s_inter_dim == t_inter_dim:
                    s_sd[f'{s_pref}intermediate.dense.weight'].copy_(t_inter_w)
                    if t_inter_b is not None:
                        s_sd[f'{s_pref}intermediate.dense.bias'].copy_(t_inter_b)
                    s_sd[f'{s_pref}output.dense.weight'].copy_(t_out_w)
                    if t_out_b is not None:
                        s_sd[f'{s_pref}output.dense.bias'].copy_(t_out_b)
                    copied += 4
                elif s_inter_dim < t_inter_dim:
                    imp = t_inter_w.float().norm(dim=1) * t_out_w.float().norm(dim=0)
                    keep = torch.topk(imp, k=s_inter_dim, sorted=False).indices.sort().values
                    s_sd[f'{s_pref}intermediate.dense.weight'].copy_(t_inter_w[keep])
                    if t_inter_b is not None:
                        s_sd[f'{s_pref}intermediate.dense.bias'].copy_(t_inter_b[keep])
                    s_sd[f'{s_pref}output.dense.weight'].copy_(t_out_w[:, keep])
                    if t_out_b is not None:
                        s_sd[f'{s_pref}output.dense.bias'].copy_(t_out_b)
                    pruned_ffn += 1
                    copied += 4

    student.load_state_dict(s_sd, strict=False)
    return {
        'mapped_layers': mapped_layers,
        'copied_tensors': copied,
        'pruned_ffn_layers': pruned_ffn,
        'vocab_gathered': vocab_gathered,
        'meta_svd_init': meta_svd_init,
    }


class HybridSpanRefinerV11(nn.Module):
    """ONNX opset-17 safe dilated Conv1d + 1-layer bottleneck Self-Attention span refiner (optional 1D RoPE + mid-layer skip)."""

    def __init__(
        self,
        hidden_size: int,
        role_dim: int,
        d_mid: int = 256,
        num_heads: int = 4,
        *,
        use_rope: bool = False,
        mid_skip_dim: int | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.role_dim = int(role_dim)
        self.d_mid = int(d_mid)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_mid // self.num_heads
        self.use_rope = bool(use_rope)
        self.in_proj = nn.Sequential(
            nn.Linear(self.hidden_size + self.role_dim, self.d_mid),
            nn.LayerNorm(self.d_mid),
            nn.GELU(),
        )
        if mid_skip_dim is not None:
            self.mid_skip_proj: nn.Module | None = nn.Sequential(
                nn.LayerNorm(int(mid_skip_dim)),
                nn.Linear(int(mid_skip_dim), self.d_mid),
            )
            self.mid_skip_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.25))
        else:
            self.mid_skip_proj = None
            self.mid_skip_gate = None
        if self.use_rope:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / float(max(1, self.head_dim))))
            self.register_buffer('inv_freq', inv_freq, persistent=False)
        self.convs = nn.ModuleList([
            nn.ModuleDict({
                'norm': nn.LayerNorm(self.d_mid),
                'dw': nn.Conv1d(self.d_mid, self.d_mid, kernel_size=3, padding=d, dilation=d, groups=self.d_mid),
                'pw1': nn.Linear(self.d_mid, self.d_mid * 2),
                'pw2': nn.Linear(self.d_mid, self.d_mid),
            })
            for d in (1, 2, 4)
        ])
        self.norm1 = nn.LayerNorm(self.d_mid)
        self.qkv = nn.Linear(self.d_mid, self.d_mid * 3)
        self.o_proj = nn.Linear(self.d_mid, self.d_mid)
        self.norm2 = nn.LayerNorm(self.d_mid)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_mid, self.d_mid * 2),
            nn.GELU(),
            nn.Linear(self.d_mid * 2, self.d_mid),
        )
        out_lin = nn.Linear(self.d_mid, self.hidden_size)
        nn.init.normal_(out_lin.weight, mean=0.0, std=0.02)
        nn.init.zeros_(out_lin.bias)
        self.out_proj = nn.Sequential(nn.LayerNorm(self.d_mid), out_lin)

    def _apply_seq_rope(self, t: torch.Tensor) -> torch.Tensor:
        # t: [N, H, L, Dh]
        L = t.shape[2]
        pos = torch.arange(L, device=t.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=t.device, dtype=torch.float32))  # [L, Dh/2]
        cos = freqs.cos().view(1, 1, L, -1)
        sin = freqs.sin().view(1, 1, L, -1)
        tf = t.float()
        x1, x2 = tf[..., 0::2], tf[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).reshape(tf.shape)

    def forward(
        self,
        hf: torch.Tensor,
        z_exp: torch.Tensor,
        attention_mask: torch.Tensor,
        h_mid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.in_proj(torch.cat([hf.float(), z_exp.float()], dim=-1))
        if self.mid_skip_proj is not None and self.mid_skip_gate is not None and h_mid is not None:
            x = x + self.mid_skip_gate.float() * self.mid_skip_proj(h_mid.float())
        attn_f = (attention_mask > 0).float()
        m = attn_f.unsqueeze(-1)
        for blk in self.convs:
            h = blk['norm'](x) * m
            h = blk['dw'](h.transpose(1, 2)).transpose(1, 2)
            a, b = blk['pw1'](h).chunk(2, dim=-1)
            x = x + blk['pw2'](a * F.gelu(b)) * m
        N, L, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        xn = self.norm1(x)
        q, k, v = self.qkv(xn).chunk(3, dim=-1)
        q = q.view(N, L, H, Dh).transpose(1, 2)
        k = k.view(N, L, H, Dh).transpose(1, 2)
        v = v.view(N, L, H, Dh).transpose(1, 2)
        if self.use_rope:
            q = self._apply_seq_rope(q)
            k = self._apply_seq_rope(k)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(Dh)
        scores = scores + (1.0 - attn_f[:, None, None, :]) * (-1e4)
        ao = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape(N, L, D)
        x = x + self.o_proj(ao)
        x = x + self.ffn(self.norm2(x))
        return self.out_proj(x) * m


class XDataUnifiedModelV11Fast(nn.Module):
    """Unified V11 Multi-Task Model combining 2D packing, split meta, SharedPool, QAT & EarlyZoneGate."""

    def __init__(self, cfg: V11ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or V11ModelConfig()
        c = self.cfg
        if c.backbone_from_config:
            enc_cfg = XLMRobertaConfig(
                vocab_size=int(c.vocab_size),
                hidden_size=int(c.hidden_size),
                num_hidden_layers=int(c.num_layers),
                num_attention_heads=int(c.num_attention_heads),
                intermediate_size=int(c.intermediate_size),
                max_position_embeddings=int(c.max_position_embeddings),
                type_vocab_size=int(c.type_vocab_size),
                pad_token_id=int(c.pad_token_id),
            )
            try:
                self.encoder = AutoModel.from_config(enc_cfg, attn_implementation='eager')
            except TypeError:
                self.encoder = AutoModel.from_config(enc_cfg)
        else:
            hf_cfg = AutoConfig.from_pretrained(c.backbone_name, local_files_only=True)
            hf_cfg.num_hidden_layers = int(c.num_layers)
            hf_cfg.intermediate_size = int(c.intermediate_size)
            try:
                self.encoder = AutoModel.from_config(hf_cfg, attn_implementation='eager')
            except TypeError:
                self.encoder = AutoModel.from_config(hf_cfg)

        self.hidden_size = int(self.encoder.config.hidden_size)
        self.num_layers = int(self.encoder.config.num_hidden_layers)
        self.split_layer = max(1, min(self.num_layers, int(c.split_layer)))
        self.enable_early_gate = bool(c.enable_early_gate) and (self.split_layer < self.num_layers)
        self.num_l2 = int(c.num_l2)
        self.num_l1 = int(c.num_l1)
        self.use_company_meta = bool(c.use_company_meta)
        self.enable_quality_flag = bool(c.enable_quality_flag)
        self.use_cross_cond = bool(c.enable_cross_cond)

        D = self.hidden_size
        role_dim = int(c.role_dim) if c.role_dim is not None else min(512, D)
        self.role_dim = role_dim
        v_dim = 256 if D >= 384 else max(128, D // 2)
        self.v_dim = v_dim
        head_hidden = 384 if D >= 512 else 256
        drop = 0.20

        # Optimization #4: Standalone Lightweight Meta Encoder (decoupled from main backbone)
        if self.use_company_meta:
            self.meta_encoder = LightweightMetaEncoder(
                vocab_size=int(self.encoder.config.vocab_size),
                hidden_size=int(c.meta_hidden_size),
                num_layers=int(c.meta_num_layers),
                num_attention_heads=int(c.meta_num_heads),
                intermediate_size=int(c.meta_intermediate_size),
                max_position_embeddings=int(c.meta_max_position_embeddings),
                pad_token_id=int(c.pad_token_id),
            )
            self.meta_proj = nn.Sequential(nn.Linear(int(c.meta_hidden_size), v_dim), nn.LayerNorm(v_dim))
            self.meta_distill_proj = nn.Linear(int(c.meta_hidden_size), self.hidden_size, bias=False)
            self.missing_co_emb = nn.Parameter(torch.randn(1, v_dim) * 0.05)
            self.missing_ind_raw_emb = nn.Parameter(torch.randn(1, v_dim) * 0.05)
            self.meta_flag_mlp = nn.Sequential(nn.Linear(2, 32), nn.LayerNorm(32), nn.GELU())
        else:
            self.meta_encoder = None
            self.meta_distill_proj = None

        # Scheme A: EarlyZoneGate + pruned-noise residual bypass
        if self.enable_early_gate:
            self.early_zone_gate = EarlyZoneGate(D, max_sents=int(c.max_sents_per_window))
            self.early_pruned_noise_proj = nn.Sequential(nn.Linear(D, v_dim), nn.LayerNorm(v_dim), nn.GELU())
            self.pruned_ind_bypass = nn.Linear(v_dim + 1, len(INDUSTRY_LABELS))
            nn.init.zeros_(self.pruned_ind_bypass.weight)
            nn.init.zeros_(self.pruned_ind_bypass.bias)
            if self.enable_quality_flag:
                self.qf_early_skip = nn.Linear(3, len(QUALITY_FLAG_LABELS))
                nn.init.zeros_(self.qf_early_skip.weight)
                nn.init.zeros_(self.qf_early_skip.bias)
        else:
            self.early_zone_gate = None

        # Optimization #2: Native 2D Active-Window CrossChunk & RoleHead
        cc_bn = 256 if D > 512 else None
        self.cross_chunk = RotaryCrossChunkFusionV11(hidden_size=D, num_layers=2, bottleneck_dim=cc_bn, ctx_gate_init=0.10)
        self.zone_head = LatentZoneSalienceHead(hidden_size=D, num_zones=NUM_LATENT_ZONES)
        self.role_head = ZoneGatedRoleHeadV11(
            hidden_size=D,
            num_l2=self.num_l2,
            num_l1=self.num_l1,
            num_oot_protos=int(c.num_oot_protos),
            role_dim=role_dim,
            fusion_dropout=drop,
        )
        self.span_head = BandedSpanHeadV7(
            hidden_size=D,
            num_cats=int(c.num_skill_cats),
            num_asserts=int(c.num_assertions),
            gp_dim=(96 if D > 512 else 64),
            span_hidden=(384 if D > 512 else 256),
            aux_dim=(64 if D > 512 else 32),
            span_dropout=0.15,
            norm_aux=True,
        )

        # Optimization #5a: Shared or Per-Task MultiQueryAttnPool
        pool_hidden = 192 if D >= 384 else 128
        if c.tier1_pool_mode == 'per_task':
            self.shared_mq_pool: nn.Module = PerTaskMultiQueryAttnPool(
                D, hidden=pool_hidden, out_dim=v_dim, n_queries_per_task=int(c.tier1_pool_queries),
            )
        else:
            self.shared_mq_pool = SharedMultiQueryAttnPool(
                D, hidden=pool_hidden, out_dim=v_dim, n_queries_per_task=int(c.tier1_pool_queries),
            )
        self.view_proj = nn.Sequential(nn.Linear(D, v_dim), nn.LayerNorm(v_dim), nn.GELU())
        self.role_to_t1 = nn.Sequential(nn.Linear(role_dim, v_dim), nn.LayerNorm(v_dim), nn.GELU())

        ind_in_dim = (v_dim * 6 + 32) if self.use_company_meta else (v_dim * 4)
        self.industry_head = _MLPHead(ind_in_dim, head_hidden, len(INDUSTRY_LABELS), dropout=drop, multi_sample_dropout=c.multi_sample_dropout)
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
        self.manager_head = _MLPHead(v_dim * 4, head_hidden, len(MANAGER_LABELS), dropout=drop, multi_sample_dropout=c.multi_sample_dropout)
        self.ai_head = _MLPHead(v_dim * 4, head_hidden, len(AI_ADOPTION_LABELS), dropout=drop, multi_sample_dropout=c.multi_sample_dropout)
        self.sec_proj = nn.Sequential(
            nn.Linear(role_dim + v_dim * 2, role_dim),
            nn.LayerNorm(role_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(role_dim, role_dim),
        )
        self.sec_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.hybrid_scalar_mlp = nn.Sequential(nn.Linear(4, 32), nn.LayerNorm(32), nn.GELU())
        self.hybrid_gate = _MLPHead(v_dim * 2 + 32, 256, 1, dropout=drop, multi_sample_dropout=c.multi_sample_dropout)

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
            if c.span_refiner_mode == 'hybrid_conv_attn':
                skip_dim = D if (c.span_skip_layer is not None and 1 <= int(c.span_skip_layer) < self.num_layers) else None
                self.span_refiner = HybridSpanRefinerV11(
                    D,
                    role_dim,
                    d_mid=int(c.span_refiner_dim),
                    use_rope=bool(c.span_refiner_rope),
                    mid_skip_dim=skip_dim,
                )
                self.span_zone_head = LatentZoneSalienceHead(hidden_size=D, num_zones=NUM_LATENT_ZONES)
            else:
                self.span_refiner = None
                self.span_zone_head = None
        else:
            self.span_refiner = None
            self.span_zone_head = None

        if self.enable_quality_flag:
            qf_s_dim = 8 if c.qf_duty_cos_features else 6
            self.qf_proj = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128))
            self.qf_scalar_mlp = nn.Sequential(nn.Linear(qf_s_dim, 32), nn.LayerNorm(32), nn.GELU())
            self.quality_flag_head = _MLPHead(128 * 4 + 32, 192, len(QUALITY_FLAG_LABELS), dropout=0.25, multi_sample_dropout=c.multi_sample_dropout)
            self.qf_scalar_skip = nn.Linear(qf_s_dim, len(QUALITY_FLAG_LABELS))

        if c.enable_ffn_qat:
            attach_v11_ffn_qat(
                self,
                clip_val=float(c.ffn_outlier_clip_val or 6.0),
                qat_enabled=True,
                keep_clip_on_export=bool(c.ffn_keep_clip_on_export),
                skip_last_n_layers=int(c.fp32_last_n_ffn_output),
                skip_ffn_layers=c.fp32_ffn_output_layers,
                wrap_attn_output=bool(c.wrap_attn_output_qat),
                skip_attn_output_layers=c.fp32_attn_output_layers,
            )

    def encode_meta(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.meta_encoder is None:
            return torch.zeros((input_ids.shape[0], int(self.cfg.meta_hidden_size)), device=input_ids.device, dtype=torch.float32)
        return self.meta_encoder(input_ids, attention_mask)

    def _run_encoder_layers(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        start_layer: int,
        end_layer: int,
        soft_tok_keep_prob: torch.Tensor | None = None,
        capture_after_layer: int | None = None,
        collect_hidden: dict[int, torch.Tensor] | None = None,
        collect_indices: set[int] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        ext_mask = (1.0 - (attention_mask > 0).float()[:, None, None, :]) * (-1e4)
        if soft_tok_keep_prob is not None:
            # Differentiable key attention damping proportional to log(keep_prob)
            ext_mask = ext_mask + torch.log(soft_tok_keep_prob.float().clamp(min=1e-4))[:, None, None, :]
        cur = h
        captured: torch.Tensor | None = None
        for idx in range(start_layer, end_layer):
            layer_out = self.encoder.encoder.layer[idx](cur, attention_mask=ext_mask)
            cur = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            if collect_hidden is not None and (collect_indices is None or idx in collect_indices):
                collect_hidden[idx] = cur
            if capture_after_layer is not None and (idx + 1) == int(capture_after_layer):
                captured = cur
        if capture_after_layer is not None:
            return cur, captured
        return cur

    def forward_early(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run embeddings + layers `[0 .. split_layer-1]` + `EarlyZoneGate`."""
        h = self.encoder.embeddings(input_ids=input_ids)
        h_early = self._run_encoder_layers(h, attention_mask, start_layer=0, end_layer=self.split_layer)
        if self.early_zone_gate is None:
            N_win, L, D = h_early.shape
            attn_f = (attention_mask > 0).float()
            ones = torch.ones((N_win, L), device=h_early.device, dtype=torch.float32)
            zeros_d = torch.zeros((N_win, D), device=h_early.device, dtype=torch.float32)
            zeros_1 = torch.zeros((N_win, 1), device=h_early.device, dtype=torch.float32)
            t_f = ((is_title_mask > 0) & (attention_mask > 0)).float().unsqueeze(-1)
            b_f = ((is_body_mask > 0) & (attention_mask > 0)).float().unsqueeze(-1)
            return {
                'h_early': h_early,
                'tok_keep_prob': ones,
                'sent_gate_logits': torch.ones((N_win, self.cfg.max_sents_per_window), device=h_early.device, dtype=torch.float32) * 4.0,
                'sent_valid_mask': torch.zeros((N_win, self.cfg.max_sents_per_window), device=h_early.device, dtype=torch.float32),
                'pruned_noise_sum': zeros_d,
                'pruned_tok_count': zeros_1,
                'total_body_tok_count': (b_f.sum(dim=1) + 0.0 * attn_f[:, :1]),
                'early_body_sum': (h_early.float() * b_f).sum(dim=1),
                'early_title_sum': (h_early.float() * t_f).sum(dim=1),
            }
        gate_out = self.early_zone_gate(h_early, attention_mask, is_title_mask, is_body_mask, sentence_ids)
        gate_out['h_early'] = h_early
        return gate_out

    def _masked_doc_pool(self, hf: torch.Tensor, attn_b: torch.Tensor, weights: torch.Tensor, doc_oh: torch.Tensor) -> torch.Tensor:
        w = (weights.float() * attn_b.float()).clamp(min=0.0)
        w_sum_win = torch.matmul(w.unsqueeze(1), hf).squeeze(1)  # [N_win, D]
        w_cnt_win = w.sum(dim=1, keepdim=True)  # [N_win, 1]
        a_sum_win = torch.matmul(attn_b.float().unsqueeze(1), hf).squeeze(1)
        a_cnt_win = attn_b.float().sum(dim=1, keepdim=True)

        w_sum_doc = torch.matmul(doc_oh.t(), w_sum_win)
        w_cnt_doc = torch.matmul(doc_oh.t(), w_cnt_win)
        a_sum_doc = torch.matmul(doc_oh.t(), a_sum_win)
        a_cnt_doc = torch.matmul(doc_oh.t(), a_cnt_win).clamp(min=1.0)

        use_fb = (w_cnt_doc < 1e-3).float()
        vec = (1.0 - use_fb) * (w_sum_doc / w_cnt_doc.clamp(min=1e-3)) + use_fb * (a_sum_doc / a_cnt_doc)
        return F.normalize(vec, p=2, dim=-1, eps=1e-6)

    def forward_deep_and_heads(
        self,
        h_early_kept: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        doc_ids: torch.Tensor,
        win_pos_ids: torch.Tensor,
        has_title: torch.Tensor,
        *,
        v_co: torch.Tensor | None = None,
        v_ind_raw: torch.Tensor | None = None,
        has_co: torch.Tensor | None = None,
        has_ind_raw: torch.Tensor | None = None,
        pruned_noise_sum: torch.Tensor | None = None,
        pruned_tok_count: torch.Tensor | None = None,
        total_body_tok_count: torch.Tensor | None = None,
        early_body_sum: torch.Tensor | None = None,
        early_title_sum: torch.Tensor | None = None,
        soft_tok_keep_prob: torch.Tensor | None = None,
        freeze_backbone_no_grad: bool = False,
        collect_layer_indices: tuple[int, ...] | None = None,
        early_layer_hidden: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run deep layers `[split_layer .. L-1]` + CrossChunk + all Multi-Task Heads."""
        B = has_title.shape[0]
        N_win, L_k, D = h_early_kept.shape
        doc_oh = _doc_onehot(doc_ids, B)  # [N_win, B]

        span_skip_l = self.cfg.span_skip_layer
        h_mid: torch.Tensor | None = None
        layer_hidden: dict[int, torch.Tensor] | None = dict(early_layer_hidden or {}) if collect_layer_indices else None
        collect_idx_set = set(int(i) for i in collect_layer_indices) if collect_layer_indices else None
        with torch.set_grad_enabled(torch.is_grad_enabled() and not freeze_backbone_no_grad):
            if span_skip_l is not None and self.split_layer < int(span_skip_l) < self.num_layers:
                h_local, h_mid = self._run_encoder_layers(
                    h_early_kept,
                    attention_mask,
                    start_layer=self.split_layer,
                    end_layer=self.num_layers,
                    soft_tok_keep_prob=soft_tok_keep_prob,
                    capture_after_layer=int(span_skip_l),
                    collect_hidden=layer_hidden,
                    collect_indices=collect_idx_set,
                )
            else:
                if span_skip_l is not None and int(span_skip_l) == self.split_layer:
                    h_mid = h_early_kept
                h_local = self._run_encoder_layers(
                    h_early_kept,
                    attention_mask,
                    start_layer=self.split_layer,
                    end_layer=self.num_layers,
                    soft_tok_keep_prob=soft_tok_keep_prob,
                    collect_hidden=layer_hidden,
                    collect_indices=collect_idx_set,
                )
            h_fused = self.cross_chunk(h_local, attention_mask, doc_ids, win_pos_ids)
            zone_logits = self.zone_head(h_fused)

            l2_logits, l1_logits, cos_l2, z_doc = self.role_head(
                h_fused, attention_mask, is_title_mask, doc_ids, has_title, zone_logits,
            )

            hf = h_fused.float()
            attn_b = attention_mask > 0
            ht_b = has_title.float().view(B, 1)
            zp = torch.softmax(zone_logits.float(), dim=-1)

            v_all = self._masked_doc_pool(hf, attn_b, torch.ones_like(zp[..., 0]), doc_oh)
            v_noise = self._masked_doc_pool(hf, attn_b, zp[..., 0], doc_oh)
            v_req = self._masked_doc_pool(hf, attn_b, zp[..., 2] + 0.35 * zp[..., 4], doc_oh)
            v_duties = self._masked_doc_pool(hf, attn_b, zp[..., 3] + 0.25 * zp[..., 2], doc_oh)
            v_body_clean = self._masked_doc_pool(hf, attn_b, 1.0 - zp[..., 0] - zp[..., 1], doc_oh)

            t_mask = ((is_title_mask > 0) & attn_b).float()
            t_win_sum = torch.matmul(t_mask.unsqueeze(1), hf).squeeze(1)
            t_win_cnt = t_mask.sum(dim=1, keepdim=True)
            v_title = F.normalize(
                torch.matmul(doc_oh.t(), t_win_sum) / torch.matmul(doc_oh.t(), t_win_cnt).clamp(min=1.0),
                p=2,
                dim=-1,
                eps=1e-6,
            ) * ht_b

            non_noise_w = (1.0 - zp[..., 0]).clamp(0.0, 1.0)
            clean_w = (1.0 - zp[..., 0] - zp[..., 1]).clamp(0.0, 1.0)
            pools = self.shared_mq_pool(hf, attention_mask, doc_oh, (None, non_noise_w, non_noise_w, clean_w, clean_w))

            v_zrole = self.role_to_t1(z_doc)
            v_all_p = F.normalize(self.view_proj(v_all), p=2, dim=-1, eps=1e-6)
            v_noise_p = F.normalize(self.view_proj(v_noise), p=2, dim=-1, eps=1e-6)
            v_req_p = F.normalize(self.view_proj(v_req), p=2, dim=-1, eps=1e-6)
            v_duties_p = F.normalize(self.view_proj(v_duties), p=2, dim=-1, eps=1e-6)
            v_title_p = F.normalize(self.view_proj(v_title), p=2, dim=-1, eps=1e-6) * ht_b
            v_body_clean_p = F.normalize(self.view_proj(v_body_clean), p=2, dim=-1, eps=1e-6)

            if self.use_company_meta:
                hc = torch.zeros((B, 1), device=z_doc.device, dtype=torch.float32) if has_co is None else has_co.float().view(B, 1)
                hi = torch.zeros((B, 1), device=z_doc.device, dtype=torch.float32) if has_ind_raw is None else has_ind_raw.float().view(B, 1)
                vc_proj = (
                    F.normalize(self.meta_proj(v_co.float()), p=2, dim=-1, eps=1e-6)
                    if v_co is not None else torch.zeros((B, self.v_dim), device=z_doc.device, dtype=torch.float32)
                )
                vi_proj = (
                    F.normalize(self.meta_proj(v_ind_raw.float()), p=2, dim=-1, eps=1e-6)
                    if v_ind_raw is not None else torch.zeros((B, self.v_dim), device=z_doc.device, dtype=torch.float32)
                )
                miss_c = F.normalize(self.missing_co_emb.float(), p=2, dim=-1, eps=1e-6).expand(B, -1)
                miss_i = F.normalize(self.missing_ind_raw_emb.float(), p=2, dim=-1, eps=1e-6).expand(B, -1)
                vc_feat = hc * vc_proj + (1.0 - hc) * miss_c
                vi_feat = hi * vi_proj + (1.0 - hi) * miss_i
                flag_emb = self.meta_flag_mlp(torch.cat([hc, hi], dim=-1))
                ind_logits = self.industry_head(
                    torch.cat([v_zrole, pools['ind'], v_noise_p, v_all_p, vc_feat, vi_feat, flag_emb], dim=-1),
                )
            else:
                ind_logits = self.industry_head(torch.cat([v_zrole, pools['ind'], v_noise_p, v_all_p], dim=-1))

            # Pruned-noise residual bypass to Industry (preserves company-intro signals when pruned)
            if self.enable_early_gate and pruned_noise_sum is not None and pruned_tok_count is not None:
                doc_p_sum = torch.matmul(doc_oh.t(), pruned_noise_sum.float())
                doc_p_cnt = torch.matmul(doc_oh.t(), pruned_tok_count.float())
                tot_cnt = (
                    torch.matmul(doc_oh.t(), total_body_tok_count.float())
                    if total_body_tok_count is not None
                    else torch.matmul(doc_oh.t(), ((is_body_mask > 0) & attn_b).float().sum(dim=1, keepdim=True))
                ).clamp(min=1.0)
                p_frac = (doc_p_cnt / tot_cnt).clamp(0.0, 1.0)
                v_pruned_p = F.normalize(
                    self.early_pruned_noise_proj(doc_p_sum / doc_p_cnt.clamp(min=1.0)),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                ) * (doc_p_cnt > 1e-4).float()
                ind_logits = ind_logits + self.pruned_ind_bypass(torch.cat([v_pruned_p, p_frac], dim=-1))

            sen_h = self.seniority_trunk(torch.cat([v_title_p, pools['sen'], v_req_p, v_zrole], dim=-1))
            sen_has_logit = self.seniority_has_gate(sen_h).squeeze(-1)
            sen_cls_logits = self.seniority_cls_head(sen_h)
            sen_coral_logits = self.seniority_coral_w(sen_h) + self.seniority_coral_bias.unsqueeze(0)
            mgr_logits = self.manager_head(torch.cat([v_title_p, pools['mgr'], v_duties_p, v_zrole], dim=-1))
            ai_logits = self.ai_head(torch.cat([pools['ai'], v_req_p, v_duties_p, v_title_p], dim=-1))

            if self.use_cross_cond:
                cond_vec = torch.cat([
                    torch.softmax(ind_logits, dim=-1),
                    torch.softmax(sen_cls_logits, dim=-1),
                    torch.sigmoid(sen_has_logit).unsqueeze(-1),
                    torch.softmax(mgr_logits, dim=-1),
                ], dim=-1)
                z_delta = self.role_cond_net(cond_vec)
                z_role_out = F.normalize(z_doc + torch.tanh(self.role_cond_gate.float()) * z_delta, p=2, dim=-1, eps=1e-6)
                w_l2_n = F.normalize(self.role_head.w_l2.float(), p=2, dim=-1)
                w_l1_n = F.normalize(self.role_head.w_l1.float(), p=2, dim=-1)
                w_oot_n = F.normalize(self.role_head.w_oot.float(), p=2, dim=-1)
                cos_l2 = torch.matmul(z_role_out, w_l2_n.t())
                cos_l1 = torch.matmul(z_role_out, w_l1_n.t())
                cos_oot_max = torch.matmul(z_role_out, w_oot_n.t()).max(dim=-1, keepdim=True).values
                l2_logits = self.role_head.log_scale_l2.float().exp().clamp(max=64.0) * torch.cat([cos_l2, cos_oot_max], dim=-1)
                l1_logits = self.role_head.log_scale_l1.float().exp().clamp(max=64.0) * torch.cat([cos_l1, cos_oot_max], dim=-1)
            else:
                z_role_out = z_doc
                w_l2_n = F.normalize(self.role_head.w_l2.float(), p=2, dim=-1)

            sec_in = torch.cat([z_role_out, v_body_clean_p, pools['sec']], dim=-1)
            z_sec = F.normalize(z_role_out + self.sec_proj(sec_in), p=2, dim=-1, eps=1e-6)
            sec_cos_all = torch.matmul(z_sec, w_l2_n.t())
            sec_l2_logits = self.sec_scale.float().exp().clamp(max=48.0) * sec_cos_all

            p_l2_det = torch.softmax(l2_logits[:, :self.num_l2].detach().float(), dim=-1)
            l2_ent = -(p_l2_det * torch.log(p_l2_det.clamp(min=1e-7))).sum(dim=-1, keepdim=True) / math.log(float(max(2, self.num_l2)))
            top2_cos = torch.topk(cos_l2.detach().float(), k=min(2, self.num_l2), dim=-1).values
            l2_margin = (top2_cos[:, 0:1] - top2_cos[:, 1:2]) if self.num_l2 >= 2 else torch.zeros_like(l2_ent)
            pred_p = cos_l2.detach().argmax(dim=-1)
            sec_cos_masked = sec_cos_all.scatter(1, pred_p.unsqueeze(1), -1.0)
            max_sec_cos = sec_cos_masked.max(dim=-1, keepdim=True).values
            div_doc_sec = 1.0 - (z_role_out.detach() * z_sec).sum(dim=-1, keepdim=True)
            hyb_scalars = torch.cat([l2_ent, l2_margin, max_sec_cos, div_doc_sec], dim=-1)
            hybrid_logit = self.hybrid_gate(torch.cat([self.role_to_t1(z_role_out), pools['sec'], self.hybrid_scalar_mlp(hyb_scalars)], dim=-1)).squeeze(-1)

            if self.enable_quality_flag:
                b_mask = ((is_body_mask > 0) & attn_b).float()
                t_win_sum = torch.matmul(t_mask.unsqueeze(1), hf).squeeze(1)
                b_win_sum = torch.matmul(b_mask.unsqueeze(1), hf).squeeze(1)
                t_den_doc = torch.matmul(doc_oh.t(), t_win_cnt).clamp(min=1.0)
                b_cnt_win = b_mask.sum(dim=1, keepdim=True)
                b_den_doc = torch.matmul(doc_oh.t(), b_cnt_win).clamp(min=1.0)
                v_t = torch.matmul(doc_oh.t(), t_win_sum) / t_den_doc
                v_b = torch.matmul(doc_oh.t(), b_win_sum) / b_den_doc
                cos_tb = F.cosine_similarity(v_t, v_b, dim=-1, eps=1e-6).unsqueeze(-1) * ht_b
                n_t_log = torch.log1p(torch.matmul(doc_oh.t(), t_win_cnt)) / 4.0
                n_b_log = torch.log1p(torch.matmul(doc_oh.t(), b_cnt_win)) / 6.0
                zp_det = zp.detach()
                duty_req_frac = torch.matmul(doc_oh.t(), ((zp_det[..., 2] + zp_det[..., 3]) * b_mask).sum(dim=1, keepdim=True)) / b_den_doc
                noise_frac = torch.matmul(doc_oh.t(), ((zp_det[..., 0] + zp_det[..., 1]) * b_mask).sum(dim=1, keepdim=True)) / b_den_doc
                if self.cfg.qf_duty_cos_features:
                    cos_t_duties = F.cosine_similarity(v_t, v_duties, dim=-1, eps=1e-6).unsqueeze(-1) * ht_b
                    cos_t_req = F.cosine_similarity(v_t, v_req, dim=-1, eps=1e-6).unsqueeze(-1) * ht_b
                    scalars = torch.cat([cos_tb, ht_b, n_b_log, n_t_log, duty_req_frac, noise_frac, cos_t_duties, cos_t_req], dim=-1)
                else:
                    scalars = torch.cat([cos_tb, ht_b, n_b_log, n_t_log, duty_req_frac, noise_frac], dim=-1)
                u_t = self.qf_proj(F.normalize(v_t, p=2, dim=-1, eps=1e-6) * ht_b)
                u_b = self.qf_proj(F.normalize(v_b, p=2, dim=-1, eps=1e-6))
                qf_logits = self.quality_flag_head(torch.cat([u_t, u_b, u_t * u_b, (u_t - u_b).abs(), self.qf_scalar_mlp(scalars)], dim=-1)) + self.qf_scalar_skip(scalars)
                if self.enable_early_gate and pruned_tok_count is not None and early_body_sum is not None and early_title_sum is not None:
                    doc_p_cnt = torch.matmul(doc_oh.t(), pruned_tok_count.float())
                    tot_cnt = (
                        torch.matmul(doc_oh.t(), total_body_tok_count.float())
                        if total_body_tok_count is not None
                        else b_den_doc
                    ).clamp(min=1.0)
                    p_frac = (doc_p_cnt / tot_cnt).clamp(0.0, 1.0)
                    vt_e = torch.matmul(doc_oh.t(), early_title_sum.float()) / t_den_doc
                    vb_e = torch.matmul(doc_oh.t(), early_body_sum.float()) / tot_cnt
                    cos_tb_e = F.cosine_similarity(vt_e, vb_e, dim=-1, eps=1e-6).unsqueeze(-1) * ht_b
                    n_b_full_log = torch.log1p(tot_cnt) / 6.0
                    qf_logits = qf_logits + self.qf_early_skip(torch.cat([p_frac, cos_tb_e, n_b_full_log], dim=-1))
            else:
                qf_logits = torch.zeros((B, len(QUALITY_FLAG_LABELS)), device=z_doc.device, dtype=torch.float32)

        # Span proposal branch on refined token features (native 2D [N_win, L_k, D])
        if self.use_cross_cond and self.span_refiner is not None:
            z_win = torch.matmul(doc_oh, z_role_out.detach())  # [N_win, role_dim]
            z_exp = z_win.unsqueeze(1).expand(-1, L_k, -1)
            h_span = hf + self.span_refiner(hf, z_exp, attention_mask, h_mid=h_mid)
            span_zone_logits = self.span_zone_head(h_span) if self.span_zone_head is not None else zone_logits
        elif self.use_cross_cond:
            z_win = torch.matmul(doc_oh, z_role_out.detach())  # [N_win, role_dim]
            z_exp = z_win.unsqueeze(1).expand(-1, L_k, -1)
            h_span = hf + torch.tanh(self.span_ctx_gate.float()) * self.span_ctx_refine(torch.cat([hf, z_exp], dim=-1))
            span_zone_logits = zone_logits
        else:
            h_span = hf
            span_zone_logits = zone_logits

        attn_flat = attn_b.long()
        body_flat = ((is_body_mask > 0) & attn_b).long()
        banded_scores, bio_logits, valid_band = self.span_head.forward_proposal(
            h_span, attn_flat, body_flat, span_zone_logits.float(),
        )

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
            'quality_flag_logits': qf_logits,
            'sec_l2_logits': sec_l2_logits,
            'hybrid_logit': hybrid_logit,
            'zone_logits': span_zone_logits,
            'bio_logits': bio_logits,
            'h_fused': hf,
            'h_out': h_span,
            'banded_span_scores': banded_scores,
            'valid_band': valid_band,
        }
        if layer_hidden is not None:
            res['layer_hidden_states'] = layer_hidden
        return res

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        win_pos_ids: torch.Tensor,
        has_title: torch.Tensor,
        *,
        co_input_ids: torch.Tensor | None = None,
        co_attention_mask: torch.Tensor | None = None,
        ind_input_ids: torch.Tensor | None = None,
        ind_attention_mask: torch.Tensor | None = None,
        has_co: torch.Tensor | None = None,
        has_ind_raw: torch.Tensor | None = None,
        v_co: torch.Tensor | None = None,
        v_ind_raw: torch.Tensor | None = None,
        prune_mode: str = 'soft',
        threshold: float | None = None,
        min_keep_ratio: float | None = None,
        freeze_backbone_no_grad: bool = False,
        collect_layer_indices: tuple[int, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full E2E V11 forward pass supporting `prune_mode in ('none', 'soft', 'ste', 'hard_compact')`."""
        grad_enc = torch.is_grad_enabled() and not freeze_backbone_no_grad
        if self.use_company_meta:
            with torch.set_grad_enabled(grad_enc):
                if v_co is None and co_input_ids is not None and co_attention_mask is not None:
                    v_co = self.encode_meta(co_input_ids, co_attention_mask)
                if v_ind_raw is None and ind_input_ids is not None and ind_attention_mask is not None:
                    v_ind_raw = self.encode_meta(ind_input_ids, ind_attention_mask)

        if not self.enable_early_gate or prune_mode == 'none':
            early_hidden: dict[int, torch.Tensor] | None = {} if collect_layer_indices else None
            collect_idx_set = set(int(i) for i in collect_layer_indices) if collect_layer_indices else None
            with torch.set_grad_enabled(grad_enc):
                h0 = self.encoder.embeddings(input_ids=input_ids)
                h_early = self._run_encoder_layers(
                    h0,
                    attention_mask,
                    start_layer=0,
                    end_layer=self.split_layer,
                    collect_hidden=early_hidden,
                    collect_indices=collect_idx_set,
                )
            out = self.forward_deep_and_heads(
                h_early,
                attention_mask,
                is_title_mask,
                is_body_mask,
                doc_ids,
                win_pos_ids,
                has_title,
                v_co=v_co,
                v_ind_raw=v_ind_raw,
                has_co=has_co,
                has_ind_raw=has_ind_raw,
                freeze_backbone_no_grad=freeze_backbone_no_grad,
                collect_layer_indices=collect_layer_indices,
                early_layer_hidden=early_hidden,
            )
            if self.use_company_meta:
                if v_co is not None:
                    out['v_co'] = v_co
                if v_ind_raw is not None:
                    out['v_ind_raw'] = v_ind_raw
            return out

        with torch.set_grad_enabled(grad_enc):
            early = self.forward_early(input_ids, attention_mask, is_title_mask, is_body_mask, sentence_ids)
        tok_keep = early['tok_keep_prob']
        thr = self.cfg.early_gate_threshold if threshold is None else float(threshold)
        mkr = self.cfg.early_gate_min_keep_ratio if min_keep_ratio is None else float(min_keep_ratio)

        if prune_mode == 'hard_compact':
            comp = compact_kept_tokens(
                early['h_early'],
                attention_mask,
                is_title_mask,
                is_body_mask,
                tok_keep,
                threshold=thr,
                min_keep_ratio=mkr,
            )
            out = self.forward_deep_and_heads(
                comp['h_kept'],
                comp['kept_attn'],
                comp['kept_title'],
                comp['kept_body'],
                doc_ids,
                win_pos_ids,
                has_title,
                v_co=v_co,
                v_ind_raw=v_ind_raw,
                has_co=has_co,
                has_ind_raw=has_ind_raw,
                pruned_noise_sum=early['pruned_noise_sum'],
                pruned_tok_count=early['pruned_tok_count'],
                total_body_tok_count=early['total_body_tok_count'],
                early_body_sum=early['early_body_sum'],
                early_title_sum=early['early_title_sum'],
                freeze_backbone_no_grad=freeze_backbone_no_grad,
            )
            out['kept_indices'] = comp['kept_indices']
            out['token_keep_rate'] = torch.tensor(comp['token_keep_rate'], dtype=torch.float32)
        else:
            if prune_mode == 'ste':
                hard = (tok_keep >= thr).float()
                soft_w = (hard - tok_keep).detach() + tok_keep
            else:
                soft_w = tok_keep
            out = self.forward_deep_and_heads(
                early['h_early'],
                attention_mask,
                is_title_mask,
                is_body_mask,
                doc_ids,
                win_pos_ids,
                has_title,
                v_co=v_co,
                v_ind_raw=v_ind_raw,
                has_co=has_co,
                has_ind_raw=has_ind_raw,
                pruned_noise_sum=early['pruned_noise_sum'],
                pruned_tok_count=early['pruned_tok_count'],
                total_body_tok_count=early['total_body_tok_count'],
                early_body_sum=early['early_body_sum'],
                early_title_sum=early['early_title_sum'],
                soft_tok_keep_prob=soft_w,
                freeze_backbone_no_grad=freeze_backbone_no_grad,
            )

        out['sent_gate_logits'] = early['sent_gate_logits']
        out['sent_keep_probs'] = early['sent_keep_probs']
        out['sent_valid_mask'] = early['sent_valid_mask']
        out['tok_keep_prob'] = tok_keep
        if self.use_company_meta:
            if v_co is not None:
                out['v_co'] = v_co
            if v_ind_raw is not None:
                out['v_ind_raw'] = v_ind_raw
        return out


def init_meta_embeddings_from_backbone_svd(
    student: 'XDataUnifiedModelV11Fast',
    *,
    pad_token_id: int = 1,
    target_std: float | None = None,
) -> dict[str, float]:
    """Initialize `LightweightMetaEncoder` word embeddings via truncated PCA/SVD of the pretrained backbone embeddings."""
    if student.meta_encoder is None:
        return {}
    src_w = student.encoder.embeddings.word_embeddings.weight.detach().float()
    dst_emb = student.meta_encoder.encoder.embeddings.word_embeddings.weight
    if src_w.shape[0] != dst_emb.shape[0]:
        return {}
    meta_dim = int(dst_emb.shape[1])
    src_dim = int(src_w.shape[1])
    if meta_dim > src_dim:
        return {}
    with torch.no_grad():
        mean_vec = src_w.mean(dim=0, keepdim=True)
        centered = src_w - mean_vec
        # Deterministic low-rank PCA/SVD on CPU float32
        work = centered.cpu()
        orig_std = float(dst_emb.detach().float().std().item())
        if meta_dim == src_dim:
            proj = work
            var_explained = 1.0
        else:
            q = min(meta_dim, min(work.shape[0], work.shape[1]))
            _, s_vals, v_mat = torch.pca_lowrank(work, q=q, center=False, niter=4)
            proj = torch.matmul(work, v_mat[:, :meta_dim])
            total_var = float((work ** 2).sum().item())
            kept_var = float((s_vals[:meta_dim] ** 2).sum().item())
            var_explained = kept_var / max(1e-12, total_var)
        cur_std = float(proj.std().item())
        scale_to = float(target_std) if target_std is not None else max(0.02, min(0.05, orig_std if orig_std > 1e-4 else 0.02))
        if cur_std > 1e-8:
            proj = proj * (scale_to / cur_std)
        if 0 <= int(pad_token_id) < proj.shape[0]:
            proj[int(pad_token_id)].zero_()
        dst_emb.copy_(proj.to(device=dst_emb.device, dtype=dst_emb.dtype))
    return {
        'meta_svd_var_explained': round(float(var_explained), 4),
        'meta_svd_std': round(float(dst_emb.detach().float().std().item()), 5),
    }


__all__ = [
    'EarlyZoneGate',
    'HybridSpanRefinerV11',
    'LightweightMetaEncoder',
    'MetaEmbeddingCache',
    'OutlierClippedQATLinear',
    'PerTaskMultiQueryAttnPool',
    'RotaryCrossChunkFusionV11',
    'SharedMultiQueryAttnPool',
    'V11ModelConfig',
    'XDataUnifiedModelV11Fast',
    'ZoneGatedRoleHeadV11',
    'attach_v11_ffn_qat',
    'compact_kept_tokens',
    'compute_speculative_gate_loss',
    'compute_v11_distillation_loss',
    'fold_v11_qat_for_export',
    'init_meta_embeddings_from_backbone_svd',
    'init_v11_student_from_teacher',
    'set_v11_qat_mode',
]
