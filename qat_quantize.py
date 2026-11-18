"""MPS-native Range-Controlled QAT and lossless ARM64 qnnpack Static INT8 conversion."""
from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import XDataMacUnifiedModel


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


class MPSRangeQATLinear(nn.Module):
    """Metal/MPS-compatible FakeQuant Linear with P99.95 activation range bounds & per-channel INT8 weights."""

    def __init__(self, linear: nn.Linear, percentile: float = 0.9995, ema: float = 0.05):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().float().clone())
        self.bias = nn.Parameter(linear.bias.detach().float().clone()) if linear.bias is not None else None
        self.percentile = float(percentile)
        self.ema = float(ema)
        self.calibrating = False
        self.qat_enabled = False

        self.register_buffer('in_min', torch.tensor(-2.0))
        self.register_buffer('in_max', torch.tensor(2.0))
        self.register_buffer('out_min', torch.tensor(-2.0))
        self.register_buffer('out_max', torch.tensor(2.0))
        self.register_buffer('num_calib', torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _observe(self, x: torch.Tensor, out: torch.Tensor):
        xf = x.detach().float().reshape(-1)
        of = out.detach().float().reshape(-1)
        # torch.quantile has a 2^24 element limit on MPS; subsample safely if large
        if xf.numel() > 200_000:
            xf = xf[::max(1, xf.numel() // 200_000)]
        if of.numel() > 200_000:
            of = of[::max(1, of.numel() // 200_000)]

        q_lo = 1.0 - self.percentile
        q_hi = self.percentile
        in_lo = torch.minimum(torch.quantile(xf, q_lo), torch.zeros((), device=xf.device))
        in_hi = torch.maximum(torch.quantile(xf, q_hi), torch.tensor(1e-5, device=xf.device))
        out_lo = torch.minimum(torch.quantile(of, q_lo), torch.zeros((), device=of.device))
        out_hi = torch.maximum(torch.quantile(of, q_hi), torch.tensor(1e-5, device=of.device))

        if int(self.num_calib.item()) == 0:
            self.in_min.copy_(in_lo); self.in_max.copy_(in_hi)
            self.out_min.copy_(out_lo); self.out_max.copy_(out_hi)
        else:
            self.in_min.lerp_(in_lo, self.ema); self.in_max.lerp_(in_hi, self.ema)
            self.out_min.lerp_(out_lo, self.ema); self.out_max.lerp_(out_hi, self.ema)
        self.num_calib += 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibrating:
            out = F.linear(x, self.weight, self.bias)
            self._observe(x, out)
            return out
        if not self.qat_enabled:
            return F.linear(x, self.weight, self.bias)

        orig_dtype = x.dtype
        xf = x.float()
        in_s = ((self.in_max - self.in_min) / 255.0).clamp(min=1e-7)
        in_zp = (-self.in_min / in_s).round().clamp(0.0, 255.0)
        x_dq = (_ste_round(xf / in_s + in_zp).clamp(0.0, 255.0) - in_zp) * in_s

        wf = self.weight.float()
        w_s = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-7) / 127.0)
        w_dq = _ste_round(wf / w_s).clamp(-127.0, 127.0) * w_s

        bf = self.bias.float() if self.bias is not None else None
        out = F.linear(x_dq, w_dq, bf)

        # FakeQuantize output activation with calibrated output scale so QAT matches Static INT8 exactly
        out_s = ((self.out_max - self.out_min) / 255.0).clamp(min=1e-7)
        out_zp = (-self.out_min / out_s).round().clamp(0.0, 255.0)
        out_dq = (_ste_round(out / out_s + out_zp).clamp(0.0, 255.0) - out_zp) * out_s
        return out_dq.to(orig_dtype)


class StaticQnnpackLinear(nn.Module):
    """True ARM64 qnnpack Static INT8 Linear storing quantized int8 weights & calibrated qparams."""

    def __init__(self, in_features: int, out_features: int, in_scale: float, in_zp: int, out_scale: float, out_zp: int, has_bias: bool = True):
        super().__init__()
        torch.backends.quantized.engine = 'qnnpack'
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_scale = float(in_scale)
        self.in_zp = int(in_zp)
        self.qlin = nn.quantized.Linear(in_features, out_features)
        self.qlin.scale = float(out_scale)
        self.qlin.zero_point = int(out_zp)
        if not has_bias:
            self.qlin.set_weight_bias(self.qlin.weight(), None)

    @classmethod
    def from_qat(cls, qat_lin: MPSRangeQATLinear) -> StaticQnnpackLinear:
        torch.backends.quantized.engine = 'qnnpack'
        cpu_m = qat_lin.detach().cpu().float() if hasattr(qat_lin, 'detach') else qat_lin.cpu().float()
        in_s = float(((cpu_m.in_max - cpu_m.in_min) / 255.0).clamp(min=1e-7).item())
        in_z = int((-cpu_m.in_min.item() / in_s))
        in_z = max(0, min(255, round(in_z)))
        out_s = float(((cpu_m.out_max - cpu_m.out_min) / 255.0).clamp(min=1e-7).item())
        out_z = int((-cpu_m.out_min.item() / out_s))
        out_z = max(0, min(255, round(out_z)))

        wf = cpu_m.weight.detach().float()
        w_s = (wf.abs().amax(dim=1).clamp(min=1e-7) / 127.0).to(torch.float64)
        w_z = torch.zeros(cpu_m.out_features, dtype=torch.int64)
        q_w = torch.quantize_per_channel(wf, w_s, w_z, axis=0, dtype=torch.qint8)
        bias = cpu_m.bias.detach().float() if cpu_m.bias is not None else None

        inst = cls(cpu_m.in_features, cpu_m.out_features, in_s, in_z, out_s, out_z, has_bias=bias is not None)
        inst.qlin.set_weight_bias(q_w, bias)
        inst.qlin.scale = out_s
        inst.qlin.zero_point = out_z
        return inst

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qx = torch.quantize_per_tensor(x.float(), self.in_scale, self.in_zp, torch.quint8)
        qy = self.qlin(qx)
        return qy.dequantize().to(x.dtype)


def _iter_encoder_linear_parents(model: XDataMacUnifiedModel):
    """Yield (parent_module, attr_name, linear_module) ONLY inside encoder transformer blocks."""
    for layer in model.encoder.encoder.layer:
        for parent, attr in (
            (layer.attention.self, 'query'),
            (layer.attention.self, 'key'),
            (layer.attention.self, 'value'),
            (layer.attention.output, 'dense'),
            (layer.intermediate, 'dense'),
            (layer.output, 'dense'),
        ):
            yield parent, attr, getattr(parent, attr)


def attach_mps_qat(model: XDataMacUnifiedModel, *, sigma_clip: float = 6.0, percentile: float = 0.9995) -> XDataMacUnifiedModel:
    """Clip weight outliers at +-sigma_clip and replace transformer block Linears with MPSRangeQATLinear."""
    qat_model = copy.deepcopy(model).cpu().float()
    replaced = 0
    with torch.no_grad():
        for parent, attr, lin in _iter_encoder_linear_parents(qat_model):
            std = lin.weight.std().clamp(min=1e-6)
            lin.weight.clamp_(-sigma_clip * std, sigma_clip * std)
            setattr(parent, attr, MPSRangeQATLinear(lin, percentile=percentile))
            replaced += 1
    print(f'[QAT] Wrapped {replaced} encoder Linear layers with MPSRangeQATLinear (embeddings, LayerNorm, task heads stay FP32)')
    return qat_model


def set_qat_mode(model: nn.Module, *, calibrating: bool, qat_enabled: bool):
    for mod in model.modules():
        if isinstance(mod, MPSRangeQATLinear):
            mod.calibrating = calibrating
            mod.qat_enabled = qat_enabled


def convert_qat_to_qnnpack_int8(qat_model: XDataMacUnifiedModel) -> XDataMacUnifiedModel:
    """Convert calibrated/QAT-tuned MPS model into real ARM64 qnnpack INT8 on CPU."""
    torch.backends.quantized.engine = 'qnnpack'
    int8_model = copy.deepcopy(qat_model).cpu().float()
    converted = 0
    for layer in int8_model.encoder.encoder.layer:
        for parent, attr in (
            (layer.attention.self, 'query'),
            (layer.attention.self, 'key'),
            (layer.attention.self, 'value'),
            (layer.attention.output, 'dense'),
            (layer.intermediate, 'dense'),
            (layer.output, 'dense'),
        ):
            mod = getattr(parent, attr)
            if isinstance(mod, MPSRangeQATLinear):
                setattr(parent, attr, StaticQnnpackLinear.from_qat(mod))
                converted += 1
    int8_model.encoder.embeddings.word_embeddings.qconfig = torch.ao.quantization.float_qparams_weight_only_qconfig
    int8_model.encoder.embeddings.word_embeddings = torch.ao.nn.quantized.Embedding.from_float(
        int8_model.encoder.embeddings.word_embeddings
    )
    int8_model.eval()
    print(f'[QAT->INT8] Converted {converted} encoder Linears + word_embeddings (uint8 per-row) to native ARM64 qnnpack')
    return int8_model


def extract_qnnpack_metadata(int8_model: XDataMacUnifiedModel) -> dict:
    meta = {'quantized_word_embeddings': True}
    for idx, layer in enumerate(int8_model.encoder.encoder.layer):
        for tag, parent, attr in (
            ('q', layer.attention.self, 'query'),
            ('k', layer.attention.self, 'key'),
            ('v', layer.attention.self, 'value'),
            ('attn_out', layer.attention.output, 'dense'),
            ('inter', layer.intermediate, 'dense'),
            ('ffn_out', layer.output, 'dense'),
        ):
            mod = getattr(parent, attr)
            if isinstance(mod, StaticQnnpackLinear):
                meta[f'L{idx}.{tag}'] = {
                    'in_features': mod.in_features,
                    'out_features': mod.out_features,
                    'in_scale': mod.in_scale,
                    'in_zp': mod.in_zp,
                    'out_scale': float(mod.qlin.scale),
                    'out_zp': int(mod.qlin.zero_point),
                    'has_bias': mod.qlin.bias() is not None,
                }
    return meta


def install_qnnpack_placeholders_from_metadata(model: XDataMacUnifiedModel, meta: dict) -> XDataMacUnifiedModel:
    torch.backends.quantized.engine = 'qnnpack'
    if meta.get('quantized_word_embeddings'):
        model.encoder.embeddings.word_embeddings.qconfig = torch.ao.quantization.float_qparams_weight_only_qconfig
        model.encoder.embeddings.word_embeddings = torch.ao.nn.quantized.Embedding.from_float(
            model.encoder.embeddings.word_embeddings
        )
    for idx, layer in enumerate(model.encoder.encoder.layer):
        for tag, parent, attr in (
            ('q', layer.attention.self, 'query'),
            ('k', layer.attention.self, 'key'),
            ('v', layer.attention.self, 'value'),
            ('attn_out', layer.attention.output, 'dense'),
            ('inter', layer.intermediate, 'dense'),
            ('ffn_out', layer.output, 'dense'),
        ):
            info = meta[f'L{idx}.{tag}']
            setattr(
                parent,
                attr,
                StaticQnnpackLinear(
                    info['in_features'],
                    info['out_features'],
                    info['in_scale'],
                    info['in_zp'],
                    info['out_scale'],
                    info['out_zp'],
                    has_bias=info['has_bias'],
                ),
            )
    return model
