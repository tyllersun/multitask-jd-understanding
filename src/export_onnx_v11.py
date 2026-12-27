"""Decoupled Split ONNX Export, Full-Encoder INT8 Quantization, and Runtime Runner for XData V11.

Fixes the V10.0 ONNX export bottleneck where `base.encoder` was traced 3x into one monolithic
graph with 228 unquantized FP32 encoder MatMuls:
  - Always exports standalone `xdata_v11_meta_encoder_{fp32,int8}.onnx` (2 layers, LRU-cached).
  - When `enable_early_gate=False`: exports `xdata_v11_main_{fp32,int8}.onnx` (1x encoder copy).
  - When `enable_early_gate=True`: exports TWO decoupled subgraphs:
      1) `xdata_v11_early_{fp32,int8}.onnx` (Embeddings + Layers 0..split_layer-1 + EarlyZoneGate)
      2) `xdata_v11_deep_{fp32,int8}.onnx` (Layers split_layer..L-1 + CrossChunk + All Heads)
  - Supports full-encoder INT8 dynamic quantization (including FFN `output.dense` when
    OutlierClippedQAT was trained) + per-row INT8 `word_embeddings` compression.
  - Verifies 0 duplicate encoder copies (`inspect_onnx_encoder_stats`).
"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

from export_onnx import QuantizedWordEmbedding
from export_onnx_v97 import _HEAD_NODE_KEYWORDS, _convert_gemm_to_matmul_safe
from model_v11_fast import (
    MetaEmbeddingCache,
    XDataUnifiedModelV11Fast,
    fold_v11_qat_for_export,
)

V11_EXTRA_HEAD_KEYWORDS = _HEAD_NODE_KEYWORDS + (
    'cross_chunk',
    'shared_mq_pool',
    'early_zone_gate',
    'early_pruned_noise_proj',
    'pruned_ind_bypass',
    'qf_early_skip',
    'span_refiner',
    'span_zone_head',
)

CANONICAL_OUTPUT_NAMES_V11 = [
    'role_l2_logits',
    'role_l1_logits',
    'sec_l2_logits',
    'hybrid_logit',
    'industry_logits',
    'seniority_has_logit',
    'seniority_cls_logits',
    'seniority_coral_logits',
    'manager_logits',
    'ai_logits',
    'quality_flag_logits',
    'zone_logits',
    'bio_logits',
    'banded_span_scores',
    'hidden_states',
    'z_doc',
]


def _pack_16_outputs(out: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    return (
        out['l2_logits'],
        out['l1_logits'],
        out['sec_l2_logits'],
        out['hybrid_logit'],
        out['industry_logits'],
        out['seniority_has_logit'],
        out['seniority_cls_logits'],
        out['seniority_coral_logits'],
        out['manager_logits'],
        out['ai_logits'],
        out['quality_flag_logits'],
        out['zone_logits'],
        out['bio_logits'],
        out['banded_span_scores'],
        out['h_out'],
        out['z_doc'],
    )


class _OnnxMetaWrapperV11(nn.Module):
    def __init__(self, meta_encoder: nn.Module, *, quantize_word_embeddings: bool = True):
        super().__init__()
        self.meta_encoder = copy.deepcopy(meta_encoder).cpu().eval()
        if quantize_word_embeddings and hasattr(self.meta_encoder, 'encoder'):
            self.meta_encoder.encoder.embeddings.word_embeddings = QuantizedWordEmbedding(
                self.meta_encoder.encoder.embeddings.word_embeddings,
            )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.meta_encoder(input_ids, attention_mask)


class _OnnxMainWrapperV11(nn.Module):
    def __init__(self, base: XDataUnifiedModelV11Fast, *, quantize_word_embeddings: bool = True):
        super().__init__()
        self.base = base
        if quantize_word_embeddings:
            self.base.encoder.embeddings.word_embeddings = QuantizedWordEmbedding(
                self.base.encoder.embeddings.word_embeddings,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        doc_ids: torch.Tensor,
        win_pos_ids: torch.Tensor,
        has_title: torch.Tensor,
        v_co: torch.Tensor,
        v_ind_raw: torch.Tensor,
        has_co: torch.Tensor,
        has_ind_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        h0 = self.base.encoder.embeddings(input_ids=input_ids)
        h_early = self.base._run_encoder_layers(h0, attention_mask, start_layer=0, end_layer=self.base.split_layer)
        out = self.base.forward_deep_and_heads(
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
        )
        return _pack_16_outputs(out)


class _OnnxEarlyWrapperV11(nn.Module):
    def __init__(self, base: XDataUnifiedModelV11Fast, *, quantize_word_embeddings: bool = True):
        super().__init__()
        self.base = base
        if quantize_word_embeddings:
            self.base.encoder.embeddings.word_embeddings = QuantizedWordEmbedding(
                self.base.encoder.embeddings.word_embeddings,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        res = self.base.forward_early(input_ids, attention_mask, is_title_mask, is_body_mask, sentence_ids)
        return (
            res['h_early'],
            res['tok_keep_prob'],
            res['sent_gate_logits'],
            res['pruned_noise_sum'],
            res['pruned_tok_count'],
            res['total_body_tok_count'],
            res['early_body_sum'],
            res['early_title_sum'],
        )


class _OnnxDeepWrapperV11(nn.Module):
    def __init__(self, base: XDataUnifiedModelV11Fast):
        super().__init__()
        self.base = base

    def forward(
        self,
        h_early_kept: torch.Tensor,
        attention_mask: torch.Tensor,
        is_title_mask: torch.Tensor,
        is_body_mask: torch.Tensor,
        doc_ids: torch.Tensor,
        win_pos_ids: torch.Tensor,
        has_title: torch.Tensor,
        v_co: torch.Tensor,
        v_ind_raw: torch.Tensor,
        has_co: torch.Tensor,
        has_ind_raw: torch.Tensor,
        pruned_noise_sum: torch.Tensor,
        pruned_tok_count: torch.Tensor,
        total_body_tok_count: torch.Tensor,
        early_body_sum: torch.Tensor,
        early_title_sum: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.base.forward_deep_and_heads(
            h_early_kept,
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
            pruned_noise_sum=pruned_noise_sum,
            pruned_tok_count=pruned_tok_count,
            total_body_tok_count=total_body_tok_count,
            early_body_sum=early_body_sum,
            early_title_sum=early_title_sum,
        )
        return _pack_16_outputs(out)


def _partition_nodes_v11(
    fp32_onnx_path: Path,
    *,
    quantize_ffn_output: bool = True,
    fp32_last_n_ffn_output: int = 0,
    fp32_ffn_output_layers: tuple[int, ...] | list[int] = (),
    fp32_attn_output_layers: tuple[int, ...] | list[int] = (),
) -> dict[str, list[str]]:
    proto = onnx.load(str(fp32_onnx_path))
    all_mm = [n.name for n in proto.graph.node if n.op_type in ('MatMul', 'Gemm') and n.name]
    head_nodes: list[str] = []
    ffn_out_nodes: list[str] = []
    attn_out_nodes: list[str] = []
    encoder_nodes: list[str] = []
    fp32_last_ffn_nodes: list[str] = []
    fp32_attn_out_nodes: list[str] = []

    fp32_ffn_set = {int(x) for x in fp32_ffn_output_layers}
    fp32_attn_set = {int(x) for x in fp32_attn_output_layers}

    layer_pat = re.compile(r'layer[._](\d+)', re.IGNORECASE)
    max_layer_idx = -1
    for name in all_mm:
        low = name.lower()
        if any(k in low for k in V11_EXTRA_HEAD_KEYWORDS) or ('encoder' not in low and 'layer.' not in low and 'layer_' not in low):
            continue
        m = layer_pat.search(low)
        if m:
            max_layer_idx = max(max_layer_idx, int(m.group(1)))
    fp32_cutoff = (max_layer_idx + 1 - int(fp32_last_n_ffn_output)) if (fp32_last_n_ffn_output > 0 and max_layer_idx >= 0) else (max_layer_idx + 1)

    for name in all_mm:
        low = name.lower()
        is_head = any(k in low for k in V11_EXTRA_HEAD_KEYWORDS) or ('encoder' not in low and 'layer.' not in low and 'layer_' not in low)
        if is_head:
            head_nodes.append(name)
            continue
        is_attn_out = (
            '/attention/output/dense/' in low
            or '/attention/output/dense_' in low
            or '.attention.output.dense' in low
        )
        if is_attn_out:
            attn_out_nodes.append(name)
            m = layer_pat.search(low)
            layer_idx = int(m.group(1)) if m else -1
            if layer_idx in fp32_attn_set:
                head_nodes.append(name)
                fp32_attn_out_nodes.append(name)
                continue
        is_ffn_out = ('/output/dense/' in low or '/output/dense_' in low or '.output.dense' in low) and ('attention' not in low)
        if is_ffn_out:
            ffn_out_nodes.append(name)
            m = layer_pat.search(low)
            layer_idx = int(m.group(1)) if m else -1
            if fp32_ffn_set:
                if not quantize_ffn_output or layer_idx in fp32_ffn_set:
                    head_nodes.append(name)
                    if layer_idx in fp32_ffn_set:
                        fp32_last_ffn_nodes.append(name)
                    continue
            elif not quantize_ffn_output or (fp32_last_n_ffn_output > 0 and layer_idx >= fp32_cutoff):
                head_nodes.append(name)
                if fp32_last_n_ffn_output > 0 and layer_idx >= fp32_cutoff:
                    fp32_last_ffn_nodes.append(name)
                continue
        encoder_nodes.append(name)

    return {
        'all_mm': all_mm,
        'head_nodes': sorted(set(head_nodes)),
        'ffn_out_nodes': ffn_out_nodes,
        'attn_out_nodes': attn_out_nodes,
        'fp32_last_ffn_nodes': fp32_last_ffn_nodes,
        'fp32_attn_out_nodes': fp32_attn_out_nodes,
        'encoder_to_quantize': encoder_nodes,
    }


def quantize_v11_onnx(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    *,
    quantize_ffn_output: bool = True,
    fp32_last_n_ffn_output: int = 0,
    fp32_ffn_output_layers: tuple[int, ...] | list[int] = (),
    fp32_attn_output_layers: tuple[int, ...] | list[int] = (),
    reduce_range: bool = True,
) -> dict[str, int | bool | list[int]]:
    prequant_path = int8_onnx_path.with_suffix('.prequant.onnx')
    try:
        proto = _convert_gemm_to_matmul_safe(onnx.load(str(fp32_onnx_path)))
        onnx.save(proto, str(prequant_path))
        parts = _partition_nodes_v11(
            prequant_path,
            quantize_ffn_output=quantize_ffn_output,
            fp32_last_n_ffn_output=fp32_last_n_ffn_output,
            fp32_ffn_output_layers=fp32_ffn_output_layers,
            fp32_attn_output_layers=fp32_attn_output_layers,
        )
        if parts['encoder_to_quantize']:
            quantize_dynamic(
                model_input=str(prequant_path),
                model_output=str(int8_onnx_path),
                op_types_to_quantize=['MatMul'],
                per_channel=True,
                reduce_range=reduce_range,
                weight_type=QuantType.QInt8,
                nodes_to_quantize=parts['encoder_to_quantize'],
                nodes_to_exclude=parts['head_nodes'],
                extra_options={'MatMulConstBOnly': True, 'DefaultTensorType': onnx.TensorProto.FLOAT},
            )
        else:
            shutil.copy2(prequant_path, int8_onnx_path)
    finally:
        prequant_path.unlink(missing_ok=True)
    return {
        'total_matmul_gemm': len(parts['all_mm']),
        'quantized_encoder_nodes': len(parts['encoder_to_quantize']),
        'excluded_fp32_nodes': len(parts['head_nodes']),
        'ffn_out_nodes': len(parts['ffn_out_nodes']),
        'fp32_last_ffn_nodes': len(parts['fp32_last_ffn_nodes']),
        'fp32_attn_out_nodes': len(parts['fp32_attn_out_nodes']),
        'quantize_ffn_output': bool(quantize_ffn_output),
        'fp32_last_n_ffn_output': int(fp32_last_n_ffn_output),
        'fp32_ffn_output_layers': [int(x) for x in fp32_ffn_output_layers],
        'fp32_attn_output_layers': [int(x) for x in fp32_attn_output_layers],
    }


def inspect_onnx_encoder_stats(onnx_path: str | Path) -> dict[str, Any]:
    """Audit ONNX graph for encoder quantization coverage & absence of duplicate encoder copies."""
    p = Path(onnx_path)
    proto = onnx.load(str(p), load_external_data=False)
    fp32_encoder_mm = 0
    int8_encoder_mm = 0
    fp32_other_mm = 0
    layer_slot_hits: dict[str, int] = {}

    for node in proto.graph.node:
        low = (node.name or '').lower()
        is_enc = ('encoder' in low or 'layer.' in low) and not any(k in low for k in V11_EXTRA_HEAD_KEYWORDS)
        if node.op_type == 'MatMulInteger':
            if is_enc or 'encoder' in low:
                int8_encoder_mm += 1
        elif node.op_type in ('MatMul', 'Gemm'):
            if is_enc and any(x in low for x in ('query', 'key', 'value', 'dense')):
                fp32_encoder_mm += 1
            else:
                fp32_other_mm += 1
        if is_enc and node.op_type in ('MatMul', 'Gemm', 'MatMulInteger') and '/attention/self/query/' in low:
            # Extract layer token e.g. 'layer.0'
            for part in low.split('/'):
                if part.startswith('layer.'):
                    layer_slot_hits[part] = layer_slot_hits.get(part, 0) + 1
                    break

    max_copies = max(layer_slot_hits.values()) if layer_slot_hits else 0
    return {
        'file': p.name,
        'size_mb': round(p.stat().st_size / (1024 * 1024), 2),
        'fp32_encoder_linear_matmuls': fp32_encoder_mm,
        'int8_encoder_linear_matmuls': int8_encoder_mm,
        'fp32_other_matmuls': fp32_other_mm,
        'max_copies_per_layer_query': max_copies,
        'duplicate_encoder_copies': max(0, max_copies - 1),
    }


def export_v11_onnx_bundle(
    model: XDataUnifiedModelV11Fast,
    tokenizer_json_path: str | Path | None,
    out_dir: str | Path,
    *,
    export_mode: str = 'auto',
    quantize_int8: bool = True,
    quantize_ffn_output: bool = True,
    fp32_last_n_ffn_output: int | None = None,
    fp32_ffn_output_layers: tuple[int, ...] | list[int] | None = None,
    fp32_attn_output_layers: tuple[int, ...] | list[int] | None = None,
    quantize_word_embeddings: bool = True,
    reduce_range: bool = True,
    keep_fp32: bool = True,
    opset: int = 17,
) -> dict[str, Any]:
    """Export decoupled V11 ONNX bundle (`meta` + `main` OR `meta` + `early` + `deep`)."""
    t0 = time.time()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Work on clean CPU copy with folded QAT weights
    base = copy.deepcopy(model).cpu().float().eval()
    folded = fold_v11_qat_for_export(base)
    resolved_fp32_last_n = int(base.cfg.fp32_last_n_ffn_output) if fp32_last_n_ffn_output is None else int(fp32_last_n_ffn_output)
    resolved_fp32_ffn_layers = (
        tuple(int(x) for x in base.cfg.fp32_ffn_output_layers)
        if fp32_ffn_output_layers is None
        else tuple(int(x) for x in fp32_ffn_output_layers)
    )
    resolved_fp32_attn_layers = (
        tuple(int(x) for x in base.cfg.fp32_attn_output_layers)
        if fp32_attn_output_layers is None
        else tuple(int(x) for x in fp32_attn_output_layers)
    )

    if export_mode == 'auto':
        resolved_mode = 'split_meta_early_deep' if base.enable_early_gate else 'split_meta_main'
    else:
        resolved_mode = export_mode
    if resolved_mode not in ('split_meta_main', 'split_meta_early_deep'):
        raise ValueError(f'Unsupported export_mode={export_mode}')

    if tokenizer_json_path is not None and Path(tokenizer_json_path).is_file():
        shutil.copy2(tokenizer_json_path, out_root / 'tokenizer.json')

    D = base.hidden_size
    Dm = int(base.cfg.meta_hidden_size)
    # Distinct B=2 and N_win=3 so ONNX tracer treats both axes dynamically
    B_d, N_d, L_d, Lm_d = 2, 3, 16, 8
    d_ids = torch.full((N_d, L_d), 5, dtype=torch.long)
    d_attn = torch.ones((N_d, L_d), dtype=torch.long)
    d_attn[2, 12:] = 0
    d_it = torch.zeros((N_d, L_d), dtype=torch.long)
    d_it[:, 1:4] = 1
    d_ib = torch.zeros((N_d, L_d), dtype=torch.long)
    d_ib[:, 5:14] = 1
    d_ib = d_ib * d_attn
    d_sids = torch.zeros((N_d, L_d), dtype=torch.long)
    d_sids[:, 5:9] = 1
    d_sids[:, 9:14] = 2
    d_sids = d_sids * d_ib
    d_doc = torch.tensor([0, 0, 1], dtype=torch.long)
    d_wpos = torch.tensor([0, 1, 0], dtype=torch.long)
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)
    d_vco = torch.zeros((B_d, Dm), dtype=torch.float32)
    d_vind = torch.zeros((B_d, Dm), dtype=torch.float32)
    d_hco = torch.tensor([1.0, 0.0], dtype=torch.float32)
    d_hind = torch.tensor([0.0, 1.0], dtype=torch.float32)

    artifacts: dict[str, dict[str, Any]] = {}

    def _export_and_quant(stem: str, wrapper: nn.Module, inputs: tuple, input_names: list[str], output_names: list[str], dyn_axes: dict):
        fp32_p = out_root / f'{stem}_fp32.onnx'
        int8_p = out_root / f'{stem}_int8.onnx'
        export_kwargs: dict[str, Any] = {
            'input_names': input_names,
            'output_names': output_names,
            'dynamic_axes': dyn_axes,
            'opset_version': int(opset),
            'do_constant_folding': True,
        }
        if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
            export_kwargs['dynamo'] = False
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                inputs,
                str(fp32_p),
                **export_kwargs,
            )
        rec: dict[str, Any] = {'fp32_path': str(fp32_p), 'fp32_stats': inspect_onnx_encoder_stats(fp32_p)}
        if quantize_int8:
            is_meta = (stem == 'xdata_v11_meta_encoder')
            eff_fp32_last_n = 0 if is_meta else resolved_fp32_last_n
            eff_fp32_ffn_layers = () if is_meta else resolved_fp32_ffn_layers
            eff_fp32_attn_layers = () if is_meta else resolved_fp32_attn_layers
            q_stat = quantize_v11_onnx(
                fp32_p,
                int8_p,
                quantize_ffn_output=quantize_ffn_output,
                fp32_last_n_ffn_output=eff_fp32_last_n,
                fp32_ffn_output_layers=eff_fp32_ffn_layers,
                fp32_attn_output_layers=eff_fp32_attn_layers,
                reduce_range=reduce_range,
            )
            rec['int8_path'] = str(int8_p)
            rec['quant_summary'] = q_stat
            rec['int8_stats'] = inspect_onnx_encoder_stats(int8_p)
        if not keep_fp32 and quantize_int8:
            fp32_p.unlink(missing_ok=True)
            rec.pop('fp32_path', None)
        artifacts[stem] = rec

    # 1. Standalone Meta Encoder ONNX (always decoupled)
    meta_wrapper = _OnnxMetaWrapperV11(
        base.meta_encoder if base.meta_encoder is not None else nn.Identity(),
        quantize_word_embeddings=quantize_word_embeddings,
    ) if base.meta_encoder is not None else None
    if meta_wrapper is not None:
        m_ids = torch.full((B_d, Lm_d), 6, dtype=torch.long)
        m_attn = torch.ones((B_d, Lm_d), dtype=torch.long)
        m_attn[1, 5:] = 0
        _export_and_quant(
            'xdata_v11_meta_encoder',
            meta_wrapper,
            (m_ids, m_attn),
            ['input_ids', 'attention_mask'],
            ['v_meta'],
            {'input_ids': {0: 'batch', 1: 'meta_seq'}, 'attention_mask': {0: 'batch', 1: 'meta_seq'}, 'v_meta': {0: 'batch'}},
        )

    main_out_dyn = {
        name: ({0: 'n_win', 1: 'seq'} if name in ('zone_logits', 'bio_logits', 'banded_span_scores', 'hidden_states') else {0: 'batch'})
        for name in CANONICAL_OUTPUT_NAMES_V11
    }

    if resolved_mode == 'split_meta_main':
        w_main = _OnnxMainWrapperV11(copy.deepcopy(base), quantize_word_embeddings=quantize_word_embeddings).eval()
        in_names = [
            'input_ids', 'attention_mask', 'is_title_mask', 'is_body_mask',
            'doc_ids', 'win_pos_ids', 'has_title', 'v_co', 'v_ind_raw', 'has_co', 'has_ind_raw',
        ]
        dyn = {
            'input_ids': {0: 'n_win', 1: 'seq'},
            'attention_mask': {0: 'n_win', 1: 'seq'},
            'is_title_mask': {0: 'n_win', 1: 'seq'},
            'is_body_mask': {0: 'n_win', 1: 'seq'},
            'doc_ids': {0: 'n_win'},
            'win_pos_ids': {0: 'n_win'},
            'has_title': {0: 'batch'},
            'v_co': {0: 'batch'},
            'v_ind_raw': {0: 'batch'},
            'has_co': {0: 'batch'},
            'has_ind_raw': {0: 'batch'},
            **main_out_dyn,
        }
        _export_and_quant(
            'xdata_v11_main',
            w_main,
            (d_ids, d_attn, d_it, d_ib, d_doc, d_wpos, d_ht, d_vco, d_vind, d_hco, d_hind),
            in_names,
            CANONICAL_OUTPUT_NAMES_V11,
            dyn,
        )
    else:
        base_split = copy.deepcopy(base).eval()
        w_early = _OnnxEarlyWrapperV11(base_split, quantize_word_embeddings=quantize_word_embeddings).eval()
        early_out_names = [
            'h_early', 'tok_keep_prob', 'sent_gate_logits', 'pruned_noise_sum',
            'pruned_tok_count', 'total_body_tok_count', 'early_body_sum', 'early_title_sum',
        ]
        early_dyn = {
            'input_ids': {0: 'n_win', 1: 'seq'},
            'attention_mask': {0: 'n_win', 1: 'seq'},
            'is_title_mask': {0: 'n_win', 1: 'seq'},
            'is_body_mask': {0: 'n_win', 1: 'seq'},
            'sentence_ids': {0: 'n_win', 1: 'seq'},
            'h_early': {0: 'n_win', 1: 'seq'},
            'tok_keep_prob': {0: 'n_win', 1: 'seq'},
            'sent_gate_logits': {0: 'n_win'},
            'pruned_noise_sum': {0: 'n_win'},
            'pruned_tok_count': {0: 'n_win'},
            'total_body_tok_count': {0: 'n_win'},
            'early_body_sum': {0: 'n_win'},
            'early_title_sum': {0: 'n_win'},
        }
        _export_and_quant(
            'xdata_v11_early',
            w_early,
            (d_ids, d_attn, d_it, d_ib, d_sids),
            ['input_ids', 'attention_mask', 'is_title_mask', 'is_body_mask', 'sentence_ids'],
            early_out_names,
            early_dyn,
        )

        w_deep = _OnnxDeepWrapperV11(base_split).eval()
        d_h_kept = torch.randn((N_d, 10, D), dtype=torch.float32)
        d_k_attn = torch.ones((N_d, 10), dtype=torch.long)
        d_k_it = torch.zeros((N_d, 10), dtype=torch.long); d_k_it[:, 1:4] = 1
        d_k_ib = torch.zeros((N_d, 10), dtype=torch.long); d_k_ib[:, 5:10] = 1
        d_pns = torch.zeros((N_d, D), dtype=torch.float32)
        d_ptc = torch.ones((N_d, 1), dtype=torch.float32)
        d_tbc = torch.full((N_d, 1), 8.0, dtype=torch.float32)
        d_ebs = torch.zeros((N_d, D), dtype=torch.float32)
        d_ets = torch.zeros((N_d, D), dtype=torch.float32)
        deep_in_names = [
            'h_early_kept', 'attention_mask', 'is_title_mask', 'is_body_mask',
            'doc_ids', 'win_pos_ids', 'has_title', 'v_co', 'v_ind_raw', 'has_co', 'has_ind_raw',
            'pruned_noise_sum', 'pruned_tok_count', 'total_body_tok_count', 'early_body_sum', 'early_title_sum',
        ]
        deep_dyn = {
            'h_early_kept': {0: 'n_win', 1: 'seq'},
            'attention_mask': {0: 'n_win', 1: 'seq'},
            'is_title_mask': {0: 'n_win', 1: 'seq'},
            'is_body_mask': {0: 'n_win', 1: 'seq'},
            'doc_ids': {0: 'n_win'},
            'win_pos_ids': {0: 'n_win'},
            'has_title': {0: 'batch'},
            'v_co': {0: 'batch'},
            'v_ind_raw': {0: 'batch'},
            'has_co': {0: 'batch'},
            'has_ind_raw': {0: 'batch'},
            'pruned_noise_sum': {0: 'n_win'},
            'pruned_tok_count': {0: 'n_win'},
            'total_body_tok_count': {0: 'n_win'},
            'early_body_sum': {0: 'n_win'},
            'early_title_sum': {0: 'n_win'},
            **main_out_dyn,
        }
        _export_and_quant(
            'xdata_v11_deep',
            w_deep,
            (
                d_h_kept, d_k_attn, d_k_it, d_k_ib, d_doc, d_wpos, d_ht,
                d_vco, d_vind, d_hco, d_hind, d_pns, d_ptc, d_tbc, d_ebs, d_ets,
            ),
            deep_in_names,
            CANONICAL_OUTPUT_NAMES_V11,
            deep_dyn,
        )

    manifest = {
        'schema_version': 1,
        'architecture': 'xdata_v11_fast',
        'export_mode': resolved_mode,
        'use_int8': bool(quantize_int8),
        'quantize_ffn_output': bool(quantize_ffn_output),
        'fp32_ffn_output_layers': list(resolved_fp32_ffn_layers),
        'fp32_attn_output_layers': list(resolved_fp32_attn_layers),
        'folded_qat_layers': folded,
        'model_config': base.cfg.to_dict(),
        'output_names': CANONICAL_OUTPUT_NAMES_V11,
        'artifacts': artifacts,
        'export_elapsed_sec': round(time.time() - t0, 3),
    }
    (out_root / 'v11_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def compact_tokens_numpy(
    h_early: np.ndarray,
    attention_mask: np.ndarray,
    is_title_mask: np.ndarray,
    is_body_mask: np.ndarray,
    tok_keep_prob: np.ndarray,
    *,
    threshold: float = 0.35,
    min_keep_ratio: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """Fast CPU NumPy token compaction between `early` and `deep` ONNX sessions."""
    N_win, L, D = h_early.shape
    attn_b = attention_mask > 0
    is_body_b = (is_body_mask > 0) & attn_b
    keep_bool = attn_b & ((~is_body_b) | (tok_keep_prob >= threshold))

    kept_idx_rows: list[np.ndarray] = []
    max_kept = 1
    for wi in range(N_win):
        if min_keep_ratio > 0.0:
            n_body = int(is_body_b[wi].sum())
            if n_body > 0:
                min_k = max(1, int(np.ceil(n_body * min_keep_ratio)))
                cur_k = int((keep_bool[wi] & is_body_b[wi]).sum())
                if cur_k < min_k:
                    scores = np.where(is_body_b[wi], tok_keep_prob[wi], -1.0)
                    top_i = np.argpartition(scores, -min_k)[-min_k:]
                    keep_bool[wi, top_i] = True
        idx = np.flatnonzero(keep_bool[wi])
        kept_idx_rows.append(idx)
        if len(idx) > max_kept:
            max_kept = len(idx)

    h_kept = np.zeros((N_win, max_kept, D), dtype=np.float32)
    kept_attn = np.zeros((N_win, max_kept), dtype=np.int64)
    kept_title = np.zeros((N_win, max_kept), dtype=np.int64)
    kept_body = np.zeros((N_win, max_kept), dtype=np.int64)
    kept_indices = np.full((N_win, max_kept), -1, dtype=np.int64)

    for wi, idx in enumerate(kept_idx_rows):
        kn = len(idx)
        if kn > 0:
            h_kept[wi, :kn] = h_early[wi, idx]
            kept_attn[wi, :kn] = 1
            kept_title[wi, :kn] = is_title_mask[wi, idx]
            kept_body[wi, :kn] = is_body_mask[wi, idx]
            kept_indices[wi, :kn] = idx

    return {
        'h_kept': h_kept,
        'kept_attn': kept_attn,
        'kept_title': kept_title,
        'kept_body': kept_body,
        'kept_indices': kept_indices,
        'token_keep_rate': float(kept_attn.sum() / max(1, int(attn_b.sum()))),
    }


class V11OnnxRuntimeRunner:
    """CPU ONNX Runtime executor for V11 bundles with LRU Meta Cache & Split Early->Deep Pruning."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        use_int8: bool = True,
        intra_op_num_threads: int = 2,
        graph_optimization: str = 'all',
    ):
        self.bundle_dir = Path(bundle_dir)
        self.manifest = json.loads((self.bundle_dir / 'v11_manifest.json').read_text(encoding='utf-8'))
        self.cfg = self.manifest['model_config']
        self.export_mode = self.manifest['export_mode']
        self.output_names = list(self.manifest['output_names'])
        self.meta_cache = MetaEmbeddingCache(max_size=16384)

        opt_map = {
            'disable': ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            'basic': ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            'extended': ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            'all': ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }
        opts = ort.SessionOptions()
        opts.graph_optimization_level = opt_map.get(graph_optimization, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        opts.intra_op_num_threads = int(intra_op_num_threads)
        opts.inter_op_num_threads = 1

        suffix = '_int8.onnx' if (use_int8 and self.manifest.get('use_int8', True)) else '_fp32.onnx'
        if not (self.bundle_dir / f'xdata_v11_meta_encoder{suffix}').is_file() and suffix == '_int8.onnx':
            suffix = '_fp32.onnx'
        self.suffix = suffix

        meta_p = self.bundle_dir / f'xdata_v11_meta_encoder{suffix}'
        self.meta_sess = ort.InferenceSession(str(meta_p), sess_options=opts, providers=['CPUExecutionProvider']) if meta_p.is_file() else None
        if self.export_mode == 'split_meta_main':
            self.main_sess = ort.InferenceSession(
                str(self.bundle_dir / f'xdata_v11_main{suffix}'), sess_options=opts, providers=['CPUExecutionProvider'],
            )
            self.early_sess = None
            self.deep_sess = None
        else:
            self.main_sess = None
            self.early_sess = ort.InferenceSession(
                str(self.bundle_dir / f'xdata_v11_early{suffix}'), sess_options=opts, providers=['CPUExecutionProvider'],
            )
            self.deep_sess = ort.InferenceSession(
                str(self.bundle_dir / f'xdata_v11_deep{suffix}'), sess_options=opts, providers=['CPUExecutionProvider'],
            )

    def encode_meta_cached(
        self,
        texts: list[str | None],
        tokenize_fn,
    ) -> tuple[np.ndarray, np.ndarray]:
        B = len(texts)
        Dm = int(self.cfg['meta_hidden_size'])
        embs = np.zeros((B, Dm), dtype=np.float32)
        has_flag = np.zeros((B,), dtype=np.float32)
        if self.meta_sess is None:
            return embs, has_flag

        miss_idx: list[int] = []
        miss_texts: list[str] = []
        for i, t in enumerate(texts):
            clean = (t or '').strip()
            if not clean:
                continue
            has_flag[i] = 1.0
            cached = self.meta_cache.get(clean)
            if cached is not None:
                embs[i] = cached
            else:
                miss_idx.append(i)
                miss_texts.append(clean)

        if miss_idx:
            ids_np, attn_np = tokenize_fn(miss_texts)
            out_vecs = self.meta_sess.run(None, {'input_ids': ids_np.astype(np.int64), 'attention_mask': attn_np.astype(np.int64)})[0]
            for j, orig_i in enumerate(miss_idx):
                embs[orig_i] = out_vecs[j]
                self.meta_cache.put(miss_texts[j], out_vecs[j])
        return embs, has_flag

    def _run_batch_flat(
        self,
        batch_tensors: dict[str, np.ndarray | torch.Tensor],
        *,
        v_co: np.ndarray | None = None,
        v_ind_raw: np.ndarray | None = None,
        has_co: np.ndarray | None = None,
        has_ind_raw: np.ndarray | None = None,
        threshold: float | None = None,
        min_keep_ratio: float | None = None,
    ) -> dict[str, Any]:
        def _np(v, dtype):
            if isinstance(v, torch.Tensor):
                return v.detach().cpu().numpy().astype(dtype)
            return np.asarray(v, dtype=dtype)

        input_ids = _np(batch_tensors['input_ids'], np.int64)
        attention_mask = _np(batch_tensors['attention_mask'], np.int64)
        is_title_mask = _np(batch_tensors['is_title_mask'], np.int64)
        is_body_mask = _np(batch_tensors['is_body_mask'], np.int64)
        doc_ids = _np(batch_tensors['doc_ids'], np.int64)
        win_pos_ids = _np(batch_tensors['win_pos_ids'], np.int64)
        has_title = _np(batch_tensors['has_title'], np.float32)

        B = int(has_title.shape[0])
        Dm = int(self.cfg['meta_hidden_size'])
        v_co_np = _np(v_co, np.float32) if v_co is not None else np.zeros((B, Dm), dtype=np.float32)
        v_ind_np = _np(v_ind_raw, np.float32) if v_ind_raw is not None else np.zeros((B, Dm), dtype=np.float32)
        hco_np = _np(has_co, np.float32) if has_co is not None else np.zeros((B,), dtype=np.float32)
        hind_np = _np(has_ind_raw, np.float32) if has_ind_raw is not None else np.zeros((B,), dtype=np.float32)

        if self.export_mode == 'split_meta_main':
            assert self.main_sess is not None
            raw_outs = self.main_sess.run(None, {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'is_title_mask': is_title_mask,
                'is_body_mask': is_body_mask,
                'doc_ids': doc_ids,
                'win_pos_ids': win_pos_ids,
                'has_title': has_title,
                'v_co': v_co_np,
                'v_ind_raw': v_ind_np,
                'has_co': hco_np,
                'has_ind_raw': hind_np,
            })
            res = dict(zip(self.output_names, raw_outs))
            res['token_keep_rate'] = 1.0
            return res

        assert self.early_sess is not None and self.deep_sess is not None
        sentence_ids = _np(batch_tensors['sentence_ids'], np.int64)
        h_early, tok_keep_prob, sent_gate_logits, pns, ptc, tbc, ebs, ets = self.early_sess.run(None, {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'is_title_mask': is_title_mask,
            'is_body_mask': is_body_mask,
            'sentence_ids': sentence_ids,
        })
        thr = float(self.cfg['early_gate_threshold']) if threshold is None else float(threshold)
        mkr = float(self.cfg['early_gate_min_keep_ratio']) if min_keep_ratio is None else float(min_keep_ratio)
        comp = compact_tokens_numpy(
            h_early, attention_mask, is_title_mask, is_body_mask, tok_keep_prob, threshold=thr, min_keep_ratio=mkr,
        )
        raw_outs = self.deep_sess.run(None, {
            'h_early_kept': comp['h_kept'],
            'attention_mask': comp['kept_attn'],
            'is_title_mask': comp['kept_title'],
            'is_body_mask': comp['kept_body'],
            'doc_ids': doc_ids,
            'win_pos_ids': win_pos_ids,
            'has_title': has_title,
            'v_co': v_co_np,
            'v_ind_raw': v_ind_np,
            'has_co': hco_np,
            'has_ind_raw': hind_np,
            'pruned_noise_sum': pns,
            'pruned_tok_count': ptc,
            'total_body_tok_count': tbc,
            'early_body_sum': ebs,
            'early_title_sum': ets,
        })
        res = dict(zip(self.output_names, raw_outs))
        res['kept_indices'] = comp['kept_indices']
        res['tok_keep_prob'] = tok_keep_prob
        res['sent_gate_logits'] = sent_gate_logits
        res['token_keep_rate'] = comp['token_keep_rate']
        return res

    def run_batch(
        self,
        batch_tensors: dict[str, np.ndarray | torch.Tensor],
        *,
        v_co: np.ndarray | None = None,
        v_ind_raw: np.ndarray | None = None,
        has_co: np.ndarray | None = None,
        has_ind_raw: np.ndarray | None = None,
        threshold: float | None = None,
        min_keep_ratio: float | None = None,
        bucket_docs: int = 4,
    ) -> dict[str, Any]:
        """Run V11 ONNX batch inference with length-bucketed micro-batching to avoid straggler padding."""
        def _np(v, dtype):
            if isinstance(v, torch.Tensor):
                return v.detach().cpu().numpy().astype(dtype)
            return np.asarray(v, dtype=dtype)

        has_title = _np(batch_tensors['has_title'], np.float32)
        B = int(has_title.shape[0])
        if bucket_docs <= 0 or B <= int(bucket_docs):
            return self._run_batch_flat(
                batch_tensors,
                v_co=v_co,
                v_ind_raw=v_ind_raw,
                has_co=has_co,
                has_ind_raw=has_ind_raw,
                threshold=threshold,
                min_keep_ratio=min_keep_ratio,
            )

        input_ids = _np(batch_tensors['input_ids'], np.int64)
        attention_mask = _np(batch_tensors['attention_mask'], np.int64)
        is_title_mask = _np(batch_tensors['is_title_mask'], np.int64)
        is_body_mask = _np(batch_tensors['is_body_mask'], np.int64)
        doc_ids = _np(batch_tensors['doc_ids'], np.int64)
        win_pos_ids = _np(batch_tensors['win_pos_ids'], np.int64)
        has_sent = 'sentence_ids' in batch_tensors and batch_tensors['sentence_ids'] is not None
        sentence_ids = _np(batch_tensors['sentence_ids'], np.int64) if has_sent else None

        Dm = int(self.cfg['meta_hidden_size'])
        v_co_np = _np(v_co, np.float32) if v_co is not None else np.zeros((B, Dm), dtype=np.float32)
        v_ind_np = _np(v_ind_raw, np.float32) if v_ind_raw is not None else np.zeros((B, Dm), dtype=np.float32)
        hco_np = _np(has_co, np.float32) if has_co is not None else np.zeros((B,), dtype=np.float32)
        hind_np = _np(has_ind_raw, np.float32) if has_ind_raw is not None else np.zeros((B,), dtype=np.float32)

        N_win = int(input_ids.shape[0])
        win_lens = (attention_mask > 0).sum(axis=1)
        doc_max_len = np.ones((B,), dtype=np.int64)
        for d in range(B):
            m_d = doc_ids == d
            if np.any(m_d):
                doc_max_len[d] = int(win_lens[m_d].max())
        doc_order = np.argsort(doc_max_len, kind='stable')

        bucket_runs: list[tuple[np.ndarray, np.ndarray, dict[str, Any], int]] = []
        step = int(bucket_docs)
        for off in range(0, B, step):
            b_docs = doc_order[off: off + step]
            doc_map = {int(od): bi for bi, od in enumerate(b_docs)}
            w_idx = np.asarray([wi for wi, od in enumerate(doc_ids.tolist()) if int(od) in doc_map], dtype=np.int64)
            if w_idx.size == 0:
                return self._run_batch_flat(
                    batch_tensors,
                    v_co=v_co_np,
                    v_ind_raw=v_ind_np,
                    has_co=hco_np,
                    has_ind_raw=hind_np,
                    threshold=threshold,
                    min_keep_ratio=min_keep_ratio,
                )
            L_b = max(4, min(int(input_ids.shape[1]), int(win_lens[w_idx].max())))
            sub_tensors: dict[str, np.ndarray] = {
                'input_ids': input_ids[w_idx, :L_b],
                'attention_mask': attention_mask[w_idx, :L_b],
                'is_title_mask': is_title_mask[w_idx, :L_b],
                'is_body_mask': is_body_mask[w_idx, :L_b],
                'doc_ids': np.asarray([doc_map[int(doc_ids[wi])] for wi in w_idx], dtype=np.int64),
                'win_pos_ids': win_pos_ids[w_idx],
                'has_title': has_title[b_docs],
            }
            if sentence_ids is not None:
                sub_tensors['sentence_ids'] = sentence_ids[w_idx, :L_b]
            sub_res = self._run_batch_flat(
                sub_tensors,
                v_co=v_co_np[b_docs],
                v_ind_raw=v_ind_np[b_docs],
                has_co=hco_np[b_docs],
                has_ind_raw=hind_np[b_docs],
                threshold=threshold,
                min_keep_ratio=min_keep_ratio,
            )
            tok_cnt = int((sub_tensors['attention_mask'] > 0).sum())
            bucket_runs.append((b_docs, w_idx, sub_res, tok_cnt))

        win_keys = {
            'zone_logits', 'bio_logits', 'banded_span_scores', 'hidden_states',
            'kept_indices', 'tok_keep_prob', 'sent_gate_logits',
        }
        assembled: dict[str, Any] = {}
        sample_res = bucket_runs[0][2]
        for key, sample_val in sample_res.items():
            if key == 'token_keep_rate':
                continue
            if not isinstance(sample_val, np.ndarray):
                assembled[key] = sample_val
                continue
            if key in win_keys:
                tail_shape = list(sample_val.shape[1:])
                if tail_shape:
                    tail_shape[0] = max(int(r[key].shape[1]) for _, _, r, _ in bucket_runs)
                fill_val = -1 if key == 'kept_indices' else 0
                buf = np.full((N_win, *tail_shape), fill_val, dtype=sample_val.dtype)
                for _, w_idx, r, _ in bucket_runs:
                    arr = r[key]
                    if arr.ndim >= 2:
                        buf[w_idx, :arr.shape[1]] = arr
                    else:
                        buf[w_idx] = arr
                assembled[key] = buf
            else:
                buf = np.zeros((B, *sample_val.shape[1:]), dtype=sample_val.dtype)
                for b_docs, _, r, _ in bucket_runs:
                    buf[b_docs] = r[key]
                assembled[key] = buf

        tot_toks = sum(tc for _, _, _, tc in bucket_runs)
        if tot_toks > 0:
            assembled['token_keep_rate'] = float(
                sum(float(r.get('token_keep_rate', 1.0)) * tc for _, _, r, tc in bucket_runs) / tot_toks
            )
        else:
            assembled['token_keep_rate'] = 1.0
        return assembled


__all__ = [
    'CANONICAL_OUTPUT_NAMES_V11',
    'V11OnnxRuntimeRunner',
    'compact_tokens_numpy',
    'export_v11_onnx_bundle',
    'inspect_onnx_encoder_stats',
    'quantize_v11_onnx',
]
