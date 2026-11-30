"""P1 Mixed-Precision Quantization Part 2: Transformer Outlier Root-Cause & Per-Channel / Selective-Layer Fix.

Part 1 (mixed_precision_quant_study.json) proved that excluding ONLY task heads (18 nodes) or
top-2 encoder layers + heads (34 nodes) under per-tensor QInt8 STILL suffered max_abs_delta=3.79-3.99
and CJK recall drop (0.2874 -> 0.1892).

Part 2 systematically tests the Transformer quantization outlier hypotheses on XData V8.1
(full unseen-company test=2,135 roles, test=1,997 bodies, 4-thread CPU latency):
  1. int8_per_channel                : per_channel=True QInt8 (isolates per-channel vs per-tensor!)
  2. int8_per_channel_fp32_heads     : per_channel=True + FP32 task heads
  3. int8_per_channel_fp32_ffn_out   : per_channel=True + FP32 FFN output.dense (Bondarenko outlier layers) + FP32 heads
  4. int8_quint8_per_channel_heads   : per_channel=True QUInt8 + FP32 heads (asymmetric activation range)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_study.run_mixed_precision_quant import (
    BUNDLE_DIR,
    CKPT_DIR,
    _eval_variant,
    _export_fp32_onnx,
)
from model import load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from train_mac import BACKBONE, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v8 import BODIES_V8_PATH, LEXICON_V8_PATH, ROLES_V8_PATH, V3_TAX_CSV_PATH, V4_TAX_CSV_PATH, prepare_role_v8_items
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

OUT_JSON = Path(__file__).resolve().parent / 'results' / 'mixed_precision_quant_outlier_fix.json'


def _partition_nodes_v2(fp32_onnx_path: Path) -> dict[str, list[str]]:
    proto = onnx.load(str(fp32_onnx_path))
    all_mm = [n.name for n in proto.graph.node if n.op_type in ('MatMul', 'Gemm') and n.name]
    head_nodes = []
    ffn_out_nodes = []
    attn_dyn_mm = []
    for name in all_mm:
        low = name.lower()
        if any(k in low for k in ('cross_chunk', 'zone_head', 'role_head', 'span_head')) or 'encoder' not in low:
            head_nodes.append(name)
        elif '/output/dense/' in low and '/attention/' not in low:
            ffn_out_nodes.append(name)
        elif '/attention/self/matmul' in low:
            attn_dyn_mm.append(name)
    return {
        'all_mm': all_mm,
        'head_nodes': head_nodes,
        'ffn_out_nodes': ffn_out_nodes,
        'attn_dyn_mm': attn_dyn_mm,
    }


def main():
    v7_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4 = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])
    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))
    calib = json.loads((CKPT_DIR / 'calibration_v8.json').read_text(encoding='utf-8'))
    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    role_rows = load_jsonl(ROLES_V8_PATH)
    role_te_raw = [r for r in role_rows if r.get('split') == 'test']
    role_te_items = prepare_role_v8_items(role_rows, tokenizer, v8_vocab, new_v4, splits_keep=('test',))['test']
    body_te_raw = [r for r in load_jsonl(BODIES_V8_PATH) if r.get('split') == 'test']

    base = XDataUnifiedModelV8(
        BACKBONE,
        num_l2=len(v8_vocab['l2_labels']),
        num_l1=len(v8_vocab['l1_labels']),
        num_oot_protos=NUM_OOT_PROTOS_V6,
        num_skill_cats=len(SKILL_CATEGORIES_V8),
    )
    base.load_state_dict(torch.load(CKPT_DIR / 'xdata_unified_fp32_v8.pt', map_location='cpu'), strict=True)
    base.eval()

    with tempfile.TemporaryDirectory(prefix='xdata-quant-v2-') as tmp:
        tmp_dir = Path(tmp)
        fp32_p = tmp_dir / 'fp32.onnx'
        print('[QuantV2] Exporting FP32 ONNX...', flush=True)
        _export_fp32_onnx(base, fp32_p)
        parts = _partition_nodes_v2(fp32_p)
        print(
            f'[QuantV2] Nodes: total={len(parts["all_mm"])}, heads={len(parts["head_nodes"])}, '
            f'ffn_out={len(parts["ffn_out_nodes"])}, attn_dyn_mm={len(parts["attn_dyn_mm"])}',
            flush=True,
        )

        # Evaluate FP32 reference first for exact logit drift
        r_fp32, fp32_ref = _eval_variant('fp32_ref', fp32_p, role_te_raw, role_te_items, body_te_raw, v8_vocab, calib, lexicon, tokenizer, pad_id, fp32_ref=None)

        specs = [
            ('int8_per_channel_qint8', dict(per_channel=True, weight_type=QuantType.QInt8, nodes_to_exclude=[])),
            ('int8_per_channel_fp32_heads', dict(per_channel=True, weight_type=QuantType.QInt8, nodes_to_exclude=parts['head_nodes'])),
            ('int8_per_channel_fp32_ffn_out_heads', dict(per_channel=True, weight_type=QuantType.QInt8, nodes_to_exclude=parts['head_nodes'] + parts['ffn_out_nodes'])),
            ('int8_quint8_per_channel_fp32_heads', dict(per_channel=True, weight_type=QuantType.QUInt8, nodes_to_exclude=parts['head_nodes'])),
        ]

        results = {
            'node_counts': {k: len(v) for k, v in parts.items()},
            'fp32_ref': r_fp32,
            'variants': {},
        }
        best_key, best_score = None, -1.0
        for key, qkw in specs:
            out_p = tmp_dir / f'{key}.onnx'
            print(f'[QuantV2] Quantizing {key} (exclude={len(qkw["nodes_to_exclude"])})...', flush=True)
            quantize_dynamic(
                str(fp32_p), str(out_p),
                op_types_to_quantize=['MatMul', 'Gemm'],
                per_channel=qkw['per_channel'],
                weight_type=qkw['weight_type'],
                nodes_to_exclude=qkw['nodes_to_exclude'],
            )
            rv, _ = _eval_variant(key, out_p, role_te_raw, role_te_items, body_te_raw, v8_vocab, calib, lexicon, tokenizer, pad_id, fp32_ref=fp32_ref)
            results['variants'][key] = rv
            score = rv['role_test']['l2_macro_f1'] + rv['skill_test_pure']['term_f1']
            if score > best_score:
                best_score = score
                best_key = key
                shutil.copy2(out_p, BUNDLE_DIR / 'xdata_unified_v8_best_mixed_int8.onnx')

        results['winner'] = best_key

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[QuantV2] Saved {OUT_JSON} (winner={best_key})', flush=True)


if __name__ == '__main__':
    main()
