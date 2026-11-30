"""P1 Mixed-Precision ONNX Quantization Study (ZERO training, ZERO API calls).

Benchmarks 4 ONNX precision regimes on XData V8.1 (test=2,135 roles, test=1,997 bodies):
  1. fp32                          : Pure FP32 ONNX reference
  2. int8_full_dynamic             : Quantize all MatMul/Gemm (current baseline export)
  3. mixed_int8_enc_fp32_heads     : Quantize Encoder only; keep CrossChunk/Zone/Role/Span heads FP32
  4. mixed_int8_l0_9_fp32_top2_hds : Quantize Encoder layers 0-9 only; keep layers 10-11 + all heads FP32

Measures size (MB), 4-thread CPU latency (p50/mean/p95 ms), max logit drift vs FP32,
full unseen-company Role L1/L2/Macro-F1, and Pure-Neural Skill F1 / ASCII R / CJK R.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from export_onnx_v7 import OnnxUnifiedWrapperV7, _ort_predict_role_v7_logits
from export_onnx_v8 import (
    OnnxBundleEvaluatorV8,
    _collect_ort_body_cache_v8,
    _decode_and_audit_v8_bodies,
)
from model import load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from raw_chunker import pack_raw_job_windows
from train_mac import BACKBONE, eval_oot_rejection, eval_roles_metrics, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v8 import BODIES_V8_PATH, LEXICON_V8_PATH, ROLES_V8_PATH, V3_TAX_CSV_PATH, V4_TAX_CSV_PATH, prepare_role_v8_items
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

CKPT_DIR = ROOT / 'checkpoints'
BUNDLE_DIR = ROOT / 'onnx_bundle_v8'
OUT_JSON = Path(__file__).resolve().parent / 'results' / 'mixed_precision_quant_study.json'


def _export_fp32_onnx(base: XDataUnifiedModelV8, out_path: Path):
    wrapper = OnnxUnifiedWrapperV7(base).cpu().eval()
    d_ids = torch.ones((2, 3, 16), dtype=torch.long)
    d_attn = torch.ones((2, 3, 16), dtype=torch.long)
    d_it = torch.zeros((2, 3, 16), dtype=torch.long); d_it[:, :, 1:4] = 1
    d_ib = torch.zeros((2, 3, 16), dtype=torch.long); d_ib[:, :, 5:15] = 1
    d_cm = torch.ones((2, 3), dtype=torch.long)
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)

    import inspect
    export_kwargs = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        wrapper,
        (d_ids, d_attn, d_it, d_ib, d_cm, d_ht),
        str(out_path),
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
        **export_kwargs,
    )


def _classify_quant_nodes(fp32_onnx_path: Path) -> tuple[list[str], list[str], dict]:
    model_proto = onnx.load(str(fp32_onnx_path))
    all_mm = [n.name for n in model_proto.graph.node if n.op_type in ('MatMul', 'Gemm') and n.name]
    head_nodes = []
    top2_nodes = []
    enc_other = []
    for name in all_mm:
        low = name.lower()
        if any(k in low for k in ('cross_chunk', 'zone_head', 'role_head', 'span_head')):
            head_nodes.append(name)
        elif any(k in low for k in ('layer.10', 'layer.11', 'layer_10', 'layer_11')):
            top2_nodes.append(name)
        elif 'encoder' in low:
            enc_other.append(name)
        else:
            # Non-encoder linear/matmul (e.g., head fusion or cosine matmul without prefix)
            head_nodes.append(name)
    stats = {
        'total_matmul_gemm': len(all_mm),
        'encoder_l0_9_nodes': len(enc_other),
        'encoder_l10_11_nodes': len(top2_nodes),
        'task_head_nodes': len(head_nodes),
        'sample_head_nodes': head_nodes[:8],
    }
    return head_nodes, head_nodes + top2_nodes, stats


def _bench_cpu_latency(onnx_path: Path, sample_rows: list[dict], tokenizer, pad_id: int, num_threads: int = 4) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=['CPUExecutionProvider'])
    lat = []
    for i, r in enumerate(sample_rows):
        pk = pack_raw_job_windows(r.get('title') or '', r.get('body') or '', tokenizer, max_windows=4, max_window_tokens=384)
        wins = pk['windows']
        K, L = len(wins), max(w['length'] for w in wins)
        ids = np.full((1, K, L), pad_id, dtype=np.int64)
        attn = np.zeros((1, K, L), dtype=np.int64)
        is_t = np.zeros((1, K, L), dtype=np.int64)
        is_b = np.zeros((1, K, L), dtype=np.int64)
        cm = np.ones((1, K), dtype=np.int64)
        ht = np.array([1.0 if pk['has_title'] else 0.0], dtype=np.float32)
        for ki, w in enumerate(wins):
            l = w['length']
            ids[0, ki, :l] = w['ids']; attn[0, ki, :l] = 1
            is_t[0, ki, :l] = w['is_title']; is_b[0, ki, :l] = w['is_body']
        t0 = time.perf_counter()
        sess.run(None, {'input_ids': ids, 'attention_mask': attn, 'is_title_mask': is_t, 'is_body_mask': is_b, 'chunk_mask': cm, 'has_title': ht})
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= 5:
            lat.append(dt)
    del sess
    return {
        'cpu_4t_p50_ms': round(float(np.median(lat)), 2),
        'cpu_4t_mean_ms': round(float(np.mean(lat)), 2),
        'cpu_4t_p95_ms': round(float(np.percentile(lat, 95)), 2),
        'n': len(lat),
    }


def _eval_variant(
    name: str,
    onnx_path: Path,
    role_te_raw: list[dict],
    role_te_items: list[dict],
    body_te_raw: list[dict],
    v8_vocab: dict,
    calib: dict,
    lexicon: dict,
    tokenizer,
    pad_id: int,
    fp32_ref: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    t0 = time.time()
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    lat = _bench_cpu_latency(onnx_path, role_te_raw[:65], tokenizer, pad_id, num_threads=4)

    evaluator = OnnxBundleEvaluatorV8(BUNDLE_DIR, model_path=onnx_path, num_threads=max(4, (os.cpu_count() or 4) // 2))
    te_l2, te_l1, te_y2, te_y1 = _ort_predict_role_v7_logits(evaluator, role_te_items, pad_id=pad_id)
    t2, t1, alpha = float(calib['t2']), float(calib['t1']), float(calib['alpha'])
    r_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, v8_vocab, t2=t2, t1=t1, alpha=alpha)
    oot_m = eval_oot_rejection(
        te_l2, te_l1, te_y2, v8_vocab, t2=t2, t1=t1, alpha=alpha,
        default_abstain_l2=float(calib['default_abstain_l2']),
        default_abstain_l1=float(calib['default_abstain_l1']),
        hard_floor_l2=float(calib['hard_floor_l2']),
    )

    span_thr = float(calib['span_threshold'])
    inv_cut = float(calib['max_invalid_zone_prob'])
    te_cache = _collect_ort_body_cache_v8(evaluator, body_te_raw, tokenizer, pad_id=pad_id, lexicon=lexicon, min_score_cache=span_thr)
    sp_m, sp_audit, sp_bias = _decode_and_audit_v8_bodies(
        te_cache, lexicon, span_threshold=span_thr, max_invalid_zone_prob=inv_cut, use_lexicon_hybrid=False,
    )
    del evaluator, te_cache

    drift = {'l2_max_abs_delta': 0.0, 'l1_max_abs_delta': 0.0, 'l2_mean_abs_delta': 0.0}
    if fp32_ref is not None:
        ref_l2, ref_l1 = fp32_ref
        drift = {
            'l2_max_abs_delta': round(float(np.max(np.abs(te_l2 - ref_l2))), 4),
            'l1_max_abs_delta': round(float(np.max(np.abs(te_l1 - ref_l1))), 4),
            'l2_mean_abs_delta': round(float(np.mean(np.abs(te_l2 - ref_l2))), 4),
        }

    res = {
        'variant': name,
        'onnx_mb': size_mb,
        'latency': lat,
        'logit_drift_vs_fp32': drift,
        'role_test': {**r_m, **oot_m},
        'skill_test_pure': {
            **sp_m,
            'ascii_p': sp_bias['by_script']['ascii']['p'],
            'ascii_r': sp_bias['by_script']['ascii']['r'],
            'ascii_f1': sp_bias['by_script']['ascii']['f1'],
            'cjk_p': sp_bias['by_script']['cjk_mixed']['p'],
            'cjk_r': sp_bias['by_script']['cjk_mixed']['r'],
            'cjk_f1': sp_bias['by_script']['cjk_mixed']['f1'],
            'healthcare_r': sp_bias['by_category']['healthcare_clinical']['r'],
            'finance_legal_r': sp_bias['by_category']['finance_legal']['r'],
            'construction_mep_r': sp_bias['by_category']['construction_mep']['r'],
            'business_r': sp_bias['by_category']['business']['r'],
            'hallucinations': sp_audit['verbatim_hallucination_count'],
            'negated_leaks': sp_audit['negated_clause_leak_count'],
        },
        'elapsed_sec': round(time.time() - t0, 1),
    }
    print(f'\n[QuantStudy] {name} ({size_mb} MB, p50={lat["cpu_4t_p50_ms"]}ms): Role L2={r_m["l2_acc"]}, MacroF1={r_m["l2_macro_f1"]} | Skill F1={sp_m["term_f1"]}, CJK R={sp_bias["by_script"]["cjk_mixed"]["r"]} | drift={drift["l2_max_abs_delta"]}', flush=True)
    return res, (te_l2, te_l1)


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

    with tempfile.TemporaryDirectory(prefix='xdata-quant-study-') as tmp:
        tmp_dir = Path(tmp)
        fp32_p = tmp_dir / 'fp32.onnx'
        int8_full_p = tmp_dir / 'int8_full.onnx'
        mixed_heads_p = tmp_dir / 'mixed_heads_fp32.onnx'
        mixed_top2_p = tmp_dir / 'mixed_top2_heads_fp32.onnx'

        print('[QuantStudy] Exporting FP32 ONNX...', flush=True)
        _export_fp32_onnx(base, fp32_p)
        head_excl, top2_excl, node_stats = _classify_quant_nodes(fp32_p)
        print(f'[QuantStudy] Node partition: {json.dumps(node_stats)}', flush=True)

        print('[QuantStudy] Building Full Dynamic INT8...', flush=True)
        quantize_dynamic(str(fp32_p), str(int8_full_p), op_types_to_quantize=['MatMul', 'Gemm'], weight_type=QuantType.QInt8)

        print(f'[QuantStudy] Building Mixed-Precision A (exclude {len(head_excl)} task-head nodes)...', flush=True)
        quantize_dynamic(str(fp32_p), str(mixed_heads_p), op_types_to_quantize=['MatMul', 'Gemm'], nodes_to_exclude=head_excl, weight_type=QuantType.QInt8)

        print(f'[QuantStudy] Building Mixed-Precision B (exclude {len(top2_excl)} top-2 enc + head nodes)...', flush=True)
        quantize_dynamic(str(fp32_p), str(mixed_top2_p), op_types_to_quantize=['MatMul', 'Gemm'], nodes_to_exclude=top2_excl, weight_type=QuantType.QInt8)

        # Preserve winning mixed-precision ONNX locally (gitignored)
        shutil.copy2(mixed_heads_p, BUNDLE_DIR / 'xdata_unified_v8_mixed_heads_fp32.onnx')
        shutil.copy2(mixed_top2_p, BUNDLE_DIR / 'xdata_unified_v8_mixed_top2_fp32.onnx')

        results = {'node_partition': node_stats, 'variants': {}}
        r_fp32, fp32_ref = _eval_variant('fp32', fp32_p, role_te_raw, role_te_items, body_te_raw, v8_vocab, calib, lexicon, tokenizer, pad_id, fp32_ref=None)
        results['variants']['fp32'] = r_fp32

        for key, p_model in (
            ('int8_full_dynamic', int8_full_p),
            ('mixed_int8_enc_fp32_heads', mixed_heads_p),
            ('mixed_int8_l0_9_fp32_top2_heads', mixed_top2_p),
        ):
            r_v, _ = _eval_variant(key, p_model, role_te_raw, role_te_items, body_te_raw, v8_vocab, calib, lexicon, tokenizer, pad_id, fp32_ref=fp32_ref)
            results['variants'][key] = r_v

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n[QuantStudy] Saved {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
