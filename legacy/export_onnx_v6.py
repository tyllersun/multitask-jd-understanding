"""Export v6 unified model (24 OOT prototypes) to INT8 ONNX bundle + calibrate & compare v5 vs v6 across all 3 benchmarks."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

from condenser import ZONE_DUTIES, ZONE_TITLE
from export_onnx import (
    HOLDOUT_PATH,
    OnnxBundleEvaluator,
    OnnxUnifiedWrapper,
    _eval_holdout_backfill,
    _export_span_heads_npz,
    _ort_eval_body_span,
    _ort_predict_role_logits,
)
from infer import DEFAULT_LEXICON_JSON, DEFAULT_TAXONOMY_CSV
from model import SKILL_CATEGORIES, DualZoneRoleHead, XDataMacUnifiedModel, load_taxonomy_vocab
from train_mac import (
    BACKBONE,
    CKPT_DIR,
    DATA_DIR,
    MAX_LEN,
    calibrate_role_params,
    eval_oot_rejection,
    eval_roles_metrics,
    load_jsonl,
    prepare_role_features,
)
from train_v6 import NUM_OOT_PROTOS_V6
from xdata_pipeline.cleaning import local_unified_onnx, role_classification

BUNDLE_V5_DIR = ROOT / 'onnx_bundle_v5'
BUNDLE_V6_DIR = ROOT / 'onnx_bundle_v6'
YELLOW_HARD_TEST_PATH = DATA_DIR / 'decisions_yellow_hard_test_v6.jsonl'

VERIFIED_V5_YELLOW_HARD_TEST = {
    'total_n': 1668,
    'gold90': {
        'pos_n': 753, 'pos_top1_acc': 0.5923, 'pos_green_cov': 0.1288, 'pos_green_prec': 0.8144, 'pos_false_red': 1,
        'oot_n': 290, 'oot_red_catch_rate': 0.0310, 'oot_false_green': 4,
    },
    'silver85': {
        'pos_n': 419, 'pos_top1_acc': 0.4916, 'pos_green_cov': 0.1122, 'pos_green_prec': 0.8298, 'pos_false_red': 3,
        'oot_n': 206, 'oot_red_catch_rate': 0.0340, 'oot_false_green': 8,
    },
}


def evaluate_yellow_hard_test_batched(bundle_dir: Path, rows: list[dict], batch_size: int = 64) -> dict:
    os.environ['XDATA_CLEANING_GATE_THREADS'] = str(max(2, os.cpu_count() or 2))
    m = local_unified_onnx.UnifiedOnnxCascade(bundle_dir)
    valid_tax = role_classification.taxonomy().families

    l2_labels = m.vocab['l2_labels']
    l1_labels = m.vocab['l1_labels']
    parent_l1_idx = m.vocab['parent_l1_idx']
    num_l2 = len(l2_labels)
    num_l1 = len(l1_labels)
    t2 = max(0.05, float(m.calib.get('t2', 1.0)))
    t1 = max(0.05, float(m.calib.get('t1', 1.0)))
    alpha = float(m.calib.get('alpha', 0.5))

    green_l2_min = float(m.role_thr.get('green_l2_min', 0.78))
    green_l1_min = float(m.role_thr.get('green_l1_min', 0.88))
    green_l1_paired_l2_min = float(m.role_thr.get('green_l1_paired_l2_min', 0.62))
    green_margin_min = float(m.role_thr.get('green_margin_min', 0.15))
    green_oot_max = float(m.role_thr.get('green_oot_max', 0.20))
    red_oot_min = float(m.role_thr.get('red_oot_min', 0.72))
    red_l2_max = float(m.role_thr.get('red_l2_max', 0.25))

    stats = Counter()
    confusions = Counter()

    for off in range(0, len(rows), batch_size):
        batch = rows[off:off + batch_size]
        plans = [role_classification.plan(r['title'], r['body']) for r in batch]
        conds = [local_unified_onnx._condense_for_role(r['title'], r['body'], max_body_chars=2400) for r in batch]
        encs = m.tokenizer.encode_batch([c['condensed_text'] for c in conds])
        bsz = len(encs)
        max_seq = max((len(e.ids) for e in encs), default=1)
        ids = np.full((bsz, max_seq), 1, dtype=np.int64)
        mask = np.zeros((bsz, max_seq), dtype=np.int64)
        zones = np.zeros((bsz, max_seq), dtype=np.int64)
        ht = np.zeros((bsz,), dtype=np.float32)

        for bi, (enc, cond) in enumerate(zip(encs, conds)):
            ln = len(enc.ids)
            ids[bi, :ln] = enc.ids
            mask[bi, :ln] = enc.attention_mask
            z_list = local_unified_onnx._char_zones_for_tokens(enc.offsets, cond['segments'], has_title=cond['has_title'])
            zones[bi, :min(ln, len(z_list))] = z_list[:ln]
            ht[bi] = float(cond['has_title'])

        l2_raw, l1_raw, _, _, _ = m.session.run(
            None,
            {'input_ids': ids, 'attention_mask': mask, 'zone_ids': zones, 'has_title': ht},
        )

        for bi, (r, plan) in enumerate(zip(batch, plans)):
            s2 = l2_raw[bi] / t2
            s1 = l1_raw[bi] / t1
            p2 = local_unified_onnx._softmax(s2)
            p1 = local_unified_onnx._softmax(s1)

            lp2 = s2 - np.log(np.exp(s2 - s2.max()).sum()) - s2.max()
            lp1 = s1 - np.log(np.exp(s1 - s1.max()).sum()) - s1.max()
            parent_ext = np.asarray(list(parent_l1_idx) + ([num_l1] if len(s2) == num_l2 + 1 else []), dtype=np.int64)
            joint = lp2 + alpha * lp1[parent_ext]

            best_overall = int(joint.argmax())
            best_l2 = int(joint[:num_l2].argmax())
            best_l1 = int(parent_l1_idx[best_l2])

            p2_in = p2[:num_l2]
            l2_conf = float(p2_in[best_l2])
            if len(p2_in) > 1:
                top2 = np.argpartition(p2_in, -2)[-2:]
                runner_up = float(p2_in[top2[0]] if top2[1] == best_l2 else p2_in[top2[1]] if top2[0] == best_l2 else max(p2_in[top2[0]], p2_in[top2[1]]))
            else:
                runner_up = 0.0
            margin = l2_conf - runner_up
            l1_conf = float(p1[best_l1])
            oot_prob = float(p2[num_l2]) if len(p2) > num_l2 else 0.0
            pred_role = l2_labels[best_l2]

            allowed_clean = {opt for opt in (plan.options or ()) if opt not in ('other', 'unknown')}
            route = 'fallback_gemini'
            raw_role = pred_role
            if pred_role in valid_tax and best_overall != num_l2 and oot_prob < green_oot_max:
                in_shortlist = (not allowed_clean) or (pred_role in allowed_clean) or (l2_conf >= 0.85)
                high_l2 = l2_conf >= green_l2_min
                high_hier = l1_conf >= green_l1_min and l2_conf >= green_l1_paired_l2_min and margin >= green_margin_min
                if in_shortlist and (high_l2 or high_hier):
                    route = 'local_accept'
            if route == 'fallback_gemini' and ((best_overall == num_l2 and oot_prob >= red_oot_min and l2_conf < red_l2_max) or oot_prob >= 0.85):
                route = 'local_abstain_unknown'
                raw_role = 'unknown'

            gold = r['role_id']
            is_oot = gold == 'unknown'
            tier = 'gold90' if r['teacher_confidence'] >= 0.90 else 'silver85'

            stats['all_total'] += 1
            stats[f'all_route_{route}'] += 1
            if not is_oot:
                for tk in ('all', tier):
                    stats[f'{tk}_pos_total'] += 1
                    if pred_role == gold:
                        stats[f'{tk}_pos_top1_ok'] += 1
                    if route == 'local_accept':
                        stats[f'{tk}_pos_green'] += 1
                        if pred_role == gold:
                            stats[f'{tk}_pos_green_ok'] += 1
                    elif route == 'local_abstain_unknown':
                        stats[f'{tk}_pos_false_red'] += 1
                if pred_role != gold:
                    confusions[f'{gold}->{pred_role}'] += 1
            else:
                for tk in ('all', tier):
                    stats[f'{tk}_oot_total'] += 1
                    if route == 'local_abstain_unknown':
                        stats[f'{tk}_oot_red_ok'] += 1
                    elif route == 'local_accept':
                        stats[f'{tk}_oot_false_green'] += 1

    out = {
        'total_n': stats['all_total'],
        'autonomous_resolved_rate': round((stats['all_route_local_accept'] + stats['all_route_local_abstain_unknown']) / max(1, stats['all_total']), 4),
        'yellow_fallback_rate': round(stats['all_route_fallback_gemini'] / max(1, stats['all_total']), 4),
        'top10_confusions': confusions.most_common(10),
    }
    for tk in ('all', 'gold90', 'silver85'):
        pt = stats[f'{tk}_pos_total']
        gt = stats[f'{tk}_pos_green']
        ot = stats[f'{tk}_oot_total']
        out[tk] = {
            'pos_n': pt,
            'pos_top1_acc': round(stats[f'{tk}_pos_top1_ok'] / max(1, pt), 4),
            'pos_green_cov': round(gt / max(1, pt), 4),
            'pos_green_prec': round(stats[f'{tk}_pos_green_ok'] / max(1, gt), 4),
            'pos_false_red': stats[f'{tk}_pos_false_red'],
            'oot_n': ot,
            'oot_red_catch_rate': round(stats[f'{tk}_oot_red_ok'] / max(1, ot), 4),
            'oot_false_green': stats[f'{tk}_oot_false_green'],
        }
    return out


def main():
    t0 = time.time()
    BUNDLE_V6_DIR.mkdir(parents=True, exist_ok=True)
    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8'))
    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    ckpt_path = CKPT_DIR / 'xdata_unified_fp32_v6.pt'
    num_l2 = len(vocab['l2_labels'])
    num_l1 = len(vocab['l1_labels'])
    base = XDataMacUnifiedModel(BACKBONE, num_l2=num_l2, num_l1=num_l1)
    base.role_head = DualZoneRoleHead(
        hidden_size=base.encoder.config.hidden_size,
        num_l2=num_l2,
        num_l1=num_l1,
        num_oot_protos=NUM_OOT_PROTOS_V6,
    )
    base.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True), strict=True)
    base.eval()

    wrapper = OnnxUnifiedWrapper(base).cpu().eval()
    fp32_onnx = BUNDLE_V6_DIR / 'xdata_unified_v5_fp32.onnx'
    int8_onnx = BUNDLE_V6_DIR / 'xdata_unified_v5_int8.onnx'

    d_ids = torch.ones((2, 16), dtype=torch.long)
    d_mask = torch.ones((2, 16), dtype=torch.long)
    d_zones = torch.full((2, 16), ZONE_DUTIES, dtype=torch.long)
    d_zones[:, 1:4] = ZONE_TITLE
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)

    print(f'[ExportONNX-v6] Exporting {ckpt_path.name} -> {fp32_onnx.name}...', flush=True)
    torch.onnx.export(
        wrapper,
        (d_ids, d_mask, d_zones, d_ht),
        str(fp32_onnx),
        input_names=['input_ids', 'attention_mask', 'zone_ids', 'has_title'],
        output_names=['role_l2_logits', 'role_l1_logits', 'bio_logits', 'span_scores', 'hidden_states'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'seq'},
            'attention_mask': {0: 'batch', 1: 'seq'},
            'zone_ids': {0: 'batch', 1: 'seq'},
            'has_title': {0: 'batch'},
            'role_l2_logits': {0: 'batch'},
            'role_l1_logits': {0: 'batch'},
            'bio_logits': {0: 'batch', 1: 'seq'},
            'span_scores': {0: 'batch', 1: 'seq', 2: 'seq2'},
            'hidden_states': {0: 'batch', 1: 'seq'},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    with torch.no_grad():
        t_ids = torch.randint(0, 5000, (3, 37), dtype=torch.long)
        t_mask = torch.ones((3, 37), dtype=torch.long)
        t_mask[2, 25:] = 0
        t_zones = torch.full((3, 37), ZONE_DUTIES, dtype=torch.long)
        t_zones[:, :4] = ZONE_TITLE
        t_ht = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        py_outs = wrapper(t_ids, t_mask, t_zones, t_ht)
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), providers=['CPUExecutionProvider'])
    ort_outs = sess_fp32.run(None, {'input_ids': t_ids.numpy(), 'attention_mask': t_mask.numpy(), 'zone_ids': t_zones.numpy(), 'has_title': t_ht.numpy()})
    for name, pt_t, onx_a in zip(['l2', 'l1', 'bio', 'span', 'h'], py_outs, ort_outs):
        diff = float(np.max(np.abs(pt_t.numpy() - onx_a)))
        print(f'  [Parity FP32] {name}: max_abs_diff={diff:.6f}', flush=True)
        assert diff < 1e-3, f'Parity mismatch for {name}: {diff}'

    print(f'[ExportONNX-v6] Dynamic INT8 quantizing -> {int8_onnx.name}...', flush=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        op_types_to_quantize=['MatMul', 'Gemm'],
        weight_type=QuantType.QInt8,
    )
    fp32_onnx.unlink()

    _export_span_heads_npz(base, BUNDLE_V6_DIR / 'span_heads.npz')
    shutil.copy2(tok_dir / 'tokenizer.json', BUNDLE_V6_DIR / 'tokenizer.json')
    print(f'[ExportONNX-v6] INT8 ONNX size = {int8_onnx.stat().st_size / (1024 * 1024):.2f} MB', flush=True)

    evaluator = OnnxBundleEvaluator(BUNDLE_V6_DIR)
    role_rows = load_jsonl(DATA_DIR / 'roles_stratified_v6.jsonl')
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    role_splits = prepare_role_features(role_rows, tokenizer, vocab, max_len=MAX_LEN)

    va_l2, va_l1, va_y2, _ = _ort_predict_role_logits(evaluator, role_splits['val'], pad_id=pad_id)
    t2, t1, alpha, dl2, dl1, fl2 = calibrate_role_params(va_l2, va_l1, va_y2, vocab)

    body_va_raw = [r for r in body_rows if r['split'] == 'val']
    body_te_raw = [r for r in body_rows if r['split'] == 'test']

    best_thr, best_f1 = -0.30, -1.0
    for thr in (-0.45, -0.30, -0.15, 0.0):
        m_va = _ort_eval_body_span(evaluator, body_va_raw[:250], tokenizer, lexicon, span_thr=thr)
        if m_va['term_f1'] > best_f1:
            best_f1 = m_va['term_f1']
            best_thr = thr

    calib_cfg = {
        'backbone': BACKBONE,
        'max_len': MAX_LEN,
        't2': round(t2, 4),
        't1': round(t1, 4),
        'alpha': round(alpha, 4),
        'default_abstain_l2': dl2,
        'default_abstain_l1': dl1,
        'hard_floor_l2': fl2,
        'span_threshold': round(best_thr, 2),
    }

    manifest = {
        'model_name': 'xdata-unified-onnx-v6',
        'skill_categories': list(SKILL_CATEGORIES),
        'version': 'v6',
        'num_oot_protos': NUM_OOT_PROTOS_V6,
        'calibration': calib_cfg,
        'conservative_role_thresholds': {
            'green_l2_min': 0.78,
            'green_l1_min': 0.88,
            'green_l1_paired_l2_min': 0.62,
            'green_margin_min': 0.15,
            'green_oot_max': 0.20,
            'red_oot_min': 0.72,
            'red_l2_max': 0.25,
        },
        'conservative_body_thresholds': {
            'zero_skill_max_bio_prob': 0.08,
            'zero_skill_max_span_prob': 0.22,
            'settle_min_span_prob': 0.82,
            'grey_zone_min_span_prob': 0.32,
        },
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
    (BUNDLE_V6_DIR / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    (CKPT_DIR / 'calibration_v6.json').write_text(json.dumps(calib_cfg, indent=2), encoding='utf-8')

    te_l2, te_l1, te_y2, te_y1 = _ort_predict_role_logits(evaluator, role_splits['test'], pad_id=pad_id)
    role_te_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'])
    oot_te_m = eval_oot_rejection(
        te_l2, te_l1, te_y2, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'],
        default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
    )
    body_te_m = _ort_eval_body_span(evaluator, body_te_raw, tokenizer, lexicon, span_thr=calib_cfg['span_threshold'])

    holdout_v5_m = _eval_holdout_backfill(evaluator, None, tokenizer, vocab, load_jsonl(HOLDOUT_PATH), calib_cfg) if HOLDOUT_PATH.exists() else {}

    yellow_rows = load_jsonl(YELLOW_HARD_TEST_PATH)
    print(f'[ExportONNX-v6] Benchmarking v6 on {len(yellow_rows)} Yellow-Zone Hard Test rows (batched)...', flush=True)
    yellow_v5_res = evaluate_yellow_hard_test_batched(BUNDLE_V5_DIR, yellow_rows) if (BUNDLE_V5_DIR / 'xdata_unified_v5_int8.onnx').exists() else VERIFIED_V5_YELLOW_HARD_TEST
    yellow_v6_res = evaluate_yellow_hard_test_batched(BUNDLE_V6_DIR, yellow_rows)

    report = {
        'model': 'xdata-unified-onnx-v6',
        'onnx_int8_mb': round(int8_onnx.stat().st_size / (1024 * 1024), 2),
        'calibration': calib_cfg,
        'lockbox_role_int8_onnx': role_te_m,
        'lockbox_oot_int8_onnx': oot_te_m,
        'lockbox_body_neural_int8_onnx': body_te_m,
        'step1_decisions_backfill_holdout_v6': holdout_v5_m,
        'step3_yellow_hard_holdout_v5': yellow_v5_res,
        'step3_yellow_hard_holdout_v6': yellow_v6_res,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (CKPT_DIR / 'metrics_report_v6_onnx.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== v6 INT8 ONNX Report ===')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
