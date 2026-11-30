"""Export v5 unified model to a ~120MB INT8 ONNX bundle + NumPy span stage-2 heads + end-to-end calibration & Lockbox eval."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
import onnxruntime as ort
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from condenser import ZONE_DUTIES, ZONE_PREFIX, ZONE_REQ, ZONE_TITLE, build_condensed_chunks, char_zones_for_tokens, condense_job, map_condensed_span_to_raw
from infer import DEFAULT_LEXICON_JSON, DEFAULT_TAXONOMY_CSV, XDataLocalPredictor, _trim_raw_span, decode_hierarchical_role
from model import SKILL_ASSERTIONS, SKILL_ASSERT_TO_IDX, SKILL_CATEGORIES, XDataMacUnifiedModel, load_taxonomy_vocab
from paths import resolve_model_root
from train_mac import (
    BACKBONE,
    CKPT_DIR,
    DATA_DIR,
    MAX_LEN,
    calibrate_role_params,
    eval_oot_rejection,
    eval_roles_metrics,
    load_jsonl,
    prepare_body_chunks,
    prepare_role_features,
)
from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

ROOT = resolve_model_root(__file__)
BUNDLE_DIR = ROOT / 'onnx_bundle_v5'
HOLDOUT_PATH = DATA_DIR / 'decisions_backfill_test_holdout.jsonl'


class QuantizedWordEmbedding(nn.Module):
    """Per-row int8 + float16 scale word embedding (~97MB instead of ~384MB in ONNX graph)."""

    def __init__(self, emb: nn.Embedding):
        super().__init__()
        w = emb.weight.detach().cpu().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-7) / 127.0
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
        self.register_buffer('w_q', q)
        self.register_buffer('w_scale', scale.to(torch.float16))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q_sel = self.w_q[input_ids].to(torch.float32)
        s_sel = self.w_scale[input_ids].to(torch.float32)
        return q_sel * s_sel


class OnnxUnifiedWrapper(nn.Module):
    """Single-graph ONNX export wrapper for Role Head + Span Proposal (Stage 1) + Encoder Hidden States."""

    def __init__(self, base: XDataMacUnifiedModel):
        super().__init__()
        self.encoder = base.encoder
        # Replace huge FP32 embedding lookup with per-row int8+fp16 lookup
        self.encoder.embeddings.word_embeddings = QuantizedWordEmbedding(self.encoder.embeddings.word_embeddings)

        self.bio_head = base.span_head.bio_head
        self.q_proj = base.span_head.q_proj
        self.k_proj = base.span_head.k_proj
        self.rope = base.span_head.rope
        self.max_width = base.span_head.max_width
        self.gp_scale = 1.0 / (base.span_head.gp_dim ** 0.5)

        self.attn_scorer = base.role_head.attn_scorer
        self.fusion = base.role_head.fusion
        w_l2_norm = nn.functional.normalize(base.role_head.w_l2.detach().float(), dim=-1)
        w_l1_norm = nn.functional.normalize(base.role_head.w_l1.detach().float(), dim=-1)
        w_oot_norm = nn.functional.normalize(base.role_head.w_oot.detach().float(), dim=-1)
        self.register_buffer('w_l2_T', w_l2_norm.T.contiguous())
        self.register_buffer('w_l1_T', w_l1_norm.T.contiguous())
        self.register_buffer('w_oot_T', w_oot_norm.T.contiguous())
        self.register_buffer('scale_l2', base.role_head.log_scale_l2.detach().float().exp().clamp(max=64.0))
        self.register_buffer('scale_l1', base.role_head.log_scale_l1.detach().float().exp().clamp(max=64.0))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        zone_ids: torch.Tensor,
        has_title: torch.Tensor,
    ):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()

        # Role classification branch
        attn_b = attention_mask > 0
        ht_b = has_title[:, None] > 0.5
        title_mask = attn_b & (zone_ids == ZONE_TITLE) & ht_b
        body_mask = attn_b & ((zone_ids == ZONE_DUTIES) | (zone_ids == ZONE_REQ))
        has_body = body_mask.any(dim=1, keepdim=True)
        body_mask = body_mask | (attn_b & ~has_body)

        t_f = title_mask.unsqueeze(-1).float()
        v_title = ((h * t_f).sum(dim=1) / t_f.sum(dim=1).clamp(min=1.0)) * ht_b.float()

        scores = self.attn_scorer(h).masked_fill(~body_mask.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=1)
        v_body = torch.bmm(weights.transpose(1, 2), h).reshape(h.size(0), -1)
        v_cls = h[:, 0, :]

        joint = torch.cat([v_title, v_body, v_cls, has_title.float().unsqueeze(-1)], dim=-1)
        z = nn.functional.normalize(self.fusion(joint), dim=-1)

        cos_l2 = torch.matmul(z, self.w_l2_T)
        cos_l1 = torch.matmul(z, self.w_l1_T)
        cos_oot = torch.matmul(z, self.w_oot_T).max(dim=-1, keepdim=True).values

        role_l2_logits = self.scale_l2 * torch.cat([cos_l2, cos_oot], dim=-1)
        role_l1_logits = self.scale_l1 * torch.cat([cos_l1, cos_oot], dim=-1)

        # Span proposal branch
        bio_logits = self.bio_head(h)
        q = self.rope(self.q_proj(h))
        k = self.rope(self.k_proj(h))
        s_biaffine = torch.matmul(q, k.transpose(-1, -2)) * self.gp_scale

        b_start = bio_logits[..., 1] - bio_logits[..., 0]
        b_end = torch.maximum(bio_logits[..., 1], bio_logits[..., 2]) - bio_logits[..., 0]
        span_scores = s_biaffine + 0.5 * (b_start[:, :, None] + b_end[:, None, :])

        L = input_ids.size(1)
        idx = torch.arange(L, device=input_ids.device)
        diff = idx[None, :] - idx[:, None]
        tri_mask = (diff >= 0) & (diff < self.max_width)
        valid_mask = tri_mask[None, :, :] & body_mask[:, :, None] & body_mask[:, None, :]
        span_scores = span_scores.masked_fill(~valid_mask, -1e4)
        return role_l2_logits, role_l1_logits, bio_logits, span_scores, h


def _export_span_heads_npz(base: XDataMacUnifiedModel, out_path: Path):
    sh = base.span_head
    lin1 = sh.span_mlp[0]
    ln = sh.span_mlp[2]
    cat_w = nn.functional.normalize(sh.cat_weight.detach().float(), dim=-1).cpu().numpy()
    cat_scale = float(sh.cat_log_scale.detach().float().exp().clamp(max=64.0).item())
    np.savez(
        out_path,
        width_emb=sh.width_emb.weight.detach().float().cpu().numpy(),
        zone_emb=sh.zone_emb.weight.detach().float().cpu().numpy(),
        clause_assert_emb=sh.clause_assert_emb.weight.detach().float().cpu().numpy(),
        mlp_weight=lin1.weight.detach().float().cpu().numpy(),
        mlp_bias=lin1.bias.detach().float().cpu().numpy(),
        ln_weight=ln.weight.detach().float().cpu().numpy(),
        ln_bias=ln.bias.detach().float().cpu().numpy(),
        cat_weight_norm=cat_w,
        cat_scale=np.array([cat_scale], dtype=np.float32),
        assert_weight=sh.assert_head.weight.detach().float().cpu().numpy(),
        assert_bias=sh.assert_head.bias.detach().float().cpu().numpy(),
    )


def _numpy_span_details(
    h_row: np.ndarray,
    s_idx: np.ndarray,
    e_idx: np.ndarray,
    zones_arr: np.ndarray,
    ca_arr: np.ndarray,
    sp_weights: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy equivalent of FactorizedSpanHead.forward_span_details for K candidate spans."""
    L, D = h_row.shape
    cumsum = np.concatenate([np.zeros((1, D), dtype=np.float32), np.cumsum(h_row, axis=0)], axis=0)
    h_s = h_row[s_idx]
    h_e = h_row[e_idx]
    lengths = np.maximum(1, e_idx - s_idx + 1)[:, None].astype(np.float32)
    h_mean = (cumsum[e_idx + 1] - cumsum[s_idx]) / lengths

    left_s = np.maximum(0, s_idx - 6)
    left_e = s_idx
    h_left = (cumsum[left_e] - cumsum[left_s]) / np.maximum(1, left_e - left_s)[:, None].astype(np.float32)

    right_s = np.minimum(L, e_idx + 1)
    right_e = np.minimum(L, e_idx + 7)
    h_right = (cumsum[right_e] - cumsum[right_s]) / np.maximum(1, right_e - right_s)[:, None].astype(np.float32)

    widths = np.clip(e_idx - s_idx, 0, sp_weights['width_emb'].shape[0] - 1)
    w_emb = sp_weights['width_emb'][widths]
    z_emb = sp_weights['zone_emb'][np.clip(zones_arr, 0, 3)]
    ca_emb = sp_weights['clause_assert_emb'][np.clip(ca_arr, 0, 2)]

    x = np.concatenate([h_s, h_e, h_mean, h_left, h_right, w_emb, z_emb, ca_emb], axis=-1).astype(np.float32)
    z = x @ sp_weights['mlp_weight'].T + sp_weights['mlp_bias']
    # Exact GELU
    from scipy.special import erf
    z = 0.5 * z * (1.0 + erf(z / np.sqrt(2.0)))
    # LayerNorm
    mean = z.mean(axis=-1, keepdims=True)
    var = z.var(axis=-1, keepdims=True)
    feat = ((z - mean) / np.sqrt(var + 1e-5)) * sp_weights['ln_weight'] + sp_weights['ln_bias']

    feat_norm = feat / np.maximum(1e-12, np.linalg.norm(feat, axis=-1, keepdims=True))
    cat_logits = float(sp_weights['cat_scale'][0]) * (feat_norm @ sp_weights['cat_weight_norm'].T)
    assert_logits = feat @ sp_weights['assert_weight'].T + sp_weights['assert_bias']
    return cat_logits, assert_logits


class OnnxBundleEvaluator:
    def __init__(self, bundle_dir: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(bundle_dir / 'xdata_unified_v5_int8.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
        self.sp_weights = dict(np.load(bundle_dir / 'span_heads.npz'))

    def run_batch(self, ids: np.ndarray, mask: np.ndarray, zones: np.ndarray, has_title: np.ndarray):
        return self.sess.run(
            None,
            {
                'input_ids': ids.astype(np.int64),
                'attention_mask': mask.astype(np.int64),
                'zone_ids': zones.astype(np.int64),
                'has_title': has_title.astype(np.float32),
            },
        )


def _ort_predict_role_logits(evaluator: OnnxBundleEvaluator, items: list[dict], pad_id: int = 1):
    from train_mac import collate_role_batch
    l2_all, l1_all, y2_all, y1_all = [], [], [], []
    for off in range(0, len(items), 32):
        ids, mask, zones, ht, y2, y1 = collate_role_batch(items[off:off + 32], pad_id=pad_id)
        l2_o, l1_o, _, _, _ = evaluator.run_batch(ids.numpy(), mask.numpy(), zones.numpy(), ht.numpy())
        l2_all.append(l2_o); l1_all.append(l1_o)
        y2_all.append(y2.numpy()); y1_all.append(y1.numpy())
    return np.concatenate(l2_all), np.concatenate(l1_all), np.concatenate(y2_all), np.concatenate(y1_all)


def _ort_eval_body_span(evaluator: OnnxBundleEvaluator, raw_rows: list[dict], tokenizer, lexicon: dict, span_thr: float = -0.30, max_rows: int | None = None) -> dict:
    excluded = set(lexicon.get('excluded_non_skills') or ())
    pos_lex = lexicon.get('positive_skills') or {}
    pad_id = int(tokenizer.pad_token_id or 1)
    tp = fp = fn = exact_tp = 0
    asrt_hits = asrt_total = 0

    rows = raw_rows[:max_rows] if max_rows else raw_rows
    for r in rows:
        chunks = build_condensed_chunks(r.get('title'), r['body'], r.get('company_name'), max_body_chars=7200, chunk_char_limit=520, max_chunks=9)
        gold_norm: dict[tuple[str, str], int] = {}
        for sp in (r.get('skills') or ()):
            key = (normalize(sp['term']), sp.get('skill_category', 'other'))
            gold_norm[key] = SKILL_ASSERT_TO_IDX.get(sp.get('assertion', 'mentioned'), 2)

        pred_list = []
        seen_pred = set()
        for c in chunks:
            enc = tokenizer(c['condensed_text'], truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
            ids = np.array([enc['input_ids']], dtype=np.int64)
            mask = np.ones_like(ids, dtype=np.int64)
            offsets = enc['offset_mapping']
            zones_l = char_zones_for_tokens(offsets, c['segments'], has_title=c['has_title'])
            zones = np.array([zones_l], dtype=np.int64)
            ht = np.array([float(c['has_title'])], dtype=np.float32)
            _, _, _, sp_scores, h_out = evaluator.run_batch(ids, mask, zones, ht)

            L = min(len(offsets), sp_scores.shape[1])
            cand = []
            for i in range(L):
                ts_i, te_i = offsets[i]
                if te_i <= ts_i or zones_l[i] not in (ZONE_DUTIES, ZONE_REQ):
                    continue
                row_sc = sp_scores[0, i]
                for j in range(i, min(L, i + 14)):
                    if zones_l[j] not in (ZONE_DUTIES, ZONE_REQ):
                        continue
                    sc = float(row_sc[j])
                    if sc < span_thr:
                        continue
                    ts_j, te_j = offsets[j]
                    if te_j <= ts_j:
                        continue
                    mapped = map_condensed_span_to_raw(c['segments'], ts_i, te_j)
                    if mapped is None:
                        continue
                    rs, re_i, ca_s = mapped
                    rs, re_i = _trim_raw_span(r['body'], rs, re_i)
                    if re_i <= rs:
                        continue
                    sub = r['body'][rs:re_i]
                    if not (2 <= len(sub) <= 80):
                        continue
                    cand.append((sc, i, j, rs, re_i, zones_l[i], SKILL_ASSERT_TO_IDX.get(ca_s, 2)))
            cand.sort(key=lambda x: -x[0])
            chosen = []
            for item in cand[:150]:
                _, _, _, rs, re_i, _, _ = item
                if any(not (re_i <= cs or rs >= ce) for _, _, _, cs, ce, _, _ in chosen):
                    continue
                chosen.append(item)
                if len(chosen) >= 24:
                    break
            if not chosen:
                continue
            s_idx = np.array([x[1] for x in chosen], dtype=np.int64)
            e_idx = np.array([x[2] for x in chosen], dtype=np.int64)
            z_idx = np.array([x[5] for x in chosen], dtype=np.int64)
            ca_idx = np.array([x[6] for x in chosen], dtype=np.int64)
            cat_l, asrt_l = _numpy_span_details(h_out[0], s_idx, e_idx, z_idx, ca_idx, evaluator.sp_weights)
            for k, (_, _, _, rs, re_i, _, _) in enumerate(chosen):
                term = r['body'][rs:re_i]
                nt = normalize(term)
                if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                cat = SKILL_CATEGORIES[int(cat_l[k].argmax())]
                if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CATEGORIES:
                    cat = pos_lex[nt]['skill_category']
                asrt = int(asrt_l[k].argmax())
                if (nt, asrt) not in seen_pred:
                    seen_pred.add((nt, asrt))
                    pred_list.append((nt, cat, asrt))

        gold_terms = {k[0] for k in gold_norm}
        pred_terms = {p[0] for p in pred_list}
        tp += len(gold_terms & pred_terms)
        fp += len(pred_terms - gold_terms)
        fn += len(gold_terms - pred_terms)

        gold_tc = set(gold_norm.keys())
        pred_tc = {(p[0], p[1]) for p in pred_list}
        exact_tp += len(gold_tc & pred_tc)
        for p in pred_list:
            if (p[0], p[1]) in gold_norm:
                asrt_total += 1
                if p[2] == gold_norm[(p[0], p[1])]:
                    asrt_hits += 1

    p = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        'term_p': round(p, 4),
        'term_r': round(rec, 4),
        'term_f1': round(2 * p * rec / max(1e-9, p + rec), 4),
        'matched_assert_acc': round(asrt_hits / max(1, asrt_total), 4),
    }


def _eval_holdout_backfill(evaluator: OnnxBundleEvaluator | None, v4_pred: XDataLocalPredictor | None, tokenizer, vocab: dict, holdout_rows: list[dict], calib: dict):
    """Compare v4 qnnpack vs v5 ONNX strictly on held-out newly backfilled test decisions."""
    if not holdout_rows:
        return {}
    pad_id = int(tokenizer.pad_token_id or 1)
    # Build role items directly
    items = []
    for r in holdout_rows:
        cond = condense_job(r['title'], r['body'], max_body_chars=2400)
        enc = tokenizer(cond['condensed_text'], truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
        zones = char_zones_for_tokens(enc['offset_mapping'], cond['segments'], has_title=cond['has_title'])
        items.append({
            'ids': enc['input_ids'],
            'zones': zones,
            'has_title': cond['has_title'],
            'body_toks': sum(1 for z in zones if z in (ZONE_DUTIES, ZONE_REQ)),
            'y_l2': len(vocab['l2_labels']) if r['role_id'] == 'unknown' else vocab['l2_to_idx'][r['role_id']],
            'y_l1': len(vocab['l1_labels']) if r['role_id'] == 'unknown' else vocab['l1_to_idx'][r['role_family']],
            'role_id': r['role_id'],
            'length': len(enc['input_ids']),
        })

    out = {}
    if evaluator is not None:
        l2_v5, l1_v5, y2, y1 = _ort_predict_role_logits(evaluator, items, pad_id=pad_id)
        out['v5_onnx_in_tax'] = eval_roles_metrics(l2_v5, l1_v5, y2, y1, vocab, t2=calib['t2'], t1=calib['t1'], alpha=calib['alpha'])
        out['v5_onnx_oot'] = eval_oot_rejection(
            l2_v5, l1_v5, y2, vocab, t2=calib['t2'], t1=calib['t1'], alpha=calib['alpha'],
            default_abstain_l2=calib['default_abstain_l2'], default_abstain_l1=calib['default_abstain_l1'], hard_floor_l2=calib['hard_floor_l2'],
        )
    if v4_pred is not None:
        v4_correct = v4_pos = v4_oot_ok = v4_oot_tot = 0
        for r in holdout_rows:
            res = v4_pred.predict(r['title'], r['body'])
            pred_id = res['job_classification']['role_id']
            if r['role_id'] == 'unknown':
                v4_oot_tot += 1
                v4_oot_ok += int(pred_id == 'unknown')
            else:
                v4_pos += 1
                v4_correct += int(pred_id == r['role_id'])
        out['v4_qnnpack_pos_acc'] = round(v4_correct / max(1, v4_pos), 4)
        out['v4_qnnpack_pos_n'] = v4_pos
        out['v4_qnnpack_oot_recall'] = round(v4_oot_ok / max(1, v4_oot_tot), 4)
        out['v4_qnnpack_oot_n'] = v4_oot_tot
    return out


def main():
    t0 = time.time()
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8'))
    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)

    ckpt_path = CKPT_DIR / 'xdata_unified_fp32_v5.pt'
    if not ckpt_path.exists():
        ckpt_path = CKPT_DIR / 'xdata_unified_fp32.pt'

    base = XDataMacUnifiedModel(BACKBONE, num_l2=len(vocab['l2_labels']), num_l1=len(vocab['l1_labels']))
    base.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True), strict=True)
    base.eval()

    wrapper = OnnxUnifiedWrapper(base).cpu().eval()
    fp32_onnx = BUNDLE_DIR / 'xdata_unified_v5_fp32.onnx'
    int8_onnx = BUNDLE_DIR / 'xdata_unified_v5_int8.onnx'

    d_ids = torch.ones((2, 16), dtype=torch.long)
    d_mask = torch.ones((2, 16), dtype=torch.long)
    d_zones = torch.full((2, 16), ZONE_DUTIES, dtype=torch.long)
    d_zones[:, 1:4] = ZONE_TITLE
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)

    print(f'[ExportONNX] Exporting {ckpt_path.name} -> {fp32_onnx.name}...', flush=True)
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

    # Parity check FP32 PyTorch wrapper vs FP32 ONNX (different batch/seq sizes)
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
        print(f'  [Parity FP32] {name}: max_abs_diff={diff:.6f}')
        assert diff < 1e-3, f'Parity mismatch for {name}: {diff}'

    print(f'[ExportONNX] Dynamic INT8 quantizing -> {int8_onnx.name}...', flush=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        op_types_to_quantize=['MatMul', 'Gemm'],
        weight_type=QuantType.QInt8,
    )
    fp32_onnx.unlink()  # Keep bundle clean (INT8 + span_heads + tokenizer + manifest)

    _export_span_heads_npz(base, BUNDLE_DIR / 'span_heads.npz')
    shutil.copy2(tok_dir / 'tokenizer.json', BUNDLE_DIR / 'tokenizer.json')

    print(f'[ExportONNX] INT8 ONNX size = {int8_onnx.stat().st_size / (1024 * 1024):.2f} MB', flush=True)

    # Calibrate & Evaluate ONNX INT8 end-to-end
    evaluator = OnnxBundleEvaluator(BUNDLE_DIR)
    role_rows = load_jsonl(DATA_DIR / 'roles_stratified.jsonl')
    body_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    role_splits = prepare_role_features(role_rows, tokenizer, vocab, max_len=MAX_LEN)

    va_l2, va_l1, va_y2, _ = _ort_predict_role_logits(evaluator, role_splits['val'], pad_id=pad_id)
    t2, t1, alpha, dl2, dl1, fl2 = calibrate_role_params(va_l2, va_l1, va_y2, vocab)

    body_va_raw = [r for r in body_rows if r['split'] == 'val']
    body_te_raw = [r for r in body_rows if r['split'] == 'test']

    best_thr, best_f1 = 0.0, -1.0
    for thr in (-0.45, -0.30, -0.15, 0.0, 0.15):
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
        'skill_categories': list(SKILL_CATEGORIES),
        'model_name': 'xdata-unified-onnx-v5',
        'version': 'v5',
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
    (BUNDLE_DIR / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    (CKPT_DIR / 'calibration.json').write_text(json.dumps(calib_cfg, indent=2), encoding='utf-8')

    te_l2, te_l1, te_y2, te_y1 = _ort_predict_role_logits(evaluator, role_splits['test'], pad_id=pad_id)
    role_te_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'])
    oot_te_m = eval_oot_rejection(
        te_l2, te_l1, te_y2, vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'],
        default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
    )
    body_te_m = _ort_eval_body_span(evaluator, body_te_raw, tokenizer, lexicon, span_thr=calib_cfg['span_threshold'])

    holdout_m = {}
    if HOLDOUT_PATH.exists():
        holdout_rows = load_jsonl(HOLDOUT_PATH)
        v4_pred = XDataLocalPredictor(CKPT_DIR, use_int8=True) if (CKPT_DIR / 'xdata_unified_int8_qnnpack_v4.pt').exists() else None
        if v4_pred is None and (CKPT_DIR / 'xdata_unified_int8_qnnpack.pt').exists():
            v4_pred = XDataLocalPredictor(CKPT_DIR, use_int8=True)
        holdout_m = _eval_holdout_backfill(evaluator, v4_pred, tokenizer, vocab, holdout_rows, calib_cfg)

    report = {
        'model': 'xdata-unified-onnx-v5',
        'onnx_int8_mb': round(int8_onnx.stat().st_size / (1024 * 1024), 2),
        'calibration': calib_cfg,
        'lockbox_role_int8_onnx': role_te_m,
        'lockbox_oot_int8_onnx': oot_te_m,
        'lockbox_body_neural_int8_onnx': body_te_m,
        'decisions_backfill_holdout': holdout_m,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (CKPT_DIR / 'metrics_report_v5_onnx.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== v5 INT8 ONNX Report ===')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
