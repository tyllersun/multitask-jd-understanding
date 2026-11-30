"""Export V8 unified model (job-role-v4 81 roles + 17-class skills) to INT8 ONNX with:
1. Risk-Coverage Optimization (maximizes safe autonomous coverage under bounded Green/Red error risk).
2. Unseen-Company Holdout evaluation (0% company template leakage).
3. New-18 vs Old-63 role accuracy + Short (<=256) vs Long (>256) role accuracy.
4. Per-Category (all 17 categories), Script (CJK vs ASCII), and Platform (104/Cake/LinkedIn) Skill Recall Audit.
5. Zero-Hallucination & Negated-Clause Leak Audit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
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

from export_onnx import HOLDOUT_PATH
from export_onnx_v7 import (
    OnnxBundleEvaluatorV7,
    OnnxUnifiedWrapperV7,
    _clause_spans,
    _collate_raw_infer_batch,
    _export_span_heads_v7_npz,
    _negated_char_ranges,
    _numpy_span_details_v7,
    _ort_predict_role_v7_logits,
    _softmax,
    calibrate_role_params_v7,
)
from infer import DEFAULT_TAXONOMY_CSV, _trim_raw_span
from model import SKILL_ASSERTIONS, load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from raw_chunker import (
    MAX_SPAN_WIDTH_V7,
    MAX_WINDOW_TOKENS_V7,
    MAX_WINDOWS_V7,
    NUM_LATENT_ZONES,
    pack_raw_jobs_batch,
    _char_to_token_span,
)
from train_mac import BACKBONE, CKPT_DIR, DATA_DIR, eval_oot_rejection, eval_roles_metrics, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v8 import (
    BODIES_V8_PATH,
    LEXICON_V8_PATH,
    ROLES_V8_PATH,
    V4_TAX_CSV_PATH,
    V4_TAX_JSON_PATH,
    prepare_role_v8_items,
)
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8, SKILL_CAT_V8_TO_IDX
from xdata_pipeline.cleaning import body_rules, role_classification
from xdata_pipeline.cleaning.contracts import NEGATION, _has_amazon_aws_evidence, normalize, positive_clause
from condenser import _EXTRA_NEGATION_RE

BUNDLE_V8_DIR = ROOT / 'onnx_bundle_v8'


class OnnxBundleEvaluatorV8(OnnxBundleEvaluatorV7):
    def __init__(self, bundle_dir: Path, *, num_threads: int = 4, model_path: Path | None = None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, num_threads)
        self.sess = ort.InferenceSession(str(model_path or bundle_dir / 'xdata_unified_v8_int8.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
        self.sp_weights = dict(np.load(bundle_dir / 'span_heads.npz'))
        self.manifest = json.loads((bundle_dir / 'model_manifest.json').read_text(encoding='utf-8')) if (bundle_dir / 'model_manifest.json').exists() else {}


def _eval_risk_coverage_thresholds(
    l2_raw: np.ndarray,
    l1_raw: np.ndarray,
    y2: np.ndarray,
    vocab: dict,
    *,
    t2: float,
    t1: float,
    alpha: float,
    green_l2_min: float,
    green_l1_min: float,
    green_l1_paired_l2_min: float,
    green_margin_min: float,
    green_oot_max: float,
    red_oot_min: float,
    red_l2_max: float,
) -> dict:
    num_l2 = len(vocab['l2_labels'])
    num_l1 = len(vocab['l1_labels'])
    parent_idx = np.asarray(vocab['parent_l1_idx'], dtype=np.int64)
    parent_ext = np.asarray(list(parent_idx) + [num_l1], dtype=np.int64)

    s2 = l2_raw / max(0.05, t2)
    s1 = l1_raw / max(0.05, t1)
    p2 = _softmax(s2)
    p1 = _softmax(s1)

    lp2 = s2 - np.log(np.exp(s2 - s2.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s2.max(axis=1, keepdims=True)
    lp1 = s1 - np.log(np.exp(s1 - s1.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s1.max(axis=1, keepdims=True)
    joint = lp2 + alpha * lp1[:, parent_ext]

    best_overall = joint.argmax(axis=1)
    best_l2 = joint[:, :num_l2].argmax(axis=1)
    best_l1 = parent_idx[best_l2]

    row = np.arange(len(y2))
    l2_conf = p2[row, best_l2]
    competitors = p2[:, :num_l2].copy()
    competitors[row, best_l2] = 0.0
    margin = l2_conf - competitors.max(axis=1)
    l1_conf = p1[np.arange(len(y2)), best_l1]
    oot_prob = p2[:, num_l2]

    is_green = (
        (best_overall != num_l2)
        & (oot_prob < green_oot_max)
        & (
            (l2_conf >= green_l2_min)
            | ((l1_conf >= green_l1_min) & (l2_conf >= green_l1_paired_l2_min) & (margin >= green_margin_min))
        )
    )
    is_red = (~is_green) & (
        ((best_overall == num_l2) & (oot_prob >= red_oot_min) & (l2_conf < red_l2_max))
        | (oot_prob >= max(0.85, red_oot_min + 0.10))
    )

    is_oot = (y2 == num_l2)
    is_pos = ~is_oot
    pos_n = int(is_pos.sum())
    oot_n = int(is_oot.sum())

    pos_green = int((is_pos & is_green).sum())
    pos_green_ok = int((is_pos & is_green & (best_l2 == y2)).sum())
    pos_false_red = int((is_pos & is_red).sum())
    oot_red_ok = int((is_oot & is_red).sum())
    oot_false_green = int((is_oot & is_green).sum())

    total_auto = int((is_green | is_red).sum())
    total_auto_ok = pos_green_ok + oot_red_ok
    total_auto_err = total_auto - total_auto_ok
    auto_cov = total_auto / max(1, len(y2))
    auto_risk = total_auto_err / max(1, total_auto)
    green_total = pos_green + oot_false_green
    green_prec = pos_green_ok / max(1, green_total)

    return {
        'autonomous_coverage': round(auto_cov, 4),
        'autonomous_error_risk': round(auto_risk, 4),
        'yellow_fallback_rate': round(1.0 - auto_cov, 4),
        'green_total_prec': round(green_prec, 4),
        'pos_top1_acc': round(float((best_l2[is_pos] == y2[is_pos]).mean()) if pos_n else 0.0, 4),
        'pos_green_cov': round(pos_green / max(1, pos_n), 4),
        'pos_green_prec': round(pos_green_ok / max(1, pos_green), 4),
        'pos_false_red': pos_false_red,
        'pos_false_red_rate': round(pos_false_red / max(1, pos_n), 4),
        'oot_red_catch_rate': round(oot_red_ok / max(1, oot_n), 4),
        'oot_false_green': oot_false_green,
        'oot_false_green_rate': round(oot_false_green / max(1, oot_n), 4),
        'pos_n': pos_n,
        'oot_n': oot_n,
    }


def optimize_risk_coverage_thresholds(
    va_l2: np.ndarray,
    va_l1: np.ndarray,
    va_y2: np.ndarray,
    vocab: dict,
    *,
    t2: float,
    t1: float,
    alpha: float,
) -> tuple[dict, list[dict]]:
    """Risk-Coverage Optimization: maximize Coverage(tau) subject to Risk(tau) <= epsilon on unseen-company val."""
    grid = []
    for gl2 in (0.76, 0.80, 0.84, 0.88, 0.92):
        for gl1 in (0.86, 0.90, 0.94):
            for goot in (0.12, 0.16, 0.20):
                for root in (0.72, 0.78, 0.84):
                    for rl2 in (0.18, 0.24):
                        cfg = {
                            'green_l2_min': gl2,
                            'green_l1_min': gl1,
                            'green_l1_paired_l2_min': round(max(0.62, gl2 - 0.14), 2),
                            'green_margin_min': 0.15,
                            'green_oot_max': goot,
                            'red_oot_min': root,
                            'red_l2_max': rl2,
                        }
                        m = _eval_risk_coverage_thresholds(va_l2, va_l1, va_y2, vocab, t2=t2, t1=t1, alpha=alpha, **cfg)
                        grid.append((cfg, m))

    # Build Pareto Risk-Coverage Curve across epsilon in {0.01, 0.02, 0.03, 0.05}
    curve = []
    chosen_cfg = None
    for eps in (0.01, 0.02, 0.03, 0.05):
        feasible = [
            (cfg, m) for cfg, m in grid
            if m['autonomous_error_risk'] <= eps
            and m['oot_false_green_rate'] <= max(0.02, eps * 1.5)
            and m['pos_false_red_rate'] <= max(0.015, eps)
        ]
        if not feasible:
            feasible = sorted(grid, key=lambda x: (x[1]['autonomous_error_risk'], -x[1]['autonomous_coverage']))[:1]
        best_cfg, best_m = max(feasible, key=lambda x: (x[1]['autonomous_coverage'], -x[1]['autonomous_error_risk']))
        curve.append({'risk_budget_eps': eps, 'thresholds': best_cfg, 'val_metrics': best_m})
        if eps == 0.03:
            chosen_cfg = best_cfg

    if chosen_cfg is None:
        chosen_cfg = curve[-1]['thresholds']
    return chosen_cfg, curve


def _collect_ort_body_cache_v8(
    evaluator: OnnxBundleEvaluatorV8,
    raw_rows: list[dict],
    tokenizer,
    *,
    pad_id: int = 1,
    batch_size: int = 24,
    min_score_cache: float = -0.60,
    lexicon: dict,
):
    packed_all = pack_raw_jobs_batch(raw_rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7)
    sp_weights = evaluator.sp_weights
    cached = []
    lex_matcher = body_rules._TermMatcher(sorted(lexicon.get('positive_skills') or (), key=lambda term: (-len(term), term)))
    guarded = body_rules.guarded_dictionary().values()
    for off in range(0, len(raw_rows), batch_size):
        b_rows = raw_rows[off: off + batch_size]
        b_pack = packed_all[off: off + batch_size]
        ids, attn, is_t, is_b, cm, ht = _collate_raw_infer_batch(b_pack, pad_id=pad_id)
        _, _, zone_l, _, band_sc, h_out = evaluator.run_batch(ids, attn, is_t, is_b, cm, ht)
        zp_all = _softmax(zone_l)

        for bi, (row, pk) in enumerate(zip(b_rows, b_pack)):
            raw_body = row.get('body') or ''
            normalized, norm_offsets = body_rules.normalized_offsets(raw_body)
            lex_spans = {
                (norm_offsets[match.start()], norm_offsets[match.end()-1] + 1)
                for match in lex_matcher.finditer(normalized)
            }
            lex_spans.update(
                (match.start(), match.end()) for spec in guarded for match in spec['surface_re'].finditer(raw_body)
            )
            win_recs = []
            cands_per_win = []
            for ki, win in enumerate(pk['windows']):
                wl = win['length']
                offs = win['raw_offsets']
                ib = np.asarray(win['is_body'], dtype=bool)
                band_w = band_sc[bi, ki, :wl]
                zp_w = zp_all[bi, ki, :wl]
                zl_w = zone_l[bi, ki, :wl]
                h_w = h_out[bi, ki, :wl]

                hits = np.argwhere(band_w >= min_score_cache)
                raw_cands = []
                for ts_np, wd_np in hits:
                    ts = int(ts_np)
                    te = ts + int(wd_np)
                    if te >= wl or not (ib[ts] and ib[te]):
                        continue
                    rs0, re0 = offs[ts][0], offs[te][1]
                    if rs0 < 0 or re0 <= rs0:
                        continue
                    rs_t, re_t = _trim_raw_span(raw_body, rs0, re0)
                    if re_t <= rs_t or not (2 <= re_t - rs_t <= 80):
                        continue
                    p_inv_max = float(zp_w[ts: te + 1, :2].sum(axis=-1).max())
                    p_neg_max = float(zp_w[ts: te + 1, 1].max())
                    raw_cands.append((float(band_w[ts, int(wd_np)]), ts, te, rs_t, re_t, p_inv_max, p_neg_max))

                if raw_cands:
                    s_arr = np.array([c[1] for c in raw_cands], dtype=np.int64)
                    e_arr = np.array([c[2] for c in raw_cands], dtype=np.int64)
                    cat_l, asrt_l = _numpy_span_details_v7(h_w, zl_w, s_arr, e_arr, sp_weights)
                    cat_idx = cat_l.argmax(axis=-1)
                    asrt_idx = asrt_l.argmax(axis=-1)
                else:
                    cat_idx = np.zeros((0,), dtype=np.int64)
                    asrt_idx = np.zeros((0,), dtype=np.int64)

                cands_per_win.append([(*rc, int(cat_idx[ci]), int(asrt_idx[ci])) for ci, rc in enumerate(raw_cands)])
                covered = []
                for left, right in sorted(lex_spans):
                    if left < win['win_s'] or right > win['covered_end']:
                        continue
                    span_tokens = _char_to_token_span(win, left, right, MAX_SPAN_WIDTH_V7)
                    if span_tokens:
                        covered.append(((left, right), span_tokens))
                assertions = {}
                if covered:
                    starts, ends = map(np.asarray, zip(*(tokens for _, tokens in covered)))
                    _, logits = _numpy_span_details_v7(h_w, zl_w, starts, ends, sp_weights)
                    assertions = {span: SKILL_ASSERTIONS[i] for (span, _), i in zip(covered, logits.argmax(axis=-1))}
                win_recs.append({
                    'length': wl, 'is_body': win['is_body'], 'raw_offsets': offs,
                    'zp': zp_w, 'assertions': assertions,
                })

            cached.append({'row': row, 'windows': win_recs, 'cands_per_win': cands_per_win})
    return cached


def _decode_and_audit_v8_bodies(
    cached: list[dict],
    lexicon: dict,
    *,
    span_threshold: float,
    max_invalid_zone_prob: float,
    use_lexicon_hybrid: bool,
) -> tuple[dict, dict, dict]:
    """Decode V8 17-class skills + compute full Per-Category, Script (CJK vs ASCII), Platform, & Zero-Hallucination Audit."""
    excluded = set(lexicon.get('excluded_non_skills') or ())
    pos_lex = lexicon.get('positive_skills') or {}
    lex_matcher = body_rules._TermMatcher(sorted(pos_lex, key=lambda term: (-len(term), term)))
    guarded_specs = body_rules.guarded_dictionary()

    tp_t = fp_t = fn_t = 0
    tp_c = fp_c = fn_c = 0
    asrt_gold, asrt_pred = [], []
    total_preds = hallucinations = neg_leaks = total_neg_clauses = 0

    cat_tp, cat_fp, cat_fn = Counter(), Counter(), Counter()
    script_tp, script_fp, script_fn = Counter(), Counter(), Counter()
    src_tp, src_fp, src_fn = Counter(), Counter(), Counter()

    for item in cached:
        row = item['row']
        raw_body = row.get('body') or ''
        src = row.get('source') or 'unknown'
        neg_ranges = _negated_char_ranges(raw_body)
        total_neg_clauses += len(neg_ranges)

        chosen_skills: list[dict] = []
        seen_terms: set[tuple[str, str]] = set()
        occupied_spans: list[tuple[int, int]] = []

        for w_cands in item['cands_per_win']:
            filtered = [c for c in w_cands if c[0] >= span_threshold and c[5] < max_invalid_zone_prob and c[6] < 0.30]
            filtered.sort(key=lambda x: -x[0])
            win_chosen = []
            for c in filtered[:120]:
                _, _, _, rs_t, re_t, _, _, _, _ = c
                if any(not (re_t <= cs or rs_t >= ce) for _, _, _, cs, ce, *_ in win_chosen):
                    continue
                win_chosen.append(c)
                if len(win_chosen) >= 24:
                    break

            for sc, _, _, rs_t, re_t, _, _, cat_i, asrt_i in win_chosen:
                term = raw_body[rs_t:re_t]
                nt = normalize(term)
                if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                if term[0].isascii() and term[0].isalnum() and rs_t > 0 and raw_body[rs_t - 1] in body_rules._ASCII_LEFT:
                    continue
                if term[-1].isascii() and term[-1].isalnum() and re_t < len(raw_body) and raw_body[re_t] in body_rules._ASCII_RIGHT:
                    continue
                if any(rs_t < ne and re_t > ns for ns, ne in neg_ranges):
                    continue
                if any(not (re_t <= os_i or rs_t >= oe_i) for os_i, oe_i in occupied_spans):
                    continue

                cat = SKILL_CATEGORIES_V8[cat_i]
                if nt in pos_lex and pos_lex[nt].get('skill_category') in SKILL_CAT_V8_TO_IDX:
                    cat = pos_lex[nt]['skill_category']
                asrt = SKILL_ASSERTIONS[asrt_i]
                if (nt, asrt) in seen_terms:
                    continue
                seen_terms.add((nt, asrt))
                occupied_spans.append((rs_t, re_t))
                chosen_skills.append({'term': term, 'skill_category': cat, 'assertion': asrt, 'start': rs_t, 'end': re_t})

        if use_lexicon_hybrid and raw_body:
            norm_txt, norm_offs = body_rules.normalized_offsets(raw_body)
            cand_lex = []
            if lex_matcher:
                for m in lex_matcher.finditer(norm_txt):
                    if body_rules._VARIANT_AFTER_RE.match(norm_txt[m.end():]):
                        continue
                    rs = norm_offs[m.start()]
                    re_i = norm_offs[m.end() - 1] + 1
                    nt_m = normalize(m.group())
                    cat = pos_lex[nt_m]['skill_category'] if (nt_m in pos_lex and pos_lex[nt_m].get('skill_category') in SKILL_CAT_V8_TO_IDX) else 'other'
                    cand_lex.append((rs, re_i, cat, raw_body[rs:re_i]))
            for spec in guarded_specs.values():
                for m in spec['surface_re'].finditer(raw_body):
                    if not body_rules._local_skill_context(spec['alias'], raw_body, m.start(), m.end()):
                        continue
                    if spec.get('require_aws_cloud') and not _has_amazon_aws_evidence(raw_body, {'company_name': row.get('company_name')}):
                        continue
                    nt_s = normalize(spec['alias'])
                    cat = pos_lex[nt_s]['skill_category'] if (nt_s in pos_lex and pos_lex[nt_s].get('skill_category') in SKILL_CAT_V8_TO_IDX) else 'other'
                    cand_lex.append((m.start(), m.end(), cat, raw_body[m.start():m.end()]))

            cand_lex.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
            clauses = _clause_spans(raw_body)
            for rs, re_i, cat, term in cand_lex:
                nt = normalize(term)
                if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                    continue
                if any(not (re_i <= os_i or rs >= oe_i) for os_i, oe_i in occupied_spans):
                    continue
                if any(rs < ne and re_i > ns for ns, ne in neg_ranges):
                    continue
                covered_zp = None
                asrt = None
                for w_rec in item['windows']:
                    toks = [ti for ti, (is_b, (ts, te)) in enumerate(zip(w_rec['is_body'], w_rec['raw_offsets'])) if is_b and te > ts and ts < re_i and te > rs]
                    if toks:
                        covered_zp = w_rec['zp'][toks]
                        asrt = w_rec['assertions'].get((rs, re_i))
                        if asrt is not None:
                            break
                if covered_zp is not None:
                    if float(covered_zp[:, :2].sum(axis=-1).max()) >= max_invalid_zone_prob or float(covered_zp[:, 1].max()) >= 0.30:
                        continue
                if asrt is None:
                    c_txt = next((raw_body[cs:ce] for cs, ce in clauses if rs < ce and re_i > cs), term)
                    if NEGATION.search(c_txt) or _EXTRA_NEGATION_RE.search(c_txt) or not positive_clause(raw_body, c_txt):
                        continue
                    asrt = body_rules.assertion(c_txt, default='mentioned')
                    if asrt == 'negated':
                        continue
                if (nt, asrt) in seen_terms:
                    continue
                seen_terms.add((nt, asrt))
                occupied_spans.append((rs, re_i))
                chosen_skills.append({'term': raw_body[rs:re_i], 'skill_category': cat, 'assertion': asrt, 'start': rs, 'end': re_i})

        for ps in chosen_skills:
            total_preds += 1
            if raw_body[ps['start']:ps['end']] != ps['term']:
                hallucinations += 1
            if any(ps['start'] < ne and ps['end'] > ns for ns, ne in neg_ranges):
                neg_leaks += 1

        gold_skills = [sp for sp in (row.get('skills') or ()) if (sp.get('term') or '').strip() and sp.get('assertion') != 'negated']
        p_terms = {ps['term'].strip().lower(): ps for ps in chosen_skills}
        g_terms = {gs['term'].strip().lower(): gs for gs in gold_skills}
        p_set, g_set = set(p_terms), set(g_terms)

        hit_n = len(p_set & g_set)
        fp_n = len(p_set - g_set)
        fn_n = len(g_set - p_set)
        tp_t += hit_n; fp_t += fp_n; fn_t += fn_n
        src_tp[src] += hit_n; src_fp[src] += fp_n; src_fn[src] += fn_n

        p_cat_set = {(k, v['skill_category']) for k, v in p_terms.items()}
        g_cat_set = {(k, v.get('skill_category', 'other')) for k, v in g_terms.items()}
        tp_c += len(p_cat_set & g_cat_set)
        fp_c += len(p_cat_set - g_cat_set)
        fn_c += len(g_cat_set - p_cat_set)

        for k in (p_set & g_set):
            asrt_gold.append(g_terms[k].get('assertion', 'mentioned'))
            asrt_pred.append(p_terms[k]['assertion'])
            sc = 'ascii' if all(ord(ch) < 128 for ch in k) else 'cjk_mixed'
            script_tp[sc] += 1
            cat_tp[g_terms[k].get('skill_category', 'other')] += 1
        for k in (p_set - g_set):
            sc = 'ascii' if all(ord(ch) < 128 for ch in k) else 'cjk_mixed'
            script_fp[sc] += 1
            cat_fp[p_terms[k]['skill_category']] += 1
        for k in (g_set - p_set):
            sc = 'ascii' if all(ord(ch) < 128 for ch in k) else 'cjk_mixed'
            script_fn[sc] += 1
            cat_fn[g_terms[k].get('skill_category', 'other')] += 1

    def _prf(tp, fp, fn):
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2.0 * p * r / max(1e-9, p + r)
        return {'p': round(p, 4), 'r': round(r, 4), 'f1': round(f1, 4), 'support': int(tp + fn)}

    ov = _prf(tp_t, fp_t, fn_t)
    cv = _prf(tp_c, fp_c, fn_c)
    metrics = {
        'term_p': ov['p'],
        'term_r': ov['r'],
        'term_f1': ov['f1'],
        'exact_term_cat_f1': cv['f1'],
        'matched_assert_acc': round(float((np.asarray(asrt_gold) == np.asarray(asrt_pred)).mean()) if asrt_gold else 0.0, 4),
    }
    audit = {
        'total_extracted': total_preds,
        'verbatim_hallucination_count': hallucinations,
        'verbatim_hallucination_rate': round(hallucinations / max(1, total_preds), 6),
        'negated_clause_total': total_neg_clauses,
        'negated_clause_leak_count': neg_leaks,
        'negated_clause_leak_rate': round(neg_leaks / max(1, total_preds), 6),
    }
    bias_breakdown = {
        'by_script': {sc: _prf(script_tp[sc], script_fp[sc], script_fn[sc]) for sc in ('ascii', 'cjk_mixed')},
        'by_platform': {src: _prf(src_tp[src], src_fp[src], src_fn[src]) for src in sorted(src_tp.keys() | src_fn.keys())},
        'by_category': {cat: _prf(cat_tp[cat], cat_fp[cat], cat_fn[cat]) for cat in SKILL_CATEGORIES_V8},
    }
    return metrics, audit, bias_breakdown


def main():
    t0 = time.time()
    BUNDLE_V8_DIR.mkdir(parents=True, exist_ok=True)
    v7_vocab = load_taxonomy_vocab(DATA_DIR / 'job_role_taxonomy_v3.csv' if (DATA_DIR / 'job_role_taxonomy_v3.csv').exists() else DEFAULT_TAXONOMY_CSV)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4_roles = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])
    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))

    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else BACKBONE, use_fast=True)
    if not (tok_dir / 'tokenizer.json').exists():
        tok_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(tok_dir))
    pad_id = int(tokenizer.pad_token_id or 1)

    ckpt_path = CKPT_DIR / 'xdata_unified_fp32_v8.pt'
    base = XDataUnifiedModelV8(
        BACKBONE,
        num_l2=len(v8_vocab['l2_labels']),
        num_l1=len(v8_vocab['l1_labels']),
        num_oot_protos=NUM_OOT_PROTOS_V6,
        num_skill_cats=len(SKILL_CATEGORIES_V8),
    )
    base.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True), strict=True)
    base.eval()

    wrapper = OnnxUnifiedWrapperV7(base).cpu().eval()
    fp32_onnx = BUNDLE_V8_DIR / 'xdata_unified_v8_fp32.onnx'
    int8_onnx = BUNDLE_V8_DIR / 'xdata_unified_v8_int8.onnx'

    d_ids = torch.ones((2, 3, 16), dtype=torch.long)
    d_attn = torch.ones((2, 3, 16), dtype=torch.long)
    d_it = torch.zeros((2, 3, 16), dtype=torch.long); d_it[:, :, 1:4] = 1
    d_ib = torch.zeros((2, 3, 16), dtype=torch.long); d_ib[:, :, 5:15] = 1
    d_cm = torch.ones((2, 3), dtype=torch.long)
    d_ht = torch.tensor([1.0, 0.0], dtype=torch.float32)

    print(f'[ExportONNX-v8] Exporting {ckpt_path.name} -> {fp32_onnx.name}...', flush=True)
    import inspect
    export_kwargs = {}
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        export_kwargs['dynamo'] = False
    torch.onnx.export(
        wrapper,
        (d_ids, d_attn, d_it, d_ib, d_cm, d_ht),
        str(fp32_onnx),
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

    names = ('input_ids', 'attention_mask', 'is_title_mask', 'is_body_mask', 'chunk_mask', 'has_title')
    rng_p = np.random.default_rng(2028)
    p_ids = torch.tensor(rng_p.integers(4, 2000, size=(3, 2, 29)), dtype=torch.long)
    p_attn = torch.ones((3, 2, 29), dtype=torch.long)
    p_attn[1, 0, 18:] = 0
    p_attn[2, 1, 12:] = 0
    p_it = torch.zeros((3, 2, 29), dtype=torch.long); p_it[:, :, 1:6] = 1
    p_ib = torch.zeros((3, 2, 29), dtype=torch.long); p_ib[:, :, 6:18] = 1
    p_ib = p_ib * p_attn
    p_cm = torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.long)
    p_ht = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
    parity_example = (p_ids, p_attn, p_it, p_ib, p_cm, p_ht)
    inputs = {name: value.numpy() for name, value in zip(names, parity_example)}
    with torch.no_grad():
        expected = [value.numpy() for value in wrapper(*parity_example)]
    fp32_session = ort.InferenceSession(str(fp32_onnx), providers=['CPUExecutionProvider'])
    outputs = fp32_session.get_outputs()
    fp32_outputs = fp32_session.run(None, inputs)
    for output, reference, converted in zip(outputs, expected, fp32_outputs):
        np.testing.assert_allclose(converted, reference, atol=1e-3, rtol=1e-4, err_msg=output.name)
    del fp32_session

    _export_span_heads_v7_npz(base, BUNDLE_V8_DIR / 'span_heads.npz')
    sp_weights_parity = dict(np.load(str(BUNDLE_V8_DIR / 'span_heads.npz')))
    h_p = torch.tensor(expected[5][0, 0], dtype=torch.float32)
    zl_p = torch.tensor(expected[2][0, 0], dtype=torch.float32)
    s_idx = torch.tensor([6, 8, 10], dtype=torch.long)
    e_idx = torch.tensor([7, 10, 11], dtype=torch.long)
    with torch.no_grad():
        pt_cat_p, pt_asrt_p = base.span_head.forward_span_details(
            h_p.unsqueeze(0), zl_p.unsqueeze(0), torch.zeros_like(s_idx), s_idx, e_idx,
        )
    np_cat_p, np_asrt_p = _numpy_span_details_v7(
        h_p.numpy(), zl_p.numpy(), s_idx.numpy(), e_idx.numpy(), sp_weights_parity,
    )
    np.testing.assert_allclose(np_cat_p, pt_cat_p.numpy(), atol=1e-4, rtol=1e-4, err_msg='stage2_cat_parity')
    np.testing.assert_allclose(np_asrt_p, pt_asrt_p.numpy(), atol=1e-4, rtol=1e-4, err_msg='stage2_asrt_parity')
    print(f'[ExportONNX-v8] Dynamic INT8 quantizing -> {int8_onnx.name}...', flush=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        op_types_to_quantize=['MatMul', 'Gemm'],
        per_channel=True,
        weight_type=QuantType.QInt8,
    )
    shutil.copy2(tok_dir / 'tokenizer.json', BUNDLE_V8_DIR / 'tokenizer.json')
    print(f'[ExportONNX-v8] INT8 ONNX size = {int8_onnx.stat().st_size / (1024 * 1024):.2f} MB', flush=True)

    evaluator = OnnxBundleEvaluatorV8(BUNDLE_V8_DIR, num_threads=max(2, os.cpu_count() or 2))

    # 1. Calibrate temperature + alpha + Risk-Coverage thresholds on Unseen-Company Validation Split
    role_rows = load_jsonl(ROLES_V8_PATH)
    role_vt = prepare_role_v8_items(role_rows, tokenizer, v8_vocab, new_v4_roles, splits_keep=('val', 'test'))
    va_l2, va_l1, va_y2, _ = _ort_predict_role_v7_logits(evaluator, role_vt['val'], pad_id=pad_id)
    t2, t1, alpha, dl2, dl1, fl2 = calibrate_role_params_v7(va_l2, va_l1, va_y2, v8_vocab)
    rc_thresholds, rc_curve = optimize_risk_coverage_thresholds(va_l2, va_l1, va_y2, v8_vocab, t2=t2, t1=t1, alpha=alpha)

    # 2. Calibrate Skill Span Threshold on Balanced Unseen-Company Body Val (ASCII + CJK/v8.1)
    body_rows = load_jsonl(BODIES_V8_PATH)
    body_va_all = [r for r in body_rows if r['split'] == 'val']
    import random as _random
    _rng_va = _random.Random(2028)
    _rng_va.shuffle(body_va_all)
    body_va_raw = body_va_all[:450]
    body_te_raw = [r for r in body_rows if r['split'] == 'test']
    va_cache = _collect_ort_body_cache_v8(evaluator, body_va_raw, tokenizer, pad_id=pad_id, lexicon=lexicon, min_score_cache=-0.50)

    best_thr, best_inv_cut, best_obj = -0.15, 0.65, -1.0
    for thr in (-0.45, -0.30, -0.15, 0.0, 0.15):
        for inv_cut in (0.45, 0.55, 0.65, 0.75):
            m_va, aud_va, bb_va = _decode_and_audit_v8_bodies(
                va_cache, lexicon, span_threshold=thr, max_invalid_zone_prob=inv_cut, use_lexicon_hybrid=False,
            )
            leak_pen = 2.0 * max(0.0, aud_va['negated_clause_leak_rate'] - 0.005)
            cjk_r = bb_va['by_script']['cjk_mixed']['r']
            obj = m_va['term_f1'] + 0.15 * m_va['term_r'] + 0.10 * cjk_r - leak_pen
            if m_va['term_p'] < 0.72:
                obj -= 0.30 * (0.72 - m_va['term_p'])
            if obj > best_obj:
                best_obj = obj; best_thr = thr; best_inv_cut = inv_cut

    v4_data = json.loads(V4_TAX_JSON_PATH.read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)

    calib_cfg = {
        'backbone': BACKBONE,
        'max_windows': MAX_WINDOWS_V7,
        'max_window_tokens': MAX_WINDOW_TOKENS_V7,
        't2': round(t2, 4),
        't1': round(t1, 4),
        'alpha': round(alpha, 4),
        'default_abstain_l2': dl2,
        'default_abstain_l1': dl1,
        'hard_floor_l2': fl2,
        'span_threshold': round(best_thr, 2),
        'max_invalid_zone_prob': round(best_inv_cut, 2),
        'risk_coverage_thresholds': rc_thresholds,
    }

    manifest = {
        'model_name': 'xdata-unified-onnx-v8',
        'version': 'v8',
        'taxonomy_version': v4_idx.version,
        'taxonomy_fingerprint': v4_idx.fingerprint,
        'num_oot_protos': NUM_OOT_PROTOS_V6,
        'skill_categories': list(SKILL_CATEGORIES_V8),
        'calibration': calib_cfg,
        'vocab': {
            'l2_labels': v8_vocab['l2_labels'],
            'l1_labels': v8_vocab['l1_labels'],
            'parent_l1_idx': v8_vocab['parent_l1_idx'],
            'role_to_family': v8_vocab['role_to_family'],
            'role_labels': v8_vocab['role_labels'],
            'family_labels': v8_vocab['family_labels'],
        },
        'lexicon': lexicon,
    }
    (BUNDLE_V8_DIR / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    (CKPT_DIR / 'calibration_v8.json').write_text(json.dumps(calib_cfg, indent=2), encoding='utf-8')
    print(f'[ExportONNX-v8] Calibrated params: {calib_cfg}', flush=True)

    # 3. Evaluate Unseen-Company Role Holdout (all, new 18 roles, old 63 roles, short vs long, Risk-Coverage)
    te_items = role_vt['test']
    te_l2, te_l1, te_y2, te_y1 = _ort_predict_role_v7_logits(evaluator, te_items, pad_id=pad_id)
    role_te_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, v8_vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'])
    oot_te_m = eval_oot_rejection(
        te_l2, te_l1, te_y2, v8_vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'],
        default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
    )
    reference_eval = OnnxBundleEvaluatorV8(BUNDLE_V8_DIR, model_path=fp32_onnx)
    ref_l2, ref_l1, _, _ = _ort_predict_role_v7_logits(reference_eval, te_items, pad_id=pad_id)
    ref_te_cache = _collect_ort_body_cache_v8(reference_eval, body_te_raw, tokenizer, pad_id=pad_id, lexicon=lexicon, min_score_cache=best_thr)
    ref_pure_m, _, _ = _decode_and_audit_v8_bodies(
        ref_te_cache, lexicon, span_threshold=best_thr, max_invalid_zone_prob=best_inv_cut, use_lexicon_hybrid=False,
    )
    del reference_eval, ref_te_cache
    fp32_onnx.unlink()
    rc_test_m = _eval_risk_coverage_thresholds(te_l2, te_l1, te_y2, v8_vocab, t2=t2, t1=t1, alpha=alpha, **rc_thresholds)

    # Slice breakdowns on Unseen-Company Test
    idx_new = [i for i, x in enumerate(te_items) if x['is_new_v4']]
    idx_old = [i for i, x in enumerate(te_items) if not x['is_new_v4'] and x['role_id'] != 'unknown']
    idx_long = [i for i, x in enumerate(te_items) if x['num_windows'] >= 2 and x['role_id'] != 'unknown']
    idx_short = [i for i, x in enumerate(te_items) if x['num_windows'] == 1 and x['role_id'] != 'unknown']

    def _slice_acc(idxs):
        if not idxs:
            return {'n': 0, 'l2_acc': 0.0}
        m = eval_roles_metrics(te_l2[idxs], te_l1[idxs], te_y2[idxs], te_y1[idxs], v8_vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'])
        return {'n': len(idxs), 'l2_acc': m['l2_acc'], 'l1_acc': m['l1_acc']}

    # 4. Evaluate Unseen-Company Body Skills + Per-Category / Script / Platform Bias + Zero-Hallucination Audit
    print(f'[ExportONNX-v8] Benchmarking Unseen-Company Body Skills & Bias Audit ({len(body_te_raw)} docs)...', flush=True)
    te_cache = _collect_ort_body_cache_v8(evaluator, body_te_raw, tokenizer, pad_id=pad_id, lexicon=lexicon, min_score_cache=best_thr)
    pure_m, pure_audit, pure_bias = _decode_and_audit_v8_bodies(
        te_cache, lexicon, span_threshold=best_thr, max_invalid_zone_prob=best_inv_cut, use_lexicon_hybrid=False,
    )
    hybrid_m, hybrid_audit, hybrid_bias = _decode_and_audit_v8_bodies(
        te_cache, lexicon, span_threshold=best_thr, max_invalid_zone_prob=best_inv_cut, use_lexicon_hybrid=True,
    )
    precision_comparison = {
        'fp32_role_metrics': eval_roles_metrics(ref_l2, ref_l1, te_y2, te_y1, v8_vocab, t2=t2, t1=t1, alpha=alpha),
        'int8_role_metrics': role_te_m,
        'fp32_body_metrics_pure': ref_pure_m,
        'int8_body_metrics_pure': pure_m,
        'role_logit_max_abs_delta': {
            'l2': float(np.max(np.abs(ref_l2 - te_l2))),
            'l1': float(np.max(np.abs(ref_l1 - te_l1))),
        },
    }

    # 5. Legacy Step-1 Backfill Holdout continuity check
    holdout_m = {}
    if HOLDOUT_PATH.exists():
        h_rows = [{**r, 'split': 'holdout'} for r in load_jsonl(HOLDOUT_PATH)]
        h_items = prepare_role_v8_items(h_rows, tokenizer, v8_vocab, new_v4_roles, splits_keep=('holdout',))['holdout']
        hl2, hl1, hy2, hy1 = _ort_predict_role_v7_logits(evaluator, h_items, pad_id=pad_id)
        holdout_m = {
            'v8_onnx_in_tax': eval_roles_metrics(hl2, hl1, hy2, hy1, v8_vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha']),
            'v8_onnx_oot': eval_oot_rejection(
                hl2, hl1, hy2, v8_vocab, t2=calib_cfg['t2'], t1=calib_cfg['t1'], alpha=calib_cfg['alpha'],
                default_abstain_l2=dl2, default_abstain_l1=dl1, hard_floor_l2=fl2,
            ),
        }

    report = {
        'model': 'xdata-unified-onnx-v8',
        'taxonomy_version': v4_idx.version,
        'num_l1': len(v8_vocab['l1_labels']),
        'num_l2': len(v8_vocab['l2_labels']),
        'num_skill_categories': len(SKILL_CATEGORIES_V8),
        'fp32_vs_int8': precision_comparison,
        'onnx_int8_mb': round(int8_onnx.stat().st_size / (1024 * 1024), 2),
        'calibration': calib_cfg,
        'unseen_company_role_holdout_v8': {
            'overall': role_te_m,
            'oot': oot_te_m,
            'risk_coverage_operating_point': rc_test_m,
            'slices': {
                'new_18_roles': _slice_acc(idx_new),
                'old_63_roles': _slice_acc(idx_old),
                'short_1win': _slice_acc(idx_short),
                'long_multiwin': _slice_acc(idx_long),
            },
        },
        'risk_coverage_curve_val': rc_curve,
        'step1_decisions_backfill_holdout_v8': holdout_m,
        'unseen_company_body_skills_v8': {
            'test_docs': len(body_te_raw),
            'pure_neural': pure_m,
            'hybrid_neural_lexicon': hybrid_m,
            'bias_audit_pure_neural': pure_bias,
            'bias_audit_hybrid': hybrid_bias,
        },
        'zero_hallucination_audit_v8': {
            'test_docs': len(body_te_raw),
            'pure_neural': pure_audit,
            'hybrid_neural_lexicon': hybrid_audit,
        },
        'elapsed_sec': round(time.time() - t0, 1),
    }
    (CKPT_DIR / 'metrics_report_v8_onnx.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== v8 INT8 ONNX Report ===')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
