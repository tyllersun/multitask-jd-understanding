"""P0 CJK Skill Extraction Root-Cause Diagnostic & Zero-Retrain Decoding Optimization.

Performs deep quantitative error decomposition on all 9,121 CJK vs 5,159 ASCII gold skill spans
in the zero-leakage unseen-company test split (data/bodies_v8.jsonl, test=1,997 docs):
  1. Five-Bucket Missed-Span Failure Taxonomy (ASCII vs CJK):
     - Bucket 1: Exceeds MAX_SPAN_WIDTH_V7 (12 subword tokens) -> architectural ceiling
     - Bucket 2: Window truncation (outside packed windows) -> long-context ceiling
     - Bucket 3: Zone over-suppression (band score passes, but p(NOISE)+p(NEGATED) >= max_inv)
     - Bucket 4: Partial / boundary-mismatch overlap (neural predicts an overlapping span with
                 char-IoU >= 0.5, marked both FP & FN under strict exact-string match!)
     - Bucket 5: Sub-threshold proposal score ([-1.5, thr)) vs deep miss (< -1.5)
     - Plus Train-Frequency Stratification: unseen (freq=0), rare (1-2), mid (3-9), head (>=10)
  2. Strict Exact-Match F1 vs Relaxed Boundary-Overlap F1 (char IoU >= 0.5) for ASCII & CJK.
  3. Zero-Retrain Script-Aware Dual Thresholding (thr_ascii, thr_cjk) & Zone Threshold Optimization:
     tuned strictly on val (600 balanced docs), evaluated on full unseen-company test (1,997 docs)!
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

from infer import _trim_raw_span
from model import load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from model_v9 import XDataUnifiedModelV9
from raw_chunker import MAX_SPAN_WIDTH_V7, NUM_LATENT_ZONES
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, pack_raw_jobs_batch_v9
from train_mac import BACKBONE, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v7 import collate_body_v7_batch
import train_v8 as _tv8
from train_v8 import BODIES_V8_PATH, LEXICON_V8_PATH, V4_TAX_CSV_PATH, prepare_body_v8_items
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

CKPT_DIR = ROOT / 'checkpoints'
OUT_JSON = Path(__file__).resolve().parent / 'results' / 'cjk_skill_diagnostic_study.json'


def _is_ascii(s: str) -> bool:
    return all(ord(ch) < 128 for ch in s)


def _char_iou(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b))
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return inter / max(1, union)


@torch.no_grad()
def collect_doc_candidates(model, items: list[dict], pad_id: int, device: torch.device, lexicon: dict, min_score: float = -1.8, batch_size: int = 8) -> list[dict]:
    """Run one forward pass over items and cache all candidate spans down to min_score + gold span diagnostics."""
    model.eval()
    excluded = set(lexicon.get('excluded_non_skills') or ())
    docs_out = []

    for off in range(0, len(items), batch_size):
        batch = items[off: off + batch_size]
        ids, attn, is_t, is_b, cm, ht, _, _, _, _, _, _ = collate_body_v7_batch(batch, pad_id=pad_id, is_xla=False, is_mps=False)
        h, z_l, band_sc, _, _, _, _, _, _ = model.forward_all(
            ids.to(device), attn.to(device), is_t.to(device), is_b.to(device), cm.to(device), ht.to(device),
        )
        zp_np = torch.softmax(z_l.float(), dim=-1).cpu().numpy()
        band_np = band_sc.float().cpu().numpy()
        W = band_np.shape[-1]

        for bi, ex in enumerate(batch):
            raw_body = ex['raw_body']
            gold_map = {}
            for sp in ex['gold_skills']:
                nt = normalize(sp['term'])
                if nt:
                    gold_map[nt] = {
                        'term': sp['term'],
                        'cat': sp.get('skill_category', 'other'),
                        'is_ascii': _is_ascii(nt),
                    }

            # Track best neural score + zone prob + width for every gold span occurring in packed windows
            gold_diag = {k: {'in_window': False, 'too_wide': False, 'best_score': -99.0, 'best_p_inv': 1.0, 'min_tok_width': 999} for k in gold_map}
            cand_raw = []

            for ki, win in enumerate(ex['windows']):
                wl = win['length']
                offs = win['raw_offsets']
                ib = win['is_body']
                zp_row = zp_np[bi, ki, :wl]

                # Check gold span token widths and scores inside this window
                win_start_c = min((s for s, e in offs if s >= 0), default=-1)
                win_end_c = max((e for s, e in offs if e > 0), default=-1)
                if win_start_c >= 0:
                    for nt, ginfo in gold_map.items():
                        term = ginfo['term']
                        pos = raw_body.find(term, max(0, win_start_c))
                        if pos >= 0 and pos + len(term) <= win_end_c:
                            toks = [t for t, (ts, te) in enumerate(offs) if te > ts and ts < pos + len(term) and te > pos and ib[t]]
                            if toks:
                                gold_diag[nt]['in_window'] = True
                                tw = toks[-1] - toks[0] + 1
                                gold_diag[nt]['min_tok_width'] = min(gold_diag[nt]['min_tok_width'], tw)
                                if tw > MAX_SPAN_WIDTH_V7:
                                    gold_diag[nt]['too_wide'] = True
                                else:
                                    sc = float(band_np[bi, ki, toks[0], tw - 1])
                                    p_inv = float(zp_row[toks[0]: toks[-1] + 1, :2].sum(axis=-1).max())
                                    if sc > gold_diag[nt]['best_score']:
                                        gold_diag[nt]['best_score'] = sc
                                        gold_diag[nt]['best_p_inv'] = p_inv

                # Collect all candidate proposals down to min_score
                for ts in range(wl):
                    if not ib[ts]:
                        continue
                    rs_ts, _ = offs[ts]
                    if rs_ts < 0:
                        continue
                    for wd in range(W):
                        te = ts + wd
                        if te >= wl or not ib[te]:
                            break
                        sc = float(band_np[bi, ki, ts, wd])
                        if sc < min_score:
                            continue
                        _, re_te = offs[te]
                        if re_te <= rs_ts:
                            continue
                        rs_t, re_t = _trim_raw_span(raw_body, rs_ts, re_te)
                        if re_t <= rs_t or not (2 <= re_t - rs_t <= 80):
                            continue
                        term = raw_body[rs_t:re_t]
                        nt = normalize(term)
                        if not nt or nt in excluded or body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                            continue
                        p_inv = float(zp_row[ts: te + 1, :2].sum(axis=-1).max())
                        cand_raw.append((sc, p_inv, rs_t, re_t, nt, _is_ascii(nt)))

            cand_raw.sort(key=lambda x: -x[0])
            docs_out.append({
                'gold_map': gold_map,
                'gold_diag': gold_diag,
                'cands': cand_raw[:160],
                'raw_len': len(raw_body),
            })
        if device.type == 'mps':
            torch.mps.empty_cache()
    return docs_out


def decode_and_score(docs: list[dict], thr_ascii: float, thr_cjk: float, max_inv_ascii: float = 0.45, max_inv_cjk: float = 0.45) -> dict:
    tp = fp = fn = 0
    s_tp = Counter(); s_fp = Counter(); s_fn = Counter()
    r_tp = Counter(); r_fp = Counter(); r_fn = Counter()  # Relaxed IoU >= 0.5

    for d in docs:
        chosen = []
        pred_terms = {}
        for sc, p_inv, rs, re_, nt, is_asc in d['cands']:
            thr = thr_ascii if is_asc else thr_cjk
            minv = max_inv_ascii if is_asc else max_inv_cjk
            if sc < thr or p_inv >= minv:
                continue
            if any(not (re_ <= cs or rs >= ce) for cs, ce in chosen):
                continue
            chosen.append((rs, re_))
            if nt not in pred_terms:
                pred_terms[nt] = is_asc
            if len(chosen) >= 24:
                break

        g_set = set(d['gold_map'].keys())
        p_set = set(pred_terms.keys())
        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

        for k in g_set:
            sc_k = 'ascii' if d['gold_map'][k]['is_ascii'] else 'cjk'
            if k in p_set:
                s_tp[sc_k] += 1
                r_tp[sc_k] += 1
            else:
                s_fn[sc_k] += 1
                if any(_char_iou(k, pk) >= 0.5 for pk in p_set):
                    r_tp[sc_k] += 1
                else:
                    r_fn[sc_k] += 1
        for pk in (p_set - g_set):
            sc_k = 'ascii' if pred_terms[pk] else 'cjk'
            s_fp[sc_k] += 1
            if not any(_char_iou(pk, gk) >= 0.5 for gk in g_set):
                r_fp[sc_k] += 1

    def _prf(a, b, c):
        p = a / max(1, a + b)
        r = a / max(1, a + c)
        f1 = 2 * p * r / max(1e-9, p + r)
        return {'p': round(p, 4), 'r': round(r, 4), 'f1': round(f1, 4)}

    ov = _prf(tp, fp, fn)
    r_all = _prf(r_tp['ascii'] + r_tp['cjk'], r_fp['ascii'] + r_fp['cjk'], r_fn['ascii'] + r_fn['cjk'])
    return {
        'overall_strict': ov,
        'overall_relaxed_iou50': r_all,
        'ascii_strict': _prf(s_tp['ascii'], s_fp['ascii'], s_fn['ascii']),
        'cjk_strict': _prf(s_tp['cjk'], s_fp['cjk'], s_fn['cjk']),
        'ascii_relaxed_iou50': _prf(r_tp['ascii'], r_fp['ascii'], r_fn['ascii']),
        'cjk_relaxed_iou50': _prf(r_tp['cjk'], r_fp['cjk'], r_fn['cjk']),
    }


def analyze_failure_taxonomy(docs: list[dict], train_term_freq: Counter, thr: float = -0.45, max_inv: float = 0.45) -> dict:
    buckets = {'ascii': Counter(), 'cjk': Counter()}
    freq_recall = {'ascii': {b: Counter() for b in ('zero_shot_0', 'rare_1_2', 'mid_3_9', 'head_10p')},
                   'cjk': {b: Counter() for b in ('zero_shot_0', 'rare_1_2', 'mid_3_9', 'head_10p')}}
    missed_examples = []

    for d in docs:
        chosen = []
        pred_set = set()
        for sc, p_inv, rs, re_, nt, _ in d['cands']:
            if sc < thr or p_inv >= max_inv:
                continue
            if any(not (re_ <= cs or rs >= ce) for cs, ce in chosen):
                continue
            chosen.append((rs, re_))
            pred_set.add(nt)
            if len(chosen) >= 24:
                break

        for nt, ginfo in d['gold_map'].items():
            sc_k = 'ascii' if ginfo['is_ascii'] else 'cjk'
            tf = train_term_freq.get(nt, 0)
            fb = 'zero_shot_0' if tf == 0 else ('rare_1_2' if tf <= 2 else ('mid_3_9' if tf <= 9 else 'head_10p'))
            if nt in pred_set:
                buckets[sc_k]['hit_exact'] += 1
                freq_recall[sc_k][fb]['hit'] += 1
                continue

            freq_recall[sc_k][fb]['miss'] += 1
            gd = d['gold_diag'][nt]
            overlap_pred = next((pk for pk in pred_set if _char_iou(nt, pk) >= 0.5), None)
            if overlap_pred is not None:
                buckets[sc_k]['miss_boundary_overlap_iou50'] += 1
                if sc_k == 'cjk' and len(missed_examples) < 25:
                    missed_examples.append({'type': 'boundary_overlap', 'gold': ginfo['term'], 'pred': overlap_pred, 'cat': ginfo['cat'], 'train_freq': tf})
            elif not gd['in_window']:
                buckets[sc_k]['miss_outside_windows_or_unaligned'] += 1
            elif gd['too_wide'] and gd['min_tok_width'] > MAX_SPAN_WIDTH_V7:
                buckets[sc_k]['miss_exceeds_max_width_12tok'] += 1
                if sc_k == 'cjk' and len(missed_examples) < 35:
                    missed_examples.append({'type': 'width_gt_12', 'gold': ginfo['term'], 'tok_w': gd['min_tok_width'], 'cat': ginfo['cat'], 'train_freq': tf})
            elif gd['best_score'] >= thr and gd['best_p_inv'] >= max_inv:
                buckets[sc_k]['miss_zone_over_suppressed'] += 1
            elif gd['best_score'] >= -1.5:
                buckets[sc_k]['miss_sub_threshold_m15_to_thr'] += 1
            else:
                buckets[sc_k]['miss_deep_below_m15'] += 1

    out = {'buckets': {}, 'by_train_frequency': {}, 'sample_cjk_misses': missed_examples[:20]}
    for sc_k in ('ascii', 'cjk'):
        tot = sum(buckets[sc_k].values())
        missed = tot - buckets[sc_k]['hit_exact']
        out['buckets'][sc_k] = {
            'total_gold': tot,
            'total_missed': missed,
            'counts': dict(buckets[sc_k]),
            'pct_of_missed': {
                k: round(v / max(1, missed), 4)
                for k, v in buckets[sc_k].items() if k != 'hit_exact'
            },
        }
        out['by_train_frequency'][sc_k] = {
            fb: {
                'support': c['hit'] + c['miss'],
                'recall': round(c['hit'] / max(1, c['hit'] + c['miss']), 4),
            }
            for fb, c in freq_recall[sc_k].items()
        }
    return out


def main():
    t0 = time.time()
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tok.pad_token_id or 1)
    body_rows = load_jsonl(BODIES_V8_PATH)

    # Compute exact training-set term frequencies for zero-shot / tail stratification
    train_term_freq = Counter()
    for r in body_rows:
        if r.get('split') == 'train':
            for sp in (r.get('skills') or ()):
                if sp.get('assertion') != 'negated':
                    nt = normalize(sp.get('term') or '')
                    if nt:
                        train_term_freq[nt] += 1

    results = {}
    for tag, ckpt_name, is_v9 in (
        ('xdata_v81_fp32', 'xdata_unified_fp32_v8.pt', False),
        ('xdata_v9_fp32', 'xdata_unified_fp32_v9.pt', True),
    ):
        ckpt_p = CKPT_DIR / ckpt_name
        if not ckpt_p.exists():
            continue
        print(f'[CJKDiag] Running full diagnostic on {tag}...', flush=True)
        orig_pack = _tv8.pack_raw_jobs_batch
        try:
            if is_v9:
                _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: pack_raw_jobs_batch_v9(rows, tokenizer, max_windows=MAX_WINDOWS_V9_INFER)
            splits = prepare_body_v8_items(body_rows, tok, splits_keep=('val', 'test'), lexicon=lexicon)
        finally:
            _tv8.pack_raw_jobs_batch = orig_pack

        cls = XDataUnifiedModelV9 if is_v9 else XDataUnifiedModelV8
        model = cls(
            BACKBONE, num_l2=len(v8_vocab['l2_labels']), num_l1=len(v8_vocab['l1_labels']),
            num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
        )
        model.load_state_dict(torch.load(ckpt_p, map_location='cpu'), strict=True)
        model.to(dev).eval()

        rng = random.Random(2028)
        val_sub = rng.sample(splits['val'], k=min(700, len(splits['val'])))
        val_docs = collect_doc_candidates(model, val_sub, pad_id, dev, lexicon, min_score=-1.8, batch_size=8)
        te_docs = collect_doc_candidates(model, splits['test'], pad_id, dev, lexicon, min_score=-1.8, batch_size=8)
        del model
        if dev.type == 'mps':
            torch.mps.empty_cache()

        # 1. Baseline uniform threshold (-0.45) + 5-bucket error taxonomy
        base_uniform = decode_and_score(te_docs, thr_ascii=-0.45, thr_cjk=-0.45, max_inv_ascii=0.45, max_inv_cjk=0.45)
        taxonomy = analyze_failure_taxonomy(te_docs, train_term_freq, thr=-0.45, max_inv=0.45)

        # 2. Tune script-aware dual thresholds & zone thresholds strictly on VAL!
        best_cfg = (-0.45, -0.45, 0.45, 0.45)
        best_val_f1 = -1.0
        for ta in (-0.55, -0.45, -0.35, -0.25):
            for tc in (-1.20, -1.00, -0.85, -0.70, -0.55, -0.45):
                for zc in (0.45, 0.60, 0.75):
                    vm = decode_and_score(val_docs, thr_ascii=ta, thr_cjk=tc, max_inv_ascii=0.45, max_inv_cjk=zc)
                    if vm['overall_strict']['f1'] > best_val_f1:
                        best_val_f1 = vm['overall_strict']['f1']
                        best_cfg = (ta, tc, 0.45, zc)

        opt_dual = decode_and_score(te_docs, thr_ascii=best_cfg[0], thr_cjk=best_cfg[1], max_inv_ascii=best_cfg[2], max_inv_cjk=best_cfg[3])

        results[tag] = {
            'baseline_uniform_m045': base_uniform,
            'val_tuned_script_aware_cfg': {
                'thr_ascii': best_cfg[0], 'thr_cjk': best_cfg[1],
                'max_inv_ascii': best_cfg[2], 'max_inv_cjk': best_cfg[3],
                'val_overall_strict_f1': best_val_f1,
            },
            'optimized_script_aware_test': opt_dual,
            'failure_taxonomy': taxonomy,
        }
        print(
            f'  [{tag}] Uniform(-0.45): Overall F1={base_uniform["overall_strict"]["f1"]} (Relaxed IoU50={base_uniform["overall_relaxed_iou50"]["f1"]}), '
            f'CJK Strict F1={base_uniform["cjk_strict"]["f1"]} (R={base_uniform["cjk_strict"]["r"]}) / Relaxed F1={base_uniform["cjk_relaxed_iou50"]["f1"]} (R={base_uniform["cjk_relaxed_iou50"]["r"]})\n'
            f'  [{tag}] Script-Aware Dual({best_cfg}): Overall F1={opt_dual["overall_strict"]["f1"]} (Relaxed={opt_dual["overall_relaxed_iou50"]["f1"]}), '
            f'CJK Strict F1={opt_dual["cjk_strict"]["f1"]} (R={opt_dual["cjk_strict"]["r"]}) / Relaxed F1={opt_dual["cjk_relaxed_iou50"]["f1"]} (R={opt_dual["cjk_relaxed_iou50"]["r"]})',
            flush=True,
        )

    results['elapsed_sec'] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[CJKDiag] Saved {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
