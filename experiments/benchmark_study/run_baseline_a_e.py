"""Baseline A (TF-IDF + Logistic Regression + Lexicon Skill Extractor) and
Baseline E (Gemini Teacher Reference from existing offline artifacts; ZERO API calls).

Evaluated on the EXACT SAME zero-leakage unseen-company test splits:
- data/roles_v8.jsonl (split == 'test')
- data/bodies_v8.jsonl (split == 'test')
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import NEGATION, normalize

from condenser import _EXTRA_NEGATION_RE
from model import load_taxonomy_vocab
from train_mac import DATA_DIR, load_jsonl
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

OUT_DIR = Path(__file__).resolve().parent / 'results'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _norm_term(s: str) -> str:
    return normalize(s or '')


def run_baseline_a_roles(role_rows: list[dict], v8_vocab: dict) -> dict:
    t0 = time.time()
    l2_labels = v8_vocab['l2_labels']
    l2_to_idx = {lbl: i for i, lbl in enumerate(l2_labels)}
    parent_idx = np.asarray(v8_vocab['parent_l1_idx'], dtype=np.int64)
    oot_idx = len(l2_labels)

    v3_csv = DATA_DIR / 'job_role_taxonomy_v3.csv'
    v7_vocab = load_taxonomy_vocab(v3_csv)
    new_v4_roles = set(l2_labels) - set(v7_vocab['l2_labels'])

    def _text(r: dict) -> str:
        # Weight title by repeating twice (standard TF-IDF baseline practice for title+body)
        title = (r.get('title') or '').strip()
        body = (r.get('body') or '')[:3000]
        return f'{title}\n{title}\n{body}'

    def _y(r: dict) -> int:
        rid = r.get('role_id') or 'unknown'
        return l2_to_idx.get(rid, oot_idx)

    tr = [r for r in role_rows if r['split'] == 'train']
    va = [r for r in role_rows if r['split'] == 'val']
    te = [r for r in role_rows if r['split'] == 'test']

    print(f'[Baseline A - Roles] Fitting TF-IDF (word+char_wb) + LogisticRegression on tr={len(tr)}, va={len(va)}, te={len(te)}...', flush=True)
    vec = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=80000, sublinear_tf=True, min_df=3)),
    ])
    X_tr = vec.fit_transform([_text(r) for r in tr])
    y_tr = np.array([_y(r) for r in tr], dtype=np.int64)
    X_va = vec.transform([_text(r) for r in va])
    y_va = np.array([_y(r) for r in va], dtype=np.int64)
    X_te = vec.transform([_text(r) for r in te])
    y_te = np.array([_y(r) for r in te], dtype=np.int64)

    clf = LogisticRegression(
        C=3.0,
        max_iter=400,
        class_weight='balanced',
        n_jobs=-1,
        random_state=2028,
    )
    clf.fit(X_tr, y_tr)
    classes = clf.classes_
    class_to_col = {int(c): i for i, c in enumerate(classes)}

    def _full_probs(X):
        raw_p = clf.predict_proba(X)
        out = np.zeros((X.shape[0], oot_idx + 1), dtype=np.float64)
        for c, col in class_to_col.items():
            out[:, c] = raw_p[:, col]
        return out

    p_va = _full_probs(X_va)
    t_inf0 = time.time()
    p_te = _full_probs(X_te)
    inf_ms_per_doc = (time.time() - t_inf0) * 1000.0 / max(1, len(te))

    # Tune simple OOT / max-prob abstain threshold on val to maximize harmonic(oot_rec, in_ret)
    best_thr, best_oot_score = 0.25, -1.0
    va_in = y_va < oot_idx
    va_oot = y_va == oot_idx
    for thr in np.linspace(0.10, 0.70, 25):
        p_in_max = p_va[:, :oot_idx].max(axis=1)
        p_oot_col = p_va[:, oot_idx]
        pred_oot = (p_oot_col >= p_in_max) | (p_in_max < thr)
        oot_rec = float(pred_oot[va_oot].mean()) if va_oot.any() else 0.0
        in_ret = float((~pred_oot[va_in]).mean()) if va_in.any() else 0.0
        hm = 2 * oot_rec * in_ret / max(1e-9, oot_rec + in_ret)
        if hm > best_oot_score:
            best_oot_score = hm
            best_thr = float(thr)

    # Evaluate on test
    in_mask = y_te < oot_idx
    oot_mask = y_te == oot_idx
    p_in_te = p_te[:, :oot_idx]
    pred_l2_in = p_in_te.argmax(axis=1)
    l2_acc = float((pred_l2_in[in_mask] == y_te[in_mask]).mean())

    # Macro-F1 across present in-taxonomy L2 classes
    f1s = []
    for c in range(oot_idx):
        gt = (y_te[in_mask] == c)
        pr = (pred_l2_in[in_mask] == c)
        if not gt.any() and not pr.any():
            continue
        tp = int((gt & pr).sum())
        fp = int((~gt & pr).sum())
        fn = int((gt & ~pr).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    l2_macro_f1 = float(np.mean(f1s))

    y_l1_te = np.where(in_mask, parent_idx[np.minimum(y_te, oot_idx - 1)], -1)
    pred_l1_te = parent_idx[pred_l2_in]
    l1_acc = float((pred_l1_te[in_mask] == y_l1_te[in_mask]).mean())

    # Slice accuracies: new18 & long (>700 chars ~ >256 tokens)
    new18_mask = np.array([(r.get('role_id') in new_v4_roles) for r in te]) & in_mask
    long_mask = np.array([len(r.get('body') or '') >= 750 for r in te]) & in_mask
    new18_acc = float((pred_l2_in[new18_mask] == y_te[new18_mask]).mean()) if new18_mask.any() else 0.0
    long_acc = float((pred_l2_in[long_mask] == y_te[long_mask]).mean()) if long_mask.any() else 0.0

    # Confidence >= 0.70 coverage & acc
    conf_te = p_in_te.max(axis=1)
    hi_mask = in_mask & (conf_te >= 0.70)
    conf70_cov = float(hi_mask.sum() / max(1, in_mask.sum()))
    conf70_acc = float((pred_l2_in[hi_mask] == y_te[hi_mask]).mean()) if hi_mask.any() else 0.0

    # OOT rejection at val-tuned threshold
    pred_oot_te = (p_te[:, oot_idx] >= conf_te) | (conf_te < best_thr)
    oot_rec_te = float(pred_oot_te[oot_mask].mean()) if oot_mask.any() else 0.0
    in_ret_te = float((~pred_oot_te[in_mask]).mean()) if in_mask.any() else 0.0
    acc_mask = in_mask & (~pred_oot_te)
    accepted_l2_acc = float((pred_l2_in[acc_mask] == y_te[acc_mask]).mean()) if acc_mask.any() else 0.0

    return {
        'model': 'Baseline A: TF-IDF (word+char) + Logistic Regression',
        'test_in_taxonomy_n': int(in_mask.sum()),
        'test_oot_n': int(oot_mask.sum()),
        'l1_acc': round(l1_acc, 4),
        'l2_acc': round(l2_acc, 4),
        'l2_macro_f1': round(l2_macro_f1, 4),
        'new18_l2_acc': round(new18_acc, 4),
        'long_l2_acc': round(long_acc, 4),
        'conf70_cov': round(conf70_cov, 4),
        'conf70_acc': round(conf70_acc, 4),
        'oot_threshold_val': round(best_thr, 4),
        'oot_rejection_recall': round(oot_rec_te, 4),
        'in_taxonomy_retention': round(in_ret_te, 4),
        'accepted_l2_acc': round(accepted_l2_acc, 4),
        'cpu_latency_ms_per_doc': round(inf_ms_per_doc, 3),
        'train_elapsed_sec': round(time.time() - t0, 2),
    }


def run_baseline_a_skills(body_rows: list[dict]) -> dict:
    """Traditional dictionary/lexicon + regex heuristic skill extractor baseline (zero neural params)."""
    t0 = time.time()
    lex_path = DATA_DIR / 'approved_skill_lexicon_v8.json'
    lex = json.loads(lex_path.read_text(encoding='utf-8'))
    pos_lex = lex.get('positive_skills') or {}
    excluded = set(lex.get('excluded_non_skills') or ())

    # Build fast longest-first regex/substring matcher split into ASCII-boundary vs CJK
    ascii_terms = sorted([t for t in pos_lex if len(t) >= 2 and all(ord(c) < 128 for c in t)], key=len, reverse=True)
    cjk_terms = sorted([t for t in pos_lex if len(t) >= 2 and any(ord(c) >= 128 for c in t)], key=len, reverse=True)

    re_ascii = re.compile(r'(?<![A-Za-z0-9_+#])(' + '|'.join(re.escape(t) for t in ascii_terms[:3500]) + r')(?![A-Za-z0-9_+#])', re.I) if ascii_terms else None
    re_cjk = re.compile('(' + '|'.join(re.escape(t) for t in cjk_terms[:2000]) + ')') if cjk_terms else None

    te = [r for r in body_rows if r['split'] == 'test']
    tp = fp = fn = 0
    tp_cat = 0
    tp_asc = fn_asc = tp_cjk = fn_cjk = 0
    asrt_hit = asrt_tot = 0
    by_cat = {c: Counter() for c in SKILL_CATEGORIES_V8}

    t_inf0 = time.time()
    for r in te:
        body = r.get('body') or ''
        gold = {}
        for sp in (r.get('skills') or ()):
            if sp.get('assertion') == 'negated':
                continue
            nt = _norm_term(sp.get('term') or '')
            if nt:
                gold[nt] = (sp.get('skill_category') or 'other', sp.get('assertion') or 'mentioned')

        preds = {}
        for rx in (re_ascii, re_cjk):
            if rx is None:
                continue
            for m in rx.finditer(body):
                raw = m.group(1)
                nt = _norm_term(raw)
                if not nt or nt in excluded or nt in preds:
                    continue
                ctx = body[max(0, m.start() - 25): min(len(body), m.end() + 25)]
                if NEGATION.search(ctx) or _EXTRA_NEGATION_RE.search(ctx):
                    continue
                if body_rules.NON_SKILL.match(raw) or body_rules.CONTACT.search(raw):
                    continue
                cat = pos_lex.get(nt, {}).get('skill_category', 'other')
                # Simple heuristic assertion based on local cue words
                asrt = 'preferred' if re.search(r'(加分|尤佳|佳|plus|preferred|bonus)', ctx, re.I) else (
                    'required' if re.search(r'(必備|必須|熟悉|精通|具備|required|must|proficient)', ctx, re.I) else 'mentioned'
                )
                preds[nt] = (cat, asrt)

        g_set, p_set = set(gold), set(preds)
        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
        for k in g_set:
            g_cat, g_asrt = gold[k]
            is_asc = all(ord(ch) < 128 for ch in k)
            if k in p_set:
                p_cat, p_asrt = preds[k]
                if p_cat == g_cat:
                    tp_cat += 1
                    if g_cat in by_cat:
                        by_cat[g_cat]['tp'] += 1
                else:
                    if g_cat in by_cat:
                        by_cat[g_cat]['fn'] += 1
                asrt_tot += 1
                if p_asrt == g_asrt:
                    asrt_hit += 1
                if is_asc:
                    tp_asc += 1
                else:
                    tp_cjk += 1
            else:
                if g_cat in by_cat:
                    by_cat[g_cat]['fn'] += 1
                if is_asc:
                    fn_asc += 1
                else:
                    fn_cjk += 1
        for k in (p_set - g_set):
            p_cat = preds[k][0]
            if p_cat in by_cat:
                by_cat[p_cat]['fp'] += 1

    inf_ms = (time.time() - t_inf0) * 1000.0 / max(1, len(te))
    p = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * p * rec / max(1e-9, p + rec)
    cat_f1 = 2 * tp_cat / max(1, 2 * tp_cat + (tp - tp_cat) + fp + fn)
    return {
        'model': 'Baseline A: Lexicon + Regex + Heuristic Rules (0 neural params)',
        'test_docs': len(te),
        'term_p': round(p, 4),
        'term_r': round(rec, 4),
        'term_f1': round(f1, 4),
        'exact_term_cat_f1': round(cat_f1, 4),
        'ascii_r': round(tp_asc / max(1, tp_asc + fn_asc), 4),
        'cjk_r': round(tp_cjk / max(1, tp_cjk + fn_cjk), 4),
        'matched_assert_acc': round(asrt_hit / max(1, asrt_tot), 4),
        'weak_domain_recall': {
            c: round(by_cat[c]['tp'] / max(1, by_cat[c]['tp'] + by_cat[c]['fn']), 4)
            for c in ('healthcare_clinical', 'finance_legal', 'construction_mep', 'business')
        },
        'cpu_latency_ms_per_doc': round(inf_ms, 3),
        'elapsed_sec': round(time.time() - t0, 2),
    }


def collect_baseline_e_gemini_reference() -> dict:
    """Summarize Gemini Teacher reference metrics & cost/scale economics from offline ledger (0 API calls)."""
    ledger = json.loads((DATA_DIR / 'v8_gemini_cost_ledger.json').read_text(encoding='utf-8'))
    stages = ledger.get('stages') or {}
    dec_reqs = sum(v['requests'] for v in stages.values() if v.get('model') == 'gemini-decision-1')
    dec_usd = sum(v['usd'] for v in stages.values() if v.get('model') == 'gemini-decision-1')
    fl_reqs = sum(v['requests'] for k, v in stages.items() if 'skills' in k)
    fl_usd = sum(v['usd'] for k, v in stages.items() if 'skills' in k)
    # Full active corpus in BigQuery v_jobs_current = 820,538 jobs
    corpus_n = 820_538
    return {
        'model': 'Baseline E: Gemini Teacher Reference (gemini-decision-1 + gemini-3.5-flash-lite)',
        'role_note': 'Teacher upper-bound reference (used to distill hard/yellow role labels & verbatim skill spans; zero extra API calls run).',
        'empirical_decisions_usd_per_1k': round(dec_usd / max(1, dec_reqs) * 1000.0, 4),
        'empirical_flash_lite_skills_usd_per_1k_standard': round(stages.get('stage2_zh104_skills', {}).get('usd', 0) / max(1, stages.get('stage2_zh104_skills', {}).get('requests', 1)) * 1000.0, 4),
        'empirical_flash_lite_skills_usd_per_1k_compact_json': round(stages.get('v81_stageC_targeted_skills', {}).get('usd', 0) / max(1, stages.get('v81_stageC_targeted_skills', {}).get('requests', 1)) * 1000.0, 4),
        'projected_full_corpus_820k_role_usd': round((dec_usd / max(1, dec_reqs)) * corpus_n, 2),
        'projected_full_corpus_820k_skill_usd_standard': round((stages.get('stage2_zh104_skills', {}).get('usd', 0) / max(1, stages.get('stage2_zh104_skills', {}).get('requests', 1))) * corpus_n, 2),
        'projected_full_corpus_820k_skill_usd_compact': round((stages.get('v81_stageC_targeted_skills', {}).get('usd', 0) / max(1, stages.get('v81_stageC_targeted_skills', {}).get('requests', 1))) * corpus_n, 2),
        'typical_api_latency_ms_per_doc': '350-900 ms (network + LLM)',
    }


def main():
    v8_vocab = load_taxonomy_vocab(DATA_DIR / 'job_role_taxonomy_v4.csv')
    role_rows = load_jsonl(DATA_DIR / 'roles_v8.jsonl')
    body_rows = load_jsonl(DATA_DIR / 'bodies_v8.jsonl')

    res = {
        'baseline_a_roles': run_baseline_a_roles(role_rows, v8_vocab),
        'baseline_a_skills': run_baseline_a_skills(body_rows),
        'baseline_e_gemini_ref': collect_baseline_e_gemini_reference(),
    }
    out = OUT_DIR / 'baseline_a_and_e.json'
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== BASELINE A & E RESULTS ===')
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
