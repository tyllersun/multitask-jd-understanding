"""P1 Active Learning Flywheel — Offline Pool-Based Simulation (ZERO training, ZERO API calls).

Uses real frozen L2-normalized penultimate embeddings z (384-d) extracted from XData V8.1/V9
over the zero-leakage company-grouped split (train pool=17,733 -> unseen-company test=2,135)
to quantitatively benchmark 4 acquisition strategies across label budgets 5% -> 100%:
  1. random             : Uniform random sampling baseline
  2. entropy            : Predictive Shannon entropy H(p(.|x))
  3. margin             : Margin uncertainty 1 - (p_(1) - p_(2))
  4. xdata_hybrid_al    : Margin + OOT boundary proximity + inverse-tail class prior
                          + strict company diversity cap (max 2 per company per round)

Reports exact L2 Acc, L2 Macro-F1, New-18 Acc, OOT AUROC, and Label Savings % to reach 98% of full-data Macro-F1!
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model import load_taxonomy_vocab
from model_v9 import XDataUnifiedModelV9
from raw_chunker_v9 import MAX_WINDOWS_V9_INFER, pack_raw_jobs_batch_v9
from train_mac import BACKBONE, load_jsonl
from train_v6 import NUM_OOT_PROTOS_V6
from train_v7 import collate_role_v7_batch
import train_v8 as _tv8
from train_v8 import ROLES_V8_PATH, V3_TAX_CSV_PATH, V4_TAX_CSV_PATH, prepare_role_v8_items
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8

CKPT_DIR = ROOT / 'checkpoints'
OUT_JSON = Path(__file__).resolve().parent / 'results' / 'active_learning_simulation.json'


@torch.no_grad()
def _extract_z(model, items: list[dict], pad_id: int, device: torch.device, batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    t0 = time.time()
    for off in range(0, len(items), batch_size):
        batch = items[off: off + batch_size]
        ids, attn, is_t, cm, ht, _, y2, _ = collate_role_v7_batch(batch, pad_id=pad_id, is_xla=False, is_mps=False)
        _, _, _, z, _ = model.forward_role(ids.to(device), attn.to(device), is_t.to(device), cm.to(device), ht.to(device))
        zs.append(z.float().cpu().numpy())
        ys.append(y2.numpy())
        if device.type == 'mps' and (off // batch_size) % 20 == 0:
            torch.mps.empty_cache()
        if (off + batch_size) % 2000 < batch_size:
            print(f'  [ExtractZ] {min(len(items), off + batch_size)}/{len(items)} ({time.time()-t0:.1f}s)', flush=True)
    return np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)


def _eval_probe(clf: LogisticRegression, X_te: np.ndarray, y_te: np.ndarray, num_l2: int, new18_mask: np.ndarray) -> dict:
    probs = clf.predict_proba(X_te)
    classes = clf.classes_
    full_p = np.zeros((len(X_te), num_l2 + 1), dtype=np.float64)
    full_p[:, classes] = probs

    in_m = y_te < num_l2
    pred_in = full_p[:, :num_l2].argmax(axis=1)
    l2_acc = float((pred_in[in_m] == y_te[in_m]).mean())
    macro_f1 = float(f1_score(y_te[in_m], pred_in[in_m], average='macro', zero_division=0))
    new18_acc = float((pred_in[new18_mask] == y_te[new18_mask]).mean()) if new18_mask.any() else 0.0
    y_oot = (y_te == num_l2).astype(np.int32)
    oot_auroc = float(roc_auc_score(y_oot, full_p[:, num_l2])) if y_oot.any() else 0.0
    return {
        'l2_acc': round(l2_acc, 4),
        'l2_macro_f1': round(macro_f1, 4),
        'new18_l2_acc': round(new18_acc, 4),
        'oot_auroc': round(oot_auroc, 4),
    }


def _simulate_strategy(
    strategy: str,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    co_pool: list[str],
    X_te: np.ndarray,
    y_te: np.ndarray,
    num_l2: int,
    new18_mask: np.ndarray,
    budgets_pct: list[int],
    seed: int = 2028,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    n_total = len(X_pool)

    # Seed round (5%): stratified minimum 2 per class + random fill so all strategies start from IDENTICAL initial labeled set!
    labeled_idx: list[int] = []
    used = np.zeros(n_total, dtype=bool)
    for c in range(num_l2 + 1):
        c_idxs = np.where(y_pool == c)[0]
        if len(c_idxs) > 0:
            take = rng.choice(c_idxs, size=min(2, len(c_idxs)), replace=False).tolist()
            for idx in take:
                if not used[idx]:
                    used[idx] = True
                    labeled_idx.append(int(idx))
    init_target = int(round(n_total * budgets_pct[0] / 100.0))
    rem_init = np.where(~used)[0]
    if len(labeled_idx) < init_target:
        extra = rng.choice(rem_init, size=min(init_target - len(labeled_idx), len(rem_init)), replace=False).tolist()
        for idx in extra:
            used[idx] = True
            labeled_idx.append(int(idx))

    curve = []
    clf = None
    for b_idx, pct in enumerate(budgets_pct):
        target_n = n_total if pct >= 100 else int(round(n_total * pct / 100.0))
        if b_idx > 0 and len(labeled_idx) < target_n:
            need = target_n - len(labeled_idx)
            unlab = np.where(~used)[0]
            if strategy == 'random' or len(unlab) <= need:
                chosen = rng.choice(unlab, size=min(need, len(unlab)), replace=False).tolist()
            else:
                # Score unlabeled pool using current model
                assert clf is not None
                probs_u = clf.predict_proba(X_pool[unlab])
                full_u = np.zeros((len(unlab), num_l2 + 1), dtype=np.float64)
                full_u[:, clf.classes_] = probs_u
                if strategy == 'entropy':
                    scores = -(full_u * np.log(np.clip(full_u, 1e-12, 1.0))).sum(axis=1)
                    order = np.argsort(-scores)
                    chosen = [int(unlab[i]) for i in order[:need]]
                elif strategy == 'margin':
                    sp = np.sort(full_u, axis=1)
                    scores = 1.0 - (sp[:, -1] - sp[:, -2])
                    order = np.argsort(-scores)
                    chosen = [int(unlab[i]) for i in order[:need]]
                elif strategy == 'xdata_hybrid_al':
                    sp = np.sort(full_u, axis=1)
                    margin_u = 1.0 - (sp[:, -1] - sp[:, -2])
                    p_oot = full_u[:, num_l2]
                    p_in_max = full_u[:, :num_l2].max(axis=1)
                    oot_border = 1.0 - np.abs(p_oot - p_in_max)  # peaks when near OOT decision boundary
                    pred_c = full_u.argmax(axis=1)
                    lab_counts = Counter(y_pool[labeled_idx].tolist())
                    tail_w = np.array([1.0 / np.sqrt(max(1.0, lab_counts.get(int(c), 0))) for c in pred_c], dtype=np.float64)
                    tail_w = tail_w / max(1e-6, tail_w.max())
                    scores = 0.55 * margin_u + 0.25 * oot_border + 0.20 * tail_w
                    order = np.argsort(-scores)
                    # Enforce company diversity cap (max 2 samples per company per acquisition cycle)
                    chosen = []
                    co_cap = Counter()
                    overflow = []
                    for i in order:
                        idx_u = int(unlab[i])
                        co = co_pool[idx_u]
                        if co and co_cap[co] >= 2:
                            overflow.append(idx_u)
                            continue
                        if co:
                            co_cap[co] += 1
                        chosen.append(idx_u)
                        if len(chosen) >= need:
                            break
                    if len(chosen) < need:
                        chosen.extend(overflow[: need - len(chosen)])
                else:
                    raise ValueError(strategy)
            for idx in chosen:
                used[idx] = True
                labeled_idx.append(idx)

        clf = LogisticRegression(C=6.0, max_iter=500, random_state=seed)
        clf.fit(X_pool[labeled_idx], y_pool[labeled_idx])
        m = _eval_probe(clf, X_te, y_te, num_l2, new18_mask)
        curve.append({'budget_pct': pct, 'n_labeled': len(labeled_idx), **m})
    return curve


def main():
    t0 = time.time()
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    v7_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4 = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])
    num_l2 = len(v8_vocab['l2_labels'])
    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tok.pad_token_id or 1)
    role_rows = load_jsonl(ROLES_V8_PATH)

    orig_pack = _tv8.pack_raw_jobs_batch
    _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: pack_raw_jobs_batch_v9(rows, tokenizer, max_windows=MAX_WINDOWS_V9_INFER)
    try:
        splits = prepare_role_v8_items(role_rows, tok, v8_vocab, new_v4, splits_keep=('train', 'test'))
    finally:
        _tv8.pack_raw_jobs_batch = orig_pack

    l2_map, l1_map = v8_vocab['l2_to_idx'], v8_vocab['l1_to_idx']
    tr_raw = [
        r for r in role_rows if r.get('split') == 'train'
        and ((r['role_id'] == 'unknown' and r['role_family'] == 'unknown') or (r['role_id'] in l2_map and r['role_family'] in l1_map))
    ]
    co_pool = [str(r.get('company_name') or '').strip().lower() for r in tr_raw]
    assert len(co_pool) == len(splits['train'])

    model = XDataUnifiedModelV9(
        BACKBONE, num_l2=num_l2, num_l1=len(v8_vocab['l1_labels']),
        num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
    )
    model.load_state_dict(torch.load(CKPT_DIR / 'xdata_unified_fp32_v9.pt', map_location='cpu'), strict=True)
    model.to(dev).eval()

    # Sort by num_windows before batched extraction to avoid padding 1-window docs to K=8!
    tr_items = splits['train']
    te_items = splits['test']
    tr_order = sorted(range(len(tr_items)), key=lambda i: (tr_items[i]['num_windows'], tr_items[i]['max_win_len']))
    te_order = sorted(range(len(te_items)), key=lambda i: (te_items[i]['num_windows'], te_items[i]['max_win_len']))

    print(f'[ALSim] Extracting frozen V9 embeddings (length-bucketed, bs=8) for train pool ({len(tr_items)}) and test ({len(te_items)})...', flush=True)
    X_tr_ord, y_tr_ord = _extract_z(model, [tr_items[i] for i in tr_order], pad_id, dev, batch_size=8)
    X_te_ord, y_te_ord = _extract_z(model, [te_items[i] for i in te_order], pad_id, dev, batch_size=8)
    X_pool = np.empty_like(X_tr_ord); y_pool = np.empty_like(y_tr_ord)
    for pos, orig_i in enumerate(tr_order):
        X_pool[orig_i] = X_tr_ord[pos]; y_pool[orig_i] = y_tr_ord[pos]
    X_te = np.empty_like(X_te_ord); y_te = np.empty_like(y_te_ord)
    for pos, orig_i in enumerate(te_order):
        X_te[orig_i] = X_te_ord[pos]; y_te[orig_i] = y_te_ord[pos]
    del model
    if dev.type == 'mps':
        torch.mps.empty_cache()

    new18_mask = np.array([x['is_new_v4'] for x in splits['test']], dtype=bool) & (y_te < num_l2)
    budgets = [5, 10, 15, 20, 30, 50, 75, 100]

    curves = {}
    for strat in ('random', 'entropy', 'margin', 'xdata_hybrid_al'):
        print(f'[ALSim] Simulating strategy={strat}...', flush=True)
        curves[strat] = _simulate_strategy(strat, X_pool, y_pool, co_pool, X_te, y_te, num_l2, new18_mask, budgets)
        pts = ' | '.join(f'{c["budget_pct"]}%: MF1={c["l2_macro_f1"]:.4f}' for c in curves[strat])
        print(f'  [{strat:16s}] {pts}', flush=True)

    full_mf1 = curves['random'][-1]['l2_macro_f1']
    target_99 = 0.99 * full_mf1
    target_98 = 0.98 * full_mf1
    efficiency = {}
    for strat, pts in curves.items():
        b98 = next((p['budget_pct'] for p in pts if p['l2_macro_f1'] >= target_98), 100)
        b99 = next((p['budget_pct'] for p in pts if p['l2_macro_f1'] >= target_99), 100)
        efficiency[strat] = {'pct_to_reach_98pct_full_mf1': b98, 'pct_to_reach_99pct_full_mf1': b99, 'mf1_at_20pct': next(p['l2_macro_f1'] for p in pts if p['budget_pct'] == 20)}

    out = {
        'pool_size': int(len(X_pool)),
        'test_size': int(len(X_te)),
        'full_data_macro_f1': full_mf1,
        'efficiency_summary': efficiency,
        'curves': curves,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[ALSim] Saved {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
