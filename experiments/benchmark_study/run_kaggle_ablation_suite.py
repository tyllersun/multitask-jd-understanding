"""Unified Zero-Leakage Comparative Benchmark & Ablation Suite for XData (ZERO API calls).

All models are trained & evaluated on the EXACT SAME company-grouped, SimHash-deduped splits:
- Roles: data/roles_v8.jsonl (train=17,733 / val=2,722 / test=2,135; train ∩ test = 0 companies)
- Skills: data/bodies_v8.jsonl (train=17,212 / val=3,435 / test=1,997; train ∩ test = 0 companies)

Supported --models:
  baseline_b_e5_linear    : E5-small (118M) + single 512-tok window + flat Linear(82) Role head
  baseline_c_e5_bio       : E5-small (118M) + single 512-tok window + standard 35-tag BIO Skill head
  baseline_d_xlmr         : XLM-RoBERTa-base (278M) + flat Role + BIO Skill multi-task baseline
  xdata_v8_pre_expansion  : V8 architecture on pre-expansion train set (isolates Data Engineering gain)
  ablation_no_pcgrad      : V8.1 architecture without PCGrad
  ablation_single_window  : V8.1 architecture restricted to K=1 window (isolates Multi-Window gain)
  xdata_v9_sp_dychunk     : XData V9 (Salience-Pruned Dynamic-K K<=8 + ChunkRoPE + Zone-Gated Pooling)
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

from infer import _trim_raw_span
from model import SKILL_ASSERTIONS, load_taxonomy_vocab
from model_v8 import XDataUnifiedModelV8
from model_v9 import XDataUnifiedModelV9
from raw_chunker import (
    LZONE_NEGATED,
    MAX_SPAN_WIDTH_V7,
    NUM_LATENT_ZONES,
    pack_raw_jobs_batch,
)
from raw_chunker_v9 import (
    MAX_WINDOWS_V9_INFER,
    MAX_WINDOWS_V9_TRAIN,
    pack_raw_jobs_batch_v9,
)
from role_calibration import fit_role_temperatures
from train_mac import BACKBONE, DATA_DIR, eval_oot_rejection, eval_roles_metrics, load_jsonl
from train_v6 import (
    NUM_OOT_PROTOS_V6,
    OnlineSphericalEMeansOOT,
    oot_orthogonality_loss,
    spherical_emeans_init,
)
from train_v7 import (
    _autocast_ctx,
    _split_mps_microbatches,
    banded_pu_global_pointer_loss,
    build_sibling_mask,
    collate_body_v7_batch,
    collate_lexicon_v7_batch,
    collate_role_v7_batch,
    extract_oot_z_v7,
    make_v7_bucketed_batches,
    predict_role_v7_logits,
    static_bidirectional_oot_margin_loss,
    static_hard_confusion_margin_loss,
    static_sibling_margin_loss,
)
from train_v8 import (
    BODIES_V8_PATH,
    CONFUSION_ROLES,
    LEXICON_V8_PATH,
    ROLES_V8_PATH,
    V3_TAX_CSV_PATH,
    V4_TAX_CSV_PATH,
    _apply_pcgrad,
    _harmonic,
    eval_body_v8_fast,
    prepare_body_v8_items,
    prepare_lexicon_v8_items,
    prepare_role_v8_items,
)
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8, SKILL_CAT_V8_TO_IDX

ASRT_TO_IDX = {a: i for i, a in enumerate(SKILL_ASSERTIONS)}
WEAK_CATS = ('healthcare_clinical', 'finance_legal', 'construction_mep', 'business')


def _make_grad_scaler(device: torch.device):
    enabled = (device.type == 'cuda')
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _save_result(out_dir: Path, name: str, payload: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f'{name}.json'
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n[Saved] {p.name}:\n{json.dumps(payload, ensure_ascii=False, indent=2)}', flush=True)


def _eval_flat_role_logits(
    logits_va: np.ndarray,
    y_va: np.ndarray,
    logits_te: np.ndarray,
    y_te: np.ndarray,
    te_rows: list[dict],
    v8_vocab: dict,
    new_v4_roles: set[str],
) -> dict:
    """Unified role metrics for flat softmax baselines (Baseline B / Baseline D)."""
    num_l2 = len(v8_vocab['l2_labels'])
    parent_idx = np.asarray(v8_vocab['parent_l1_idx'], dtype=np.int64)

    def _sm(x):
        x = x.astype(np.float64)
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    p_va = _sm(logits_va)
    p_te = _sm(logits_te)

    # Tune OOT / max-prob threshold on val
    va_in = y_va < num_l2
    va_oot = y_va == num_l2
    best_thr, best_hm = 0.35, -1.0
    for thr in np.linspace(0.15, 0.80, 27):
        p_in = p_va[:, :num_l2].max(axis=1)
        pred_oot = (p_va[:, num_l2] >= p_in) | (p_in < thr)
        rec = float(pred_oot[va_oot].mean()) if va_oot.any() else 0.0
        ret = float((~pred_oot[va_in]).mean()) if va_in.any() else 0.0
        hm = _harmonic(rec, ret)
        if hm > best_hm:
            best_hm = hm
            best_thr = float(thr)

    in_mask = y_te < num_l2
    oot_mask = y_te == num_l2
    p_in_te = p_te[:, :num_l2]
    pred_l2 = p_in_te.argmax(axis=1)
    l2_acc = float((pred_l2[in_mask] == y_te[in_mask]).mean())

    f1s = []
    for c in range(num_l2):
        gt = (y_te[in_mask] == c)
        pr = (pred_l2[in_mask] == c)
        if not gt.any() and not pr.any():
            continue
        tp = int((gt & pr).sum())
        fp = int((~gt & pr).sum())
        fn = int((gt & ~pr).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    l2_macro_f1 = float(np.mean(f1s))

    y_l1 = np.where(in_mask, parent_idx[np.minimum(y_te, num_l2 - 1)], -1)
    pred_l1 = parent_idx[pred_l2]
    l1_acc = float((pred_l1[in_mask] == y_l1[in_mask]).mean())

    new18_mask = np.array([(r.get('role_id') in new_v4_roles) for r in te_rows]) & in_mask
    long_mask = np.array([len(r.get('body') or '') >= 750 for r in te_rows]) & in_mask
    ultra_long_mask = np.array([len(r.get('body') or '') >= 1800 for r in te_rows]) & in_mask

    conf_te = p_in_te.max(axis=1)
    hi_mask = in_mask & (conf_te >= 0.70)
    pred_oot_te = (p_te[:, num_l2] >= conf_te) | (conf_te < best_thr)
    acc_mask = in_mask & (~pred_oot_te)

    return {
        'l1_acc': round(l1_acc, 4),
        'l2_acc': round(l2_acc, 4),
        'l2_macro_f1': round(l2_macro_f1, 4),
        'new18_l2_acc': round(float((pred_l2[new18_mask] == y_te[new18_mask]).mean()), 4) if new18_mask.any() else 0.0,
        'long_l2_acc': round(float((pred_l2[long_mask] == y_te[long_mask]).mean()), 4) if long_mask.any() else 0.0,
        'ultra_long_l2_acc': round(float((pred_l2[ultra_long_mask] == y_te[ultra_long_mask]).mean()), 4) if ultra_long_mask.any() else 0.0,
        'ultra_long_n': int(ultra_long_mask.sum()),
        'conf70_cov': round(float(hi_mask.sum() / max(1, in_mask.sum())), 4),
        'conf70_acc': round(float((pred_l2[hi_mask] == y_te[hi_mask]).mean()), 4) if hi_mask.any() else 0.0,
        'oot_rejection_recall': round(float(pred_oot_te[oot_mask].mean()), 4) if oot_mask.any() else 0.0,
        'in_taxonomy_retention': round(float((~pred_oot_te[in_mask]).mean()), 4) if in_mask.any() else 0.0,
        'accepted_l2_acc': round(float((pred_l2[acc_mask] == y_te[acc_mask]).mean()), 4) if acc_mask.any() else 0.0,
    }


# ==============================================================================
# BASELINE B: E5-small + Single-Window 512 + Flat Linear Head (Roles)
# ==============================================================================
def run_baseline_b_or_d_role(
    backbone_name: str,
    model_label: str,
    role_rows: list[dict],
    v8_vocab: dict,
    new_v4_roles: set[str],
    device: torch.device,
    *,
    epochs: int = 3,
    batch_size: int = 24,
    lr: float = 3e-5,
) -> dict:
    t0 = time.time()
    torch.manual_seed(2028)
    np.random.seed(2028)
    random.seed(2028)

    tok = AutoTokenizer.from_pretrained(backbone_name, use_fast=True)
    num_l2 = len(v8_vocab['l2_labels'])
    l2_to_idx = {lbl: i for i, lbl in enumerate(v8_vocab['l2_labels'])}

    tr = [r for r in role_rows if r['split'] == 'train']
    va = [r for r in role_rows if r['split'] == 'val']
    te = [r for r in role_rows if r['split'] == 'test']

    def _enc(rows):
        texts = [f"Title: {(r.get('title') or '').strip()}\n{(r.get('body') or '')[:2200]}" for r in rows]
        y = np.array([l2_to_idx.get(r.get('role_id') or 'unknown', num_l2) for r in rows], dtype=np.int64)
        return texts, y

    tr_x, tr_y = _enc(tr)
    va_x, va_y = _enc(va)
    te_x, te_y = _enc(te)

    class FlatRoleClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(backbone_name)
            h = int(self.enc.config.hidden_size)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(h, num_l2 + 1)

        def forward(self, input_ids, attention_mask):
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).float()
            pooled = (out.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return self.head(self.drop(pooled))

    model = FlatRoleClassifier().to(device)
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = _make_grad_scaler(device)
    total_steps = epochs * math.ceil(len(tr_x) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, total_steps), pct_start=0.08)

    print(f'[{model_label}] Training {backbone_name} ({n_params_m}M params) on tr={len(tr_x)} for {epochs} epochs...', flush=True)
    idxs = list(range(len(tr_x)))
    for ep in range(epochs):
        random.shuffle(idxs)
        model.train()
        losses = []
        for off in range(0, len(idxs), batch_size):
            b_idx = idxs[off: off + batch_size]
            enc = tok([tr_x[i] for i in b_idx], padding=True, truncation=True, max_length=512, return_tensors='pt')
            yb = torch.tensor(tr_y[b_idx], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
                loss = F.cross_entropy(logits, yb, label_smoothing=0.04)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.item()))
        print(f'  [{model_label}] epoch {ep+1}/{epochs} loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s)', flush=True)

    @torch.no_grad()
    def _predict(texts, _model=model):
        _model.eval()
        out_l = []
        t_inf0 = time.time()
        for off in range(0, len(texts), 32):
            enc = tok(texts[off: off + 32], padding=True, truncation=True, max_length=512, return_tensors='pt')
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out_l.append(_model(enc['input_ids'].to(device), enc['attention_mask'].to(device)).float().cpu().numpy())
        ms = (time.time() - t_inf0) * 1000.0 / max(1, len(texts))
        return np.concatenate(out_l, axis=0), ms

    va_l, _ = _predict(va_x)
    te_l, gpu_ms = _predict(te_x)
    metrics = _eval_flat_role_logits(va_l, va_y, te_l, te_y, te, v8_vocab, new_v4_roles)
    metrics.update({
        'model': model_label,
        'backbone': backbone_name,
        'params_m': n_params_m,
        'gpu_latency_ms_per_doc': round(gpu_ms, 3),
        'train_elapsed_sec': round(time.time() - t0, 1),
    })
    del model, opt
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return metrics


# ==============================================================================
# BASELINE C (and D-Skill): Single-Window 512 + Standard BIO Tagging (35 tags)
# ==============================================================================
def run_bio_skill_baseline(
    backbone_name: str,
    model_label: str,
    body_rows: list[dict],
    lexicon: dict,
    device: torch.device,
    *,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 3e-5,
) -> dict:
    t0 = time.time()
    torch.manual_seed(2028)
    np.random.seed(2028)
    random.seed(2028)

    tok = AutoTokenizer.from_pretrained(backbone_name, use_fast=True)
    num_cats = len(SKILL_CATEGORIES_V8)
    # 0=O, 1..17=B-cat, 18..34=I-cat
    num_bio_tags = 1 + 2 * num_cats
    excluded = set(lexicon.get('excluded_non_skills') or ())

    def _prepare(rows):
        out = []
        for r in rows:
            body = (r.get('body') or '')[:2600]
            enc = tok(body, truncation=True, max_length=512, return_offsets_mapping=True)
            ids = enc['input_ids']
            offs = enc['offset_mapping']
            y_bio = [0] * len(ids)
            y_asrt = [-100] * len(ids)
            for idx_t, (s, e) in enumerate(offs):
                if s == e:
                    y_bio[idx_t] = -100
            gold_skills = []
            for sp in (r.get('skills') or ()):
                if sp.get('assertion') == 'negated':
                    continue
                term = (sp.get('term') or '').strip()
                cat = sp.get('skill_category') or 'other'
                asrt = sp.get('assertion') or 'mentioned'
                if not term or cat not in SKILL_CAT_V8_TO_IDX:
                    continue
                gold_skills.append({'term': term, 'skill_category': cat, 'assertion': asrt})
                c_idx = SKILL_CAT_V8_TO_IDX[cat]
                a_idx = ASRT_TO_IDX.get(asrt, 2)
                pos = 0
                while True:
                    found = body.find(term, pos)
                    if found < 0:
                        break
                    end = found + len(term)
                    pos = end
                    tok_span = [i for i, (ts, te_) in enumerate(offs) if te_ > ts and ts < end and te_ > found]
                    if tok_span:
                        y_bio[tok_span[0]] = 1 + c_idx
                        y_asrt[tok_span[0]] = a_idx
                        for ti in tok_span[1:]:
                            y_bio[ti] = 1 + num_cats + c_idx
                            y_asrt[ti] = a_idx
            out.append({
                'ids': ids, 'offs': offs, 'y_bio': y_bio, 'y_asrt': y_asrt,
                'raw_body': body, 'gold_skills': gold_skills,
            })
        return out

    tr = _prepare([r for r in body_rows if r['split'] == 'train'])
    te = _prepare([r for r in body_rows if r['split'] == 'test'])

    class BioSkillTagger(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(backbone_name)
            h = int(self.enc.config.hidden_size)
            self.drop = nn.Dropout(0.1)
            self.bio_head = nn.Linear(h, num_bio_tags)
            self.asrt_head = nn.Linear(h, len(SKILL_ASSERTIONS))

        def forward(self, input_ids, attention_mask):
            h = self.drop(self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float())
            return self.bio_head(h), self.asrt_head(h)

    model = BioSkillTagger().to(device)
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    pad_id = int(tok.pad_token_id or 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = _make_grad_scaler(device)
    total_steps = epochs * math.ceil(len(tr) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, total_steps), pct_start=0.08)

    def _collate(batch):
        ml = max(len(x['ids']) for x in batch)
        ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), ml), dtype=torch.long)
        yb = torch.full((len(batch), ml), -100, dtype=torch.long)
        ya = torch.full((len(batch), ml), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            l = len(x['ids'])
            ids[i, :l] = torch.tensor(x['ids'], dtype=torch.long)
            attn[i, :l] = 1
            yb[i, :l] = torch.tensor(x['y_bio'], dtype=torch.long)
            ya[i, :l] = torch.tensor(x['y_asrt'], dtype=torch.long)
        return ids, attn, yb, ya

    print(f'[{model_label}] Training BIO tagger ({backbone_name}, {n_params_m}M) on tr={len(tr)} for {epochs} epochs...', flush=True)
    for ep in range(epochs):
        random.shuffle(tr)
        model.train()
        losses = []
        for off in range(0, len(tr), batch_size):
            ids, attn, yb, ya = _collate(tr[off: off + batch_size])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                b_l, a_l = model(ids.to(device), attn.to(device))
                loss_b = F.cross_entropy(b_l.reshape(-1, num_bio_tags), yb.to(device).reshape(-1), ignore_index=-100)
                if (ya >= 0).any():
                    loss_a = F.cross_entropy(a_l.reshape(-1, len(SKILL_ASSERTIONS)), ya.to(device).reshape(-1), ignore_index=-100)
                else:
                    loss_a = 0.0
                loss = loss_b + 0.5 * loss_a
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.item()))
        print(f'  [{model_label}] epoch {ep+1}/{epochs} loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s)', flush=True)

    # Evaluate on full test set
    model.eval()
    tp = fp = fn = tp_cat = 0
    tp_asc = fn_asc = tp_cjk = fn_cjk = 0
    asrt_hit = asrt_tot = 0
    by_cat = {c: Counter() for c in SKILL_CATEGORIES_V8}
    t_inf0 = time.time()
    with torch.no_grad():
        for off in range(0, len(te), 24):
            batch = te[off: off + 24]
            ids, attn, _, _ = _collate(batch)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                b_l, a_l = model(ids.to(device), attn.to(device))
            b_pred = b_l.argmax(dim=-1).cpu().numpy()
            a_pred = a_l.argmax(dim=-1).cpu().numpy()
            for bi, ex in enumerate(batch):
                raw_body = ex['raw_body']
                offs = ex['offs']
                tags = b_pred[bi, :len(offs)]
                asrts = a_pred[bi, :len(offs)]
                preds = {}
                cur_s = cur_e = cur_cat = cur_a = None
                for ti, tag in enumerate(tags):
                    s, e = offs[ti]
                    if s == e:
                        tag = 0
                    if 1 <= tag <= num_cats:
                        if cur_s is not None:
                            rs, re_ = _trim_raw_span(raw_body, cur_s, cur_e)
                            term = raw_body[rs:re_]
                            nt = normalize(term)
                            if nt and nt not in excluded and not body_rules.NON_SKILL.match(term) and nt not in preds:
                                preds[nt] = (SKILL_CATEGORIES_V8[cur_cat], SKILL_ASSERTIONS[cur_a])
                        cur_s, cur_e, cur_cat, cur_a = s, e, int(tag - 1), int(asrts[ti])
                    elif tag > num_cats and cur_s is not None and int(tag - 1 - num_cats) == cur_cat:
                        cur_e = e
                    else:
                        if cur_s is not None:
                            rs, re_ = _trim_raw_span(raw_body, cur_s, cur_e)
                            term = raw_body[rs:re_]
                            nt = normalize(term)
                            if nt and nt not in excluded and not body_rules.NON_SKILL.match(term) and nt not in preds:
                                preds[nt] = (SKILL_CATEGORIES_V8[cur_cat], SKILL_ASSERTIONS[cur_a])
                            cur_s = cur_e = cur_cat = cur_a = None
                if cur_s is not None:
                    rs, re_ = _trim_raw_span(raw_body, cur_s, cur_e)
                    term = raw_body[rs:re_]
                    nt = normalize(term)
                    if nt and nt not in excluded and not body_rules.NON_SKILL.match(term) and nt not in preds:
                        preds[nt] = (SKILL_CATEGORIES_V8[cur_cat], SKILL_ASSERTIONS[cur_a])

                gold = {}
                for sp in ex['gold_skills']:
                    nt = normalize(sp['term'])
                    if nt:
                        gold[nt] = (sp['skill_category'], sp['assertion'])
                g_set, p_set = set(gold), set(preds)
                tp += len(g_set & p_set)
                fp += len(p_set - g_set)
                fn += len(g_set - p_set)
                for k in g_set:
                    gc_, ga_ = gold[k]
                    is_asc = all(ord(ch) < 128 for ch in k)
                    if k in p_set:
                        pc_, pa_ = preds[k]
                        if pc_ == gc_:
                            tp_cat += 1
                            by_cat[gc_]['tp'] += 1
                        else:
                            by_cat[gc_]['fn'] += 1
                        asrt_tot += 1
                        if pa_ == ga_:
                            asrt_hit += 1
                        if is_asc:
                            tp_asc += 1
                        else:
                            tp_cjk += 1
                    else:
                        by_cat[gc_]['fn'] += 1
                        if is_asc:
                            fn_asc += 1
                        else:
                            fn_cjk += 1
                for k in (p_set - g_set):
                    by_cat[preds[k][0]]['fp'] += 1

    gpu_ms = (time.time() - t_inf0) * 1000.0 / max(1, len(te))
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = _harmonic(p, r)
    cat_f1 = 2 * tp_cat / max(1, 2 * tp_cat + (tp - tp_cat) + fp + fn)
    del model, opt
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {
        'model': model_label,
        'backbone': backbone_name,
        'params_m': n_params_m,
        'test_docs': len(te),
        'term_p': round(p, 4),
        'term_r': round(r, 4),
        'term_f1': round(f1, 4),
        'exact_term_cat_f1': round(cat_f1, 4),
        'ascii_r': round(tp_asc / max(1, tp_asc + fn_asc), 4),
        'cjk_r': round(tp_cjk / max(1, tp_cjk + fn_cjk), 4),
        'matched_assert_acc': round(asrt_hit / max(1, asrt_tot), 4),
        'weak_domain_recall': {
            c: round(by_cat[c]['tp'] / max(1, by_cat[c]['tp'] + by_cat[c]['fn']), 4)
            for c in WEAK_CATS
        },
        'gpu_latency_ms_per_doc': round(gpu_ms, 3),
        'train_elapsed_sec': round(time.time() - t0, 1),
    }


# ==============================================================================
# UNIFIED ABLATION & XDATA V9 RUNNER (V8 pre-exp, -PCGrad, K=1, V9 SP-DyChunk)
# ==============================================================================
def run_unified_variant(
    variant_name: str,
    role_rows: list[dict],
    body_rows: list[dict],
    lexicon: dict,
    v8_vocab: dict,
    new_v4_roles: set[str],
    device: torch.device,
    *,
    steps: int = 3000,
    use_pcgrad: bool = True,
    pre_expansion_only: bool = False,
    max_windows_train: int = 4,
    max_windows_eval: int = 4,
    use_v9: bool = False,
    save_ckpt_path: Path | None = None,
) -> dict:
    """Train & evaluate a controlled V8/V8.1/V9 variant on the EXACT SAME test split."""
    t0 = time.time()
    rng = random.Random(2028)
    torch.manual_seed(2028)
    np.random.seed(2028)

    tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True)
    pad_id = int(tok.pad_token_id or 1)

    # Filter ONLY train rows when isolating pre-expansion Data Engineering gain; NEVER touch val/test!
    r_rows_use = [
        r for r in role_rows
        if (r['split'] != 'train') or (not pre_expansion_only) or (not str(r.get('role_classification_source') or '').startswith('v81_'))
    ]
    b_rows_use = [
        r for r in body_rows
        if (r['split'] != 'train') or (not pre_expansion_only) or (not str(r.get('augmentation_source') or '').startswith('v81_'))
    ]

    # Swap packer cleanly for V9 (Dynamic-K overlap + salience pruning) or K=1 ablation
    import train_v8 as _tv8
    orig_pack = _tv8.pack_raw_jobs_batch
    try:
        if use_v9:
            _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: pack_raw_jobs_batch_v9(
                rows, tokenizer, max_windows=max_windows_train,
            )
            role_tr_splits = prepare_role_v8_items(r_rows_use, tok, v8_vocab, new_v4_roles, splits_keep=('train',))
            body_tr_splits = prepare_body_v8_items(b_rows_use, tok, splits_keep=('train',), lexicon=lexicon)
            _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: pack_raw_jobs_batch_v9(
                rows, tokenizer, max_windows=max_windows_eval,
            )
            role_vt_splits = prepare_role_v8_items(r_rows_use, tok, v8_vocab, new_v4_roles, splits_keep=('val', 'test'))
            body_vt_splits = prepare_body_v8_items(b_rows_use, tok, splits_keep=('val', 'test'), lexicon=lexicon)
        else:
            _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: orig_pack(
                rows, tokenizer, max_windows=max_windows_train,
            )
            role_tr_splits = prepare_role_v8_items(r_rows_use, tok, v8_vocab, new_v4_roles, splits_keep=('train',))
            body_tr_splits = prepare_body_v8_items(b_rows_use, tok, splits_keep=('train',), lexicon=lexicon)
            _tv8.pack_raw_jobs_batch = lambda rows, tokenizer, **kw: orig_pack(
                rows, tokenizer, max_windows=max_windows_eval,
            )
            role_vt_splits = prepare_role_v8_items(r_rows_use, tok, v8_vocab, new_v4_roles, splits_keep=('val', 'test'))
            body_vt_splits = prepare_body_v8_items(b_rows_use, tok, splits_keep=('val', 'test'), lexicon=lexicon)
    finally:
        _tv8.pack_raw_jobs_batch = orig_pack

    role_tr, role_va, role_te = role_tr_splits['train'], role_vt_splits['val'], role_vt_splits['test']
    body_tr, body_va, body_te = body_tr_splits['train'], body_vt_splits['val'], body_vt_splits['test']
    lex_items = prepare_lexicon_v8_items(lexicon, tok)

    num_l2_tax = len(v8_vocab['l2_labels'])
    num_l1_tax = len(v8_vocab['l1_labels'])
    c2 = Counter(x['y_l2'] for x in role_tr)
    c1 = Counter(x['y_l1'] for x in role_tr)
    role_counts_arr = np.array([c2.get(i, 0) for i in range(num_l2_tax + 1)], dtype=np.float32)
    n1_all = np.array([c1.get(i, 0) for i in range(num_l1_tax + 1)], dtype=np.float32)
    log_prior_l2 = torch.tensor(np.log(np.maximum(role_counts_arr, 1.0) / max(1.0, role_counts_arr.sum())), dtype=torch.float32, device=device)
    log_prior_l1 = torch.tensor(np.log(np.maximum(n1_all, 1.0) / max(1.0, n1_all.sum())), dtype=torch.float32, device=device)

    c_cat = Counter(sp[2] for x in body_tr for w in x['windows'] for sp in w['spans'])
    arr_cat = np.array([max(1, c_cat.get(i, 0)) for i in range(len(SKILL_CATEGORIES_V8))], dtype=np.float32)
    log_prior_cat = torch.tensor(np.log(arr_cat / arr_cat.sum()), dtype=torch.float32, device=device)
    c_asrt = Counter(sp[3] for x in body_tr for w in x['windows'] for sp in w['spans'])
    arr_asrt = np.array([max(1, c_asrt.get(i, 0)) for i in range(len(SKILL_ASSERTIONS))], dtype=np.float32)
    log_prior_asrt = torch.tensor(np.log(arr_asrt / arr_asrt.sum()), dtype=torch.float32, device=device)
    sibling_mask = build_sibling_mask(v8_vocab['parent_l1_idx'], device=device)

    cls = XDataUnifiedModelV9 if use_v9 else XDataUnifiedModelV8
    model = cls(
        BACKBONE, num_l2=num_l2_tax, num_l1=num_l1_tax,
        num_oot_protos=NUM_OOT_PROTOS_V6, num_skill_cats=len(SKILL_CATEGORIES_V8),
    ).to(device)
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    oot_tr_items = [x for x in role_tr if x['y_l2'] == num_l2_tax]
    z_oot = extract_oot_z_v7(model, oot_tr_items, pad_id=pad_id, device=device, batch_size=16, is_xla=False)
    init_w_oot, _ = spherical_emeans_init(z_oot, NUM_OOT_PROTOS_V6, seed=2028)
    with torch.no_grad():
        model.role_head.w_oot.copy_(torch.from_numpy(init_w_oot).to(device))
    emeans_tracker = OnlineSphericalEMeansOOT(init_w_oot, z_oot, seed=2028)

    role_probs = []
    for x in role_tr:
        mult = (1.8 if x['is_hard'] else 1.0) * (1.6 if x['is_new_v4'] else 1.0) * (1.35 if x['num_windows'] >= 2 else 1.0)
        if x['role_id'] in CONFUSION_ROLES:
            mult *= 1.25
        role_probs.append(mult * float(x['sample_weight']) / math.sqrt(max(1.0, role_counts_arr[x['y_l2']])))
    role_sample_probs = np.array(role_probs, dtype=np.float64)
    role_sample_probs /= role_sample_probs.sum()

    rare_cats = {i for i, cnt in enumerate(arr_cat) if cnt < np.median(arr_cat)}
    body_probs = []
    for x in body_tr:
        m = (1.35 if x['num_windows'] >= 2 else 1.0) * (1.45 if (x['has_cjk_skill'] or x['source'] in ('104', 'taiwanjobs', 'yourator')) else 1.0)
        if any(c in rare_cats for c in x['cats_present']):
            m *= 1.30
        if not any(w['spans'] for w in x['windows']):
            m *= 0.45
        body_probs.append(m)
    body_sample_probs = np.array(body_probs, dtype=np.float64)
    body_sample_probs /= body_sample_probs.sum()

    zone_class_weights = torch.tensor([1.0, 2.2, 1.1, 1.1, 1.4], dtype=torch.float32, device=device)
    model.encoder.embeddings.word_embeddings.requires_grad_(False)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = (
        list(model.cross_chunk.parameters())
        + list(model.zone_head.parameters())
        + list(model.span_head.parameters())
        + list(model.role_head.parameters())
    )
    optimizer = torch.optim.AdamW([
        {'params': enc_params, 'lr': 1.8e-5, 'weight_decay': 0.01},
        {'params': head_params, 'lr': 1.2e-4, 'weight_decay': 0.01},
    ])
    warmup = 100
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))),
    )
    scaler = _make_grad_scaler(device)

    BATCH_BODY, BATCH_ROLE = 10, 20
    body_step_batches, role_step_batches = [], []
    while len(body_step_batches) < steps:
        b_draw = np.random.choice(len(body_tr), size=300 * BATCH_BODY, replace=True, p=body_sample_probs).tolist()
        body_step_batches.extend(make_v7_bucketed_batches(b_draw, body_tr, BATCH_BODY, rng))
    while len(role_step_batches) < steps:
        r_draw = np.random.choice(len(role_tr), size=300 * BATCH_ROLE, replace=True, p=role_sample_probs).tolist()
        role_step_batches.extend(make_v7_bucketed_batches(r_draw, role_tr, BATCH_ROLE, rng))

    print(
        f'[{variant_name}] Training {steps} steps ({n_params_m}M params, pcgrad={use_pcgrad}, '
        f'K_tr={max_windows_train}, K_ev={max_windows_eval}, tr_roles={len(role_tr)}, tr_bodies={len(body_tr)})...',
        flush=True,
    )
    t_tr0 = time.time()
    for step_i in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        b_items = [body_tr[i] for i in body_step_batches[step_i - 1]]
        for mb_i, mb_items in enumerate(_split_mps_microbatches(b_items, device=device, max_windows=12)):
            frac = float(len(mb_items)) / float(len(b_items))
            b_ids, b_attn, _, b_body_m, b_cm, _, y_z, y_bio, y_span, pu_ign, noise_neg, span_t = collate_body_v7_batch(
                mb_items, pad_id=pad_id, header_dropout_p=0.50, rng=rng, is_xla=False, is_mps=False,
            )
            sb_idx, ss_idx, se_idx, y_cat, y_asrt, real_span_count = span_t
            b_ids_d, b_attn_d, b_cm_d, b_body_d = b_ids.to(device), b_attn.to(device), b_cm.to(device), b_body_m.to(device)
            with _autocast_ctx(device, False):
                h_b, z_b = model.encode_windows(b_ids_d, b_attn_d, b_cm_d)
            B_b, K_b, L_b, _ = h_b.shape
            h_b_flat = h_b.float().reshape(B_b * K_b, L_b, -1)
            z_b_flat = z_b.float().reshape(B_b * K_b, L_b, NUM_LATENT_ZONES)
            attn_b_flat = (b_attn_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)
            body_b_flat = (b_body_d * b_cm_d[:, :, None]).reshape(B_b * K_b, L_b)
            band_scores, bio_logits, valid_band = model.span_head.forward_proposal(h_b_flat, attn_b_flat, body_b_flat, z_b_flat)
            loss_span = (
                1.35 * banded_pu_global_pointer_loss(
                    y_span.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                    band_scores, valid_band,
                    pu_ign.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                    noise_neg.reshape(B_b * K_b, L_b, MAX_SPAN_WIDTH_V7).to(device),
                    pos_margin=0.40,
                )
                + 0.5 * F.cross_entropy(bio_logits.float().reshape(-1, 3), y_bio.to(device).reshape(-1), ignore_index=-100)
                + 0.70 * F.cross_entropy(z_b_flat.reshape(-1, NUM_LATENT_ZONES), y_z.to(device).reshape(-1), weight=zone_class_weights, ignore_index=-100)
            )
            if real_span_count > 0:
                cat_l, asrt_l = model.span_head.forward_span_details(h_b_flat, z_b_flat, sb_idx.to(device), ss_idx.to(device), se_idx.to(device))
                loss_span = (
                    loss_span
                    + F.cross_entropy(cat_l.float() + 0.30 * log_prior_cat, y_cat.to(device), ignore_index=-100, label_smoothing=0.04)
                    + 1.40 * F.cross_entropy(asrt_l.float() + 0.30 * log_prior_asrt, y_asrt.to(device), ignore_index=-100, label_smoothing=0.02)
                )
            lex_loss = 0.0
            if lex_items and step_i % 2 == 1 and mb_i == 0:
                l_sample = rng.sample(lex_items, k=min(48, len(lex_items)))
                l_ids, l_mask, lb, ls, le, ly = collate_lexicon_v7_batch(l_sample, pad_id=pad_id, is_xla=False, is_mps=False)
                with _autocast_ctx(device, False):
                    h_lex = model.encoder(input_ids=l_ids.to(device), attention_mask=l_mask.to(device)).last_hidden_state
                h_lex_f = h_lex.float()
                z_lex = model.zone_head(h_lex_f).float()
                lex_cat_l, _ = model.span_head.forward_span_details(h_lex_f, z_lex, lb.to(device), ls.to(device), le.to(device))
                lex_loss = 0.25 * F.cross_entropy(lex_cat_l.float() + 0.35 * log_prior_cat, ly.to(device), label_smoothing=0.05)
            scaler.scale(0.90 * (frac * loss_span + lex_loss)).backward()

        g_skill_enc = None
        if use_pcgrad:
            g_skill_enc = [p.grad.detach().clone() if p.grad is not None else None for p in enc_params]
            for p in enc_params:
                p.grad = None

        r_items = [role_tr[i] for i in role_step_batches[step_i - 1]]
        z_oot_chunks = []
        for mb_items in _split_mps_microbatches(r_items, device=device, max_windows=12):
            frac = float(len(mb_items)) / float(len(r_items))
            r_ids, r_attn, r_it, r_cm, r_ht, r_yz, y2, y1 = collate_role_v7_batch(
                mb_items, pad_id=pad_id, title_dropout_p=0.25, header_dropout_p=0.50, rng=rng, is_xla=False, is_mps=False,
            )
            sample_w = torch.tensor([float(it['sample_weight']) for it in mb_items], dtype=torch.float32, device=device)
            r_ids_d, r_attn_d, r_it_d, r_cm_d, r_ht_d = r_ids.to(device), r_attn.to(device), r_it.to(device), r_cm.to(device), r_ht.to(device)
            y2_dev, y1_dev = y2.to(device), y1.to(device)
            with _autocast_ctx(device, False):
                h_r, z_r = model.encode_windows(r_ids_d, r_attn_d, r_cm_d)
            h_r_f, z_r_f = h_r.float(), z_r.float()
            l2_l, l1_l, cos_l2, z_doc = model.role_head(h_r_f, r_attn_d, r_it_d, r_cm_d, r_ht_d, z_r_f)
            scale_l2 = model.role_head.log_scale_l2.float().exp().clamp(max=64.0)
            cos_oot_max = l2_l[:, num_l2_tax] / scale_l2
            ce_loss = (
                (F.cross_entropy(l2_l + 0.40 * log_prior_l2, y2_dev, reduction='none', label_smoothing=0.04) * sample_w).mean()
                + 0.5 * (F.cross_entropy(l1_l + 0.25 * log_prior_l1, y1_dev, reduction='none', label_smoothing=0.02) * sample_w).mean()
            )
            loss_role = (
                ce_loss
                + 0.30 * F.cross_entropy(z_r_f.reshape(-1, NUM_LATENT_ZONES), r_yz.to(device).reshape(-1), weight=zone_class_weights, ignore_index=-100)
                + 0.35 * static_sibling_margin_loss(cos_l2, y2_dev, sibling_mask, margin=0.18)
                + 0.50 * static_hard_confusion_margin_loss(cos_l2, y2_dev, num_l2_tax, margin=0.20)
                + 0.55 * static_bidirectional_oot_margin_loss(cos_l2, cos_oot_max, y2_dev, sample_w, num_l2_tax, oot_margin=0.16, pos_margin=0.16)
                + 0.08 * oot_orthogonality_loss(model.role_head.w_oot)
            )
            scaler.scale(frac * loss_role).backward()
            with torch.no_grad():
                oot_m = y2_dev == num_l2_tax
                if oot_m.any():
                    z_oot_chunks.append(z_doc.detach()[oot_m])

        scaler.unscale_(optimizer)
        if g_skill_enc is not None:
            _apply_pcgrad(enc_params, g_skill_enc, amp_scale=scaler.get_scale())
            del g_skill_enc
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            scheduler.step()
        with torch.no_grad():
            z_oot_b = torch.cat(z_oot_chunks, dim=0) if z_oot_chunks else torch.empty((0, model.role_head.hidden_size), device=device, dtype=torch.float32)
            emeans_tracker.update_and_revive(model.role_head.w_oot, z_oot_b, step_i, steps)
        if step_i % 500 == 0 or step_i == steps:
            print(f'  [{variant_name}] step {step_i}/{steps} ({time.time()-t_tr0:.1f}s)', flush=True)

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, save_ckpt_path)

    # Full unified evaluation on unseen-company val (calibration) + test!
    va_l2, va_l1, va_y2, _ = predict_role_v7_logits(model, role_va, pad_id, device, batch_size=16, is_xla=False)
    t_inf0 = time.time()
    te_l2, te_l1, te_y2, te_y1 = predict_role_v7_logits(model, role_te, pad_id, device, batch_size=16, is_xla=False)
    role_gpu_ms = (time.time() - t_inf0) * 1000.0 / max(1, len(role_te))

    # Float64 calibration on val (joint in-taxonomy + OOT)
    t2, t1, alpha = fit_role_temperatures(
        va_l2, va_l1, va_y2, v8_vocab,
        bounds=[(0.35, 3.0), (0.35, 3.0), (0.0, 1.5)],
    )
    r_m = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, v8_vocab, t2=t2, t1=t1, alpha=alpha)
    r_m_uncal = eval_roles_metrics(te_l2, te_l1, te_y2, te_y1, v8_vocab, t2=1.0, t1=1.0, alpha=0.45)
    oot_m = eval_oot_rejection(te_l2, te_l1, te_y2, v8_vocab, t2=t2, t1=t1, alpha=alpha)
    oot_uncal = eval_oot_rejection(te_l2, te_l1, te_y2, v8_vocab, t2=1.0, t1=1.0, alpha=0.45)

    # Align test rows in exact order produced by prepare_role_v8_items for length slices
    l2_map_v8, l1_map_v8 = v8_vocab['l2_to_idx'], v8_vocab['l1_to_idx']
    te_raw_aligned = [
        r for r in r_rows_use
        if r.get('split') == 'test'
        and (
            (r['role_id'] == 'unknown' and r['role_family'] == 'unknown')
            or (r['role_id'] in l2_map_v8 and r['role_family'] in l1_map_v8)
        )
    ]
    assert len(te_raw_aligned) == len(role_te), f'Aligned test mismatch: {len(te_raw_aligned)} vs {len(role_te)}'
    new18_idx = [i for i, x in enumerate(role_te) if x['is_new_v4']]
    long_idx = [i for i, r in enumerate(te_raw_aligned) if len(r.get('body') or '') >= 750]
    ultra_idx = [i for i, r in enumerate(te_raw_aligned) if len(r.get('body') or '') >= 1800]

    def _slice_acc(indices: list[int]) -> float:
        if not indices:
            return 0.0
        idx_arr = np.asarray(indices, dtype=np.int64)
        return round(
            float(
                eval_roles_metrics(
                    te_l2[idx_arr], te_l1[idx_arr], te_y2[idx_arr], te_y1[idx_arr],
                    v8_vocab, t2=t2, t1=t1, alpha=alpha,
                )['l2_acc']
            ),
            4,
        )

    new18_l2_acc = _slice_acc(new18_idx)
    long_l2_acc = _slice_acc(long_idx)
    ultra_long_l2_acc = _slice_acc(ultra_idx)

    # Full test body skills evaluation (+ ultra-long slice >= 1800 chars)
    t_sk0 = time.time()
    sp_m = eval_body_v8_fast(model, body_te, pad_id, device, lexicon=lexicon, span_threshold=-0.10, batch_size=10, is_xla=False)
    skill_gpu_ms = (time.time() - t_sk0) * 1000.0 / max(1, len(body_te))
    ultra_body_te = [x for x in body_te if len(x.get('raw_body') or '') >= 1800]
    if ultra_body_te:
        sp_ultra = eval_body_v8_fast(model, ultra_body_te, pad_id, device, lexicon=lexicon, span_threshold=-0.10, batch_size=8, is_xla=False)
        sp_m['ultra_long_term_f1'] = sp_ultra['term_f1']
        sp_m['ultra_long_term_r'] = sp_ultra['term_r']
        sp_m['ultra_long_n'] = len(ultra_body_te)
    sp_m['gpu_latency_ms_per_doc'] = round(skill_gpu_ms, 3)

    del model, optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return {
        'model': variant_name,
        'params_m': n_params_m,
        'steps': steps,
        'use_pcgrad': use_pcgrad,
        'pre_expansion_only': pre_expansion_only,
        'max_windows_train': max_windows_train,
        'max_windows_eval': max_windows_eval,
        'use_v9': use_v9,
        'calibration_float64': {'t1': round(float(t1), 4), 't2': round(float(t2), 4), 'alpha': round(float(alpha), 4)},
        'role_test': {
            'l1_acc': round(float(r_m['l1_acc']), 4),
            'l2_acc': round(float(r_m['l2_acc']), 4),
            'l2_macro_f1': round(float(r_m['l2_macro_f1']), 4),
            'conf70_cov_cal': round(float(r_m.get('conf70_cov', 0.0)), 4),
            'conf70_acc_cal': round(float(r_m.get('conf70_acc', 0.0)), 4),
            'conf70_cov_uncal': round(float(r_m_uncal.get('conf70_cov', 0.0)), 4),
            'new18_l2_acc': new18_l2_acc,
            'long_l2_acc': long_l2_acc,
            'ultra_long_l2_acc': ultra_long_l2_acc,
            'ultra_long_n': len(ultra_idx),
            'oot_rejection_recall_cal': round(float(oot_m['oot_rejection_recall']), 4),
            'in_taxonomy_retention_cal': round(float(oot_m['in_taxonomy_retention']), 4),
            'accepted_l2_acc_cal': round(float(oot_m['accepted_l2_acc']), 4),
            'oot_rejection_recall_uncal': round(float(oot_uncal['oot_rejection_recall']), 4),
            'in_taxonomy_retention_uncal': round(float(oot_uncal['in_taxonomy_retention']), 4),
            'gpu_latency_ms_per_doc': round(role_gpu_ms, 3),
        },
        'skill_test': {k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in sp_m.items()},
        'elapsed_sec': round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description='Zero-leakage comparative benchmark & ablation suite')
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--out-dir', type=Path, default=Path('/kaggle/working/ablation_outputs'))
    parser.add_argument('--steps', type=int, default=3000)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    v7_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v8_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4_roles = set(v8_vocab['l2_labels']) - set(v7_vocab['l2_labels'])
    lexicon = json.loads(LEXICON_V8_PATH.read_text(encoding='utf-8'))
    role_rows = load_jsonl(ROLES_V8_PATH)
    body_rows = load_jsonl(BODIES_V8_PATH)

    summary = {}
    for m in args.models:
        if m == 'baseline_b_e5_linear':
            res = run_baseline_b_or_d_role(BACKBONE, 'Baseline B: E5-small + Flat Linear Head (1 win)', role_rows, v8_vocab, new_v4_roles, device)
        elif m == 'baseline_c_e5_bio':
            res = run_bio_skill_baseline(BACKBONE, 'Baseline C: E5-small + Standard 35-Tag BIO (1 win)', body_rows, lexicon, device)
        elif m == 'baseline_d_xlmr':
            res_r = run_baseline_b_or_d_role('xlm-roberta-base', 'Baseline D: XLM-R-base (278M) + Flat Linear Role', role_rows, v8_vocab, new_v4_roles, device, batch_size=16, lr=2e-5)
            res_s = run_bio_skill_baseline('xlm-roberta-base', 'Baseline D: XLM-R-base (278M) + BIO Skill', body_rows, lexicon, device, batch_size=12, lr=2e-5)
            res = {'role_test': res_r, 'skill_test': res_s}
        elif m == 'xdata_v8_pre_expansion':
            res = run_unified_variant('XData V8 (Pre-Expansion Data)', role_rows, body_rows, lexicon, v8_vocab, new_v4_roles, device, steps=args.steps, pre_expansion_only=True)
        elif m == 'ablation_no_pcgrad':
            res = run_unified_variant('Ablation: V8.1 w/o PCGrad', role_rows, body_rows, lexicon, v8_vocab, new_v4_roles, device, steps=args.steps, use_pcgrad=False)
        elif m == 'ablation_single_window':
            res = run_unified_variant('Ablation: V8.1 Single-Window (K=1)', role_rows, body_rows, lexicon, v8_vocab, new_v4_roles, device, steps=args.steps, max_windows_train=1, max_windows_eval=1)
        elif m == 'xdata_v9_sp_dychunk':
            res = run_unified_variant(
                'XData V9 (SP-DyChunk: Dynamic-K<=8 + ChunkRoPE + Zone-Gated)',
                role_rows, body_rows, lexicon, v8_vocab, new_v4_roles, device,
                steps=max(args.steps, 4200),
                max_windows_train=MAX_WINDOWS_V9_TRAIN,
                max_windows_eval=MAX_WINDOWS_V9_INFER,
                use_v9=True,
                save_ckpt_path=args.out_dir / 'xdata_unified_fp32_v9.pt',
            )
        else:
            raise ValueError(f'Unknown model id: {m}')
        _save_result(args.out_dir, m, res)
        summary[m] = res

    _save_result(args.out_dir, 'suite_summary', summary)


if __name__ == '__main__':
    main()
