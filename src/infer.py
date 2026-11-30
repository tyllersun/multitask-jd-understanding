"""Production CPU/ARM64/MPS inference wrapper with multi-chunk decoding, glue trimming, and lexicon filtering."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from paths import resolve_model_root, resolve_pipelines_root

ROOT = resolve_model_root(__file__)
PIPELINES_ROOT = resolve_pipelines_root(ROOT)
if str(PIPELINES_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINES_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from condenser import (
    _EXTRA_NEGATION_RE,
    ZONE_DUTIES,
    ZONE_REQ,
    build_condensed_chunks,
    char_zones_for_tokens,
    extract_all_valid_body_segments,
    map_condensed_span_to_raw,
)
from domain_rules import extract_domain_skills
from model import SKILL_ASSERTIONS, SKILL_ASSERT_TO_IDX, SKILL_CATEGORIES, XDataMacUnifiedModel, load_taxonomy_vocab
from qat_quantize import install_qnnpack_placeholders_from_metadata
from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

DEFAULT_TAXONOMY_CSV = PIPELINES_ROOT / 'dbt' / 'seeds' / 'job_role_taxonomy.csv'
DEFAULT_LEXICON_JSON = ROOT / 'data' / 'approved_skill_lexicon.json'

_SPAN_LEAD_GLUE = re.compile(r'^(?:與|和|或|及|以及|並|且|的|之|具備|熟悉|精通|擅長|使用|需|須|\band\b|\bor\b|\bwith\b|\bof\b|\bin\b|[\s、，,：:/|｜(（【\[])+|[.;:!?]+', re.I)
_SPAN_TAIL_GLUE = re.compile(r'(?:與|和|或|及|以及|並|且|的|之|等|\band|\bor|\bwith|\bof|\bin|[\s、，,：:/|｜)）】\].;:!?])+$', re.I)


def _trim_raw_span(raw_body: str, rs: int, re_idx: int) -> tuple[int, int]:
    """Strip outer whitespace and CJK/English glue tokens while keeping exact raw_body indices."""
    while rs < re_idx:
        sub = raw_body[rs:re_idx]
        m_lead = _SPAN_LEAD_GLUE.match(sub)
        if m_lead and m_lead.end() > 0:
            rs += m_lead.end()
            continue
        m_tail = _SPAN_TAIL_GLUE.search(sub)
        if m_tail and m_tail.start() < len(sub):
            re_idx = rs + m_tail.start()
            continue
        break
    return rs, re_idx


def decode_spans_from_outputs(
    raw_body: str,
    offsets: list[tuple[int, int]],
    zones: list[int],
    segments,
    span_scores: np.ndarray,
    h_tokens: torch.Tensor,
    model: XDataMacUnifiedModel,
    *,
    span_threshold: float,
    max_spans: int = 28,
    lexicon: dict | None = None,
) -> list[dict]:
    """Decode top-scoring body skill spans with glue trimming & context-aware cat/assertion classification."""
    excluded_set = set((lexicon or {}).get('excluded_non_skills') or ())
    pos_lex = (lexicon or {}).get('positive_skills') or {}

    L = min(len(offsets), span_scores.shape[0])
    cand_list: list[tuple[float, int, int, int, int, int, int]] = []
    for i in range(L):
        ts_i, te_i = offsets[i]
        if te_i <= ts_i or zones[i] not in (ZONE_DUTIES, ZONE_REQ):
            continue
        row_scores = span_scores[i]
        for j in range(i, min(L, i + model.span_head.max_width)):
            if zones[j] not in (ZONE_DUTIES, ZONE_REQ):
                continue
            sc = float(row_scores[j])
            if sc < span_threshold:
                continue
            ts_j, te_j = offsets[j]
            if te_j <= ts_j:
                continue
            mapped = map_condensed_span_to_raw(segments, ts_i, te_j)
            if mapped is None:
                continue
            raw_s, raw_e, clause_assert_str = mapped
            raw_s, raw_e = _trim_raw_span(raw_body, raw_s, raw_e)
            if raw_e <= raw_s:
                continue
            sub = raw_body[raw_s:raw_e]
            if len(sub) < 2 or len(sub) > 80:
                continue
            ca_idx = SKILL_ASSERT_TO_IDX.get(clause_assert_str, 2)
            cand_list.append((sc, i, j, raw_s, raw_e, zones[i], ca_idx))

    if not cand_list:
        return []

    cand_list.sort(key=lambda x: -x[0])
    chosen: list[tuple[float, int, int, int, int, int, int]] = []
    for item in cand_list[:250]:
        _, _, _, rs, re_idx, _, _ = item
        if any(not (re_idx <= cs or rs >= ce) for _, _, _, cs, ce, _, _ in chosen):
            continue
        chosen.append(item)
        if len(chosen) >= max_spans:
            break

    if not chosen:
        return []

    dev = model.span_head.width_emb.weight.device
    b_idx = torch.zeros(len(chosen), dtype=torch.long, device=dev)
    s_idx = torch.tensor([x[1] for x in chosen], dtype=torch.long, device=dev)
    e_idx = torch.tensor([x[2] for x in chosen], dtype=torch.long, device=dev)
    z_idx = torch.tensor([x[5] for x in chosen], dtype=torch.long, device=dev)
    ca_idx_t = torch.tensor([x[6] for x in chosen], dtype=torch.long, device=dev)
    with torch.no_grad():
        cat_logits, assert_logits = model.span_head.forward_span_details(h_tokens.to(dev), b_idx, s_idx, e_idx, z_idx, ca_idx_t)
        cat_probs = torch.softmax(cat_logits.cpu(), dim=-1).numpy()
        assert_probs = torch.softmax(assert_logits.cpu(), dim=-1).numpy()

    skills: list[dict] = []
    seen_terms: set[tuple[str, str]] = set()
    for k, (sc, _, _, rs, re_idx, _, _) in enumerate(chosen):
        term = raw_body[rs:re_idx]
        norm_t = normalize(term)
        if not norm_t or norm_t in excluded_set:
            continue
        if body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
            continue
        c_idx = int(cat_probs[k].argmax())
        a_idx = int(assert_probs[k].argmax())
        cat = SKILL_CATEGORIES[c_idx]
        if norm_t in pos_lex and pos_lex[norm_t].get('skill_category') in SKILL_CATEGORIES:
            cat = pos_lex[norm_t]['skill_category']
        assertion = SKILL_ASSERTIONS[a_idx]
        key = (norm_t, assertion)
        if key in seen_terms:
            continue
        seen_terms.add(key)
        conf = float(1.0 / (1.0 + np.exp(-np.clip(sc, -20.0, 20.0))))
        skills.append({
            'term': term,
            'skill_category': cat,
            'assertion': assertion,
            'start': int(rs),
            'end': int(re_idx),
            'confidence': round(conf, 4),
        })
    return skills


def decode_hierarchical_role(
    l2_logits: np.ndarray,
    l1_logits: np.ndarray,
    vocab: dict,
    *,
    t2: float = 1.0,
    t1: float = 1.0,
    alpha: float = 0.5,
    abstain_threshold: float | None = None,
    default_abstain_l2: float = 0.32,
    default_abstain_l1: float = 0.65,
    hard_floor_l2: float = 0.22,
) -> dict:
    """Enforce 100% L1-L2 tree consistency with trained OOT reject head + confidence guard."""
    num_l2 = len(vocab['l2_labels'])
    num_l1 = len(vocab['l1_labels'])
    has_oot = len(l2_logits) == (num_l2 + 1) and len(l1_logits) == (num_l1 + 1)

    l2_scaled = l2_logits / max(0.05, float(t2))
    l1_scaled = l1_logits / max(0.05, float(t1))

    l2_logp = l2_scaled - np.log(np.exp(l2_scaled - l2_scaled.max()).sum()) - l2_scaled.max()
    l1_logp = l1_scaled - np.log(np.exp(l1_scaled - l1_scaled.max()).sum()) - l1_scaled.max()

    parent_list = list(vocab['parent_l1_idx']) + ([num_l1] if has_oot else [])
    parent_idx = np.asarray(parent_list, dtype=np.int64)
    joint_logp = l2_logp + float(alpha) * l1_logp[parent_idx]

    best_overall_idx = int(joint_logp.argmax())
    best_in_tax_l2 = int(joint_logp[:num_l2].argmax())
    best_in_tax_l1 = int(vocab['parent_l1_idx'][best_in_tax_l2])

    p2 = np.exp(l2_scaled - l2_scaled.max())
    p2 /= p2.sum()
    p1 = np.exp(l1_scaled - l1_scaled.max())
    p1 /= p1.sum()
    l2_conf = float(p2[best_in_tax_l2])
    l1_conf = float(p1[best_in_tax_l1])

    should_abstain = has_oot and best_overall_idx == num_l2
    if abstain_threshold is not None:
        should_abstain = should_abstain or (l2_conf < float(abstain_threshold))
    else:
        should_abstain = should_abstain or (
            (l2_conf < float(default_abstain_l2) and l1_conf < float(default_abstain_l1))
            or (l2_conf < float(hard_floor_l2) and l1_conf < 0.65)
            or (l2_conf < 0.07)
        )

    if should_abstain:
        return {
            'role_family': 'unknown',
            'role_family_label': '資訊不足',
            'role_id': 'unknown',
            'role_label': '資訊不足',
            'l1_confidence': round(l1_conf, 4),
            'l2_confidence': round(l2_conf, 4),
        }

    role_id = vocab['l2_labels'][best_in_tax_l2]
    role_family = vocab['l1_labels'][best_in_tax_l1]
    return {
        'role_family': role_family,
        'role_family_label': vocab['family_labels'][role_family],
        'role_id': role_id,
        'role_label': vocab['role_labels'][role_id],
        'l1_confidence': round(l1_conf, 4),
        'l2_confidence': round(l2_conf, 4),
    }


class XDataLocalPredictor:
    """Fast local CPU/ARM64 qnnpack predictor returning strictly `skills` and `job_classification`."""

    def __init__(self, checkpoint_dir: str | Path = ROOT / 'checkpoints', *, use_int8: bool = True):
        ckpt_dir = Path(checkpoint_dir)
        self.calib = json.loads((ckpt_dir / 'calibration.json').read_text(encoding='utf-8'))
        self.vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
        self.lexicon = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir / 'tokenizer'), use_fast=True)

        backbone = self.calib.get('backbone', 'intfloat/multilingual-e5-small')
        model = XDataMacUnifiedModel(
            backbone_name=backbone,
            num_l2=len(self.vocab['l2_labels']),
            num_l1=len(self.vocab['l1_labels']),
        )
        if use_int8 and (ckpt_dir / 'xdata_unified_int8_qnnpack.pt').exists():
            bundle = torch.load(ckpt_dir / 'xdata_unified_int8_qnnpack.pt', map_location='cpu', weights_only=False)
            install_qnnpack_placeholders_from_metadata(model, bundle['qmeta'])
            model.load_state_dict(bundle['state_dict'], strict=True)
        else:
            sd = torch.load(ckpt_dir / 'xdata_unified_fp32.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(sd, strict=True)
        model.eval()
        self.model = model
        self.max_len = int(self.calib.get('max_len', 256))

    def predict(
        self,
        title: str | None,
        body: str | None,
        company_name: str | None = None,
        *,
        merge_dictionary_rules: bool = True,
        abstain_threshold: float | None = None,
    ) -> dict:
        chunks = build_condensed_chunks(title, body, company_name, max_body_chars=7200, chunk_char_limit=520, max_chunks=9)
        enc = self.tokenizer(
            [c['condensed_text'] for c in chunks],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True,
            return_tensors='pt',
        )
        offsets_batch = enc.pop('offset_mapping').tolist()
        zones_list = [
            char_zones_for_tokens(offsets_batch[idx], chunks[idx]['segments'], has_title=chunks[idx]['has_title'])
            for idx in range(len(chunks))
        ]
        zone_t = torch.tensor(zones_list, dtype=torch.long)
        body_mask = (zone_t == ZONE_DUTIES) | (zone_t == ZONE_REQ)
        has_title = torch.tensor([float(c['has_title']) for c in chunks], dtype=torch.float32)

        with torch.no_grad():
            h, span_scores, _, l2_logits, l1_logits = self.model.forward_all(
                enc['input_ids'],
                enc['attention_mask'],
                zone_t,
                body_mask,
                has_title,
            )

        raw_body = body or ''
        span_thr = float(self.calib.get('span_threshold', 0.0))
        skills: list[dict] = []
        seen_terms: set[tuple[str, str]] = set()
        for ci, c in enumerate(chunks):
            chunk_skills = decode_spans_from_outputs(
                raw_body,
                offsets_batch[ci],
                zones_list[ci],
                c['segments'],
                span_scores[ci].numpy(),
                h[ci:ci + 1],
                self.model,
                span_threshold=span_thr,
                lexicon=self.lexicon,
            )
            for s in chunk_skills:
                key = (normalize(s['term']), s['assertion'])
                if key in seen_terms:
                    continue
                if any(not (s['end'] <= ex['start'] or s['start'] >= ex['end']) for ex in skills):
                    continue
                seen_terms.add(key)
                skills.append(s)

        if merge_dictionary_rules and raw_body:
            all_body_segs = extract_all_valid_body_segments(title, raw_body)
            plan = body_rules.plan(raw_body, company_name=company_name)
            for ks in plan['known']:
                if ks.get('assertion') == 'negated' or _EXTRA_NEGATION_RE.search(ks.get('evidence_quote') or ''):
                    continue
                term = ks['term']
                assertion = ks.get('assertion', 'mentioned')
                key = (normalize(term), assertion)
                if key in seen_terms:
                    continue
                placed = None
                for seg in all_body_segs:
                    seg_txt = raw_body[seg.raw_start:seg.raw_end]
                    idx = seg_txt.find(term)
                    if idx < 0:
                        idx = seg_txt.lower().find(term.lower())
                    if idx >= 0:
                        rs = seg.raw_start + idx
                        re_i = rs + len(term)
                        if not any(not (re_i <= ex['start'] or rs >= ex['end']) for ex in skills):
                            placed = (rs, re_i, raw_body[rs:re_i])
                            break
                if placed is not None:
                    rs, re_i, matched_term = placed
                    skills.append({
                        'term': matched_term,
                        'skill_category': ks.get('skill_category', 'other'),
                        'assertion': assertion,
                        'start': rs,
                        'end': re_i,
                        'confidence': 1.0,
                    })
                    seen_terms.add(key)

            for ds in extract_domain_skills(raw_body, all_body_segs, company_name=company_name):
                key = (normalize(ds['term']), ds['assertion'])
                if key in seen_terms:
                    continue
                if any(not (ds['end'] <= ex['start'] or ds['start'] >= ex['end']) for ex in skills):
                    continue
                skills.append(ds)
                seen_terms.add(key)

        # Fuse role logits across chunks (chunk 0 carries primary weight 0.65 when multiple chunks exist)
        l2_np = l2_logits.numpy()
        l1_np = l1_logits.numpy()
        if len(chunks) == 1:
            l2_fused, l1_fused = l2_np[0], l1_np[0]
        else:
            w = np.array([0.65] + [0.35 / (len(chunks) - 1)] * (len(chunks) - 1), dtype=np.float32)[:, None]
            l2_fused = (l2_np * w).sum(axis=0)
            l1_fused = (l1_np * w).sum(axis=0)

        role_info = decode_hierarchical_role(
            l2_fused,
            l1_fused,
            self.vocab,
            t2=float(self.calib.get('t2', 1.0)),
            t1=float(self.calib.get('t1', 1.0)),
            alpha=float(self.calib.get('alpha', 0.5)),
            abstain_threshold=abstain_threshold,
            default_abstain_l2=float(self.calib.get('default_abstain_l2', 0.32)),
            default_abstain_l1=float(self.calib.get('default_abstain_l1', 0.65)),
            hard_floor_l2=float(self.calib.get('hard_floor_l2', 0.22)),
        )
        role_info['seniority'] = chunks[0]['seniority']

        return {
            'skills': skills,
            'job_classification': role_info,
        }
