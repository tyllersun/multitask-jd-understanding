"""Production Active Learning & Continual Learning Flywheel Sampler + 6-Gate Promotion Verifier.

Implements the complete closed-loop data & model iteration cycle for XData:
1. Quarantine Ingestion: consumes ONLY teacher-verified labels (gemini-decision-1 yellow-zone
   resolutions, dreaming skill audits, human golden corrections) — NEVER self-trained green predictions.
2. Immutable Holdout Guard: enforces ZERO overlap against locked holdout company allowlist.
3. Hybrid Acquisition Scoring: combines calibrated margin uncertainty, OOT boundary proximity,
   and inverse-tail class prior with 5-band SimHash deduplication + per-company diversity cap.
4. Experience Replay Mixer: builds balanced continual-learning batches (70% stratified historical
   gold + 30% newly acquired AL samples) to prevent catastrophic forgetting.
5. Automated 6-Gate Canary Promotion Contract: blocks promotion on ANY regression across overall L2,
   Macro-F1, New-18 / weak-domain recall, OOT AUROC, negated leak rate, or ECE.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = ROOT / 'src'
_SCRIPTS_DIR = ROOT / 'scripts'
PIPELINES_ROOT = (
    Path(os.environ['XDATA_PIPELINES_ROOT']).resolve()
    if os.environ.get('XDATA_PIPELINES_ROOT')
    else next(
        (d / 'xdata-pipelines' for d in (ROOT, *ROOT.parents) if (d / 'xdata-pipelines').is_dir()),
        ROOT.parent / 'xdata-pipelines',
    )
)
for p in (
    str(PIPELINES_ROOT),
    *([str(_SRC_DIR)] if _SRC_DIR.is_dir() else []),
    *([str(_SCRIPTS_DIR)] if _SCRIPTS_DIR.is_dir() else []),
    str(ROOT),
):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from build_v8_datasets import _bands, _simhash64
except ImportError:
    import hashlib

    _WS_PUNCT = re.compile(r'[\s\W_]+', re.UNICODE)

    def _simhash64(text: str) -> int:
        clean = _WS_PUNCT.sub('', (text or '').strip().lower())
        if len(clean) < 20:
            return int(hashlib.md5(clean.encode()).hexdigest()[:16], 16)
        v = [0] * 64
        grams = Counter(clean[i:i + 4] for i in range(len(clean) - 3))
        for gram, count in grams.items():
            h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), 'big')
            for b in range(64):
                v[b] += count if (h >> b) & 1 else -count
        out = 0
        for b in range(64):
            if v[b] > 0:
                out |= (1 << b)
        return out

    def _bands(value: int, max_hamming: int = 4):
        shift = 0
        bands = max_hamming + 1
        for band in range(bands):
            width = 64 // bands + (band < 64 % bands)
            yield band, (value >> shift) & ((1 << width) - 1)
            shift += width

VALID_TEACHER_SOURCES = (
    'gemini_decision_1',
    'dreaming_audit',
    'human_golden_correction',
    'gemini_decisions',
    'gemini_batch',
    'human_audit',
)
VALID_TEACHER_TIERS = ('GOLD_HUMAN', 'SILVER_VERIFIED', 'silver_teacher')
EXCLUDED_SUPERVISION_TIERS = (
    'QF_QUARANTINE',
    'GREEN_AUTO',
    'SELF_PRED_EXCLUDED',
    'SILVER_DISAGREE_OR_SPARSE',
    'quarantine_audit',
    'local_self_unverified',
)
_LIVE_TIER_MAP = {
    'quarantine_audit': 'QF_QUARANTINE',
    'local_self_unverified': 'local_self_unverified',
    'high_value_correction': 'SILVER_DISAGREE_OR_SPARSE',
    'silver_teacher': 'SILVER_VERIFIED',
}
_CJK_SUFFIX_NOISE_RE = re.compile(r'[\u4e00-\u9fff]+(?:能力|經驗|技巧|知識)$')


def _normalize_sidecar_record(rec: dict) -> dict:
    """Adapt live V9.7 ALSidecarLedger lowercase records to unified flywheel fields without mutating caller input."""
    if not isinstance(rec, dict):
        return {}
    out = dict(rec)
    raw_tier = str(rec.get('supervision_tier') or '')
    if raw_tier in _LIVE_TIER_MAP:
        out['supervision_tier'] = _LIVE_TIER_MAP[raw_tier]
    if not out.get('label_source') and rec.get('teacher_source'):
        out['label_source'] = rec.get('teacher_source')

    lp = rec.get('local_pred') if isinstance(rec.get('local_pred'), dict) else None
    if lp is not None and 'local_predictions' not in out:
        p_top1 = float(lp.get('l2_confidence', lp.get('confidence', 0.5)))
        margin = float(lp.get('margin', 0.0))
        hyb_osr = lp.get('hybrid_osr') if isinstance(lp.get('hybrid_osr'), dict) else {}
        out['local_predictions'] = {
            'pred_l2': lp.get('role_id'),
            'p_top1': p_top1,
            'p_top2': max(0.0, p_top1 - margin),
            'oot_energy_norm': float(hyb_osr.get('osr_risk', lp.get('oot_prob', 0.0))),
            'z_doc': lp.get('z_doc'),
        }

    ta = rec.get('teacher_answers') if isinstance(rec.get('teacher_answers'), dict) else None
    if ta is not None and 'teacher_resolution' not in out:
        r_info = ta.get('role') if isinstance(ta.get('role'), dict) else {}
        tr_norm = {
            'teacher_l2': r_info.get('answer'),
            'local_teacher_disagreed': bool(rec.get('teacher_disagreed')),
            'tier1_verified': any(
                k in ta
                for k in ('seniority_level', 'is_people_manager', 'secondary_role', 'industry', 'ai_adoption')
            ),
        }
        if isinstance(rec.get('teacher_skills'), list):
            tr_norm['extracted_skill_count'] = sum(
                1
                for s in rec['teacher_skills']
                if isinstance(s, dict) and s.get('assertion') != 'negated' and str(s.get('term') or '').strip()
            )
        out['teacher_resolution'] = tr_norm

    if 'al_uncertainty' not in out and (
        lp is not None or 'al_composite_score' in rec or 'acl_priority_score' in rec
    ):
        lp_d = lp or {}
        t1 = lp_d.get('tier1') if isinstance(lp_d.get('tier1'), dict) else {}
        hyb_osr = lp_d.get('hybrid_osr') if isinstance(lp_d.get('hybrid_osr'), dict) else {}
        grey = lp_d.get('grey_spans') or ()
        margin = lp_d.get('margin')
        role_unc = (
            max(0.0, min(1.0, 1.0 - float(margin)))
            if margin is not None
            else float(rec.get('acl_priority_score', rec.get('al_composite_score', 0.0)))
        )
        out['al_uncertainty'] = {
            'role_margin_unc': role_unc,
            'ind_unc': float(t1.get('industry_entropy', 0.0)),
            'oot_border': float(hyb_osr.get('osr_risk', lp_d.get('oot_prob', 0.0))),
            'hyb_mgr_sen_unc': float(t1.get('al_tier1_entropy', 0.0)),
            'cjk_grey_spans': len(grey),
        }
    return out


def norm_company(name: str | None) -> str:
    s = (name or '').strip().lower()
    if not s:
        return ''
    return re.sub(r'(股份有限公司|有限公司|企業社|工作室|科技|co\.?,?\s*ltd\.?|inc\.?|corp\.?)$', '', s).strip()


_KG_SUFFIX_RE = re.compile(r'(股份有限公司|有限公司|股份公司|公司|集團)$')


def _kg_norm_surface(name: str | None) -> str:
    s = (name or '').strip().replace('臺', '台')
    return re.sub(r'\s+', '', s).lower()


def _kg_norm_basic(name: str | None) -> str:
    s = (name or '').strip().replace('臺', '台')
    if '_' in s:
        s = s.split('_', 1)[1].strip()
    s = re.sub(r'\s+', '', s).lower()
    return _KG_SUFFIX_RE.sub('', s)


class KgCompanyResolver:
    """Optional fail-open KG entity & corporate-group resolver for zero-leakage holdout guarding."""

    def __init__(
        self,
        *,
        exact_map: dict[str, str] | None = None,
        norm_map: dict[str, str] | None = None,
        basic_map: dict[str, str] | None = None,
        company_group: dict[str, str] | None = None,
        agency_company_ids: frozenset[str] | set[str] | None = None,
    ):
        self.exact_map = exact_map or {}
        self.norm_map = norm_map or {}
        self.basic_map = basic_map or {}
        self.company_group = company_group or {}
        self.agency_company_ids = frozenset(agency_company_ids or ())

    @classmethod
    def empty(cls) -> KgCompanyResolver:
        return cls()

    @property
    def is_empty(self) -> bool:
        return not (self.exact_map or self.norm_map or self.basic_map)

    @classmethod
    def from_dict(cls, payload: dict) -> KgCompanyResolver:
        if not isinstance(payload, dict) or payload.get('schema_version') != 1:
            return cls.empty()
        return cls(
            exact_map={str(k): str(v) for k, v in (payload.get('exact_map') or {}).items() if k and v},
            norm_map={str(k): str(v) for k, v in (payload.get('norm_map') or {}).items() if k and v},
            basic_map={str(k): str(v) for k, v in (payload.get('basic_map') or {}).items() if k and v},
            company_group={str(k): str(v) for k, v in (payload.get('company_group') or {}).items() if k and v},
            agency_company_ids=frozenset(str(x) for x in (payload.get('agency_company_ids') or ()) if x),
        )

    @classmethod
    def from_file(cls, path: str | Path | None) -> KgCompanyResolver:
        if not path:
            return cls.empty()
        p = Path(path).expanduser()
        if not p.is_file():
            return cls.empty()
        try:
            raw = p.read_bytes()
            text = gzip.decompress(raw).decode('utf-8') if p.name.endswith('.gz') else raw.decode('utf-8')
            return cls.from_dict(json.loads(text))
        except Exception:
            return cls.empty()

    def resolve_company_id(self, company_name: str | None) -> str | None:
        s = (company_name or '').strip()
        if not s or self.is_empty:
            return None
        if s in self.exact_map:
            return self.exact_map[s]
        ns = _kg_norm_surface(s)
        if ns in self.norm_map:
            return self.norm_map[ns]
        nb = _kg_norm_basic(s)
        if len(nb) >= 2 and nb in self.basic_map:
            return self.basic_map[nb]
        return None

    def is_agency(self, company_id: str | None) -> bool:
        return bool(company_id and company_id in self.agency_company_ids)

    def resolve_group_id(self, company_id: str | None) -> str:
        if not company_id or company_id in self.agency_company_ids:
            return ''
        return self.company_group.get(company_id, '')


@dataclass
class PromotionGateResult:
    passed: bool
    checks: dict[str, dict]


def passes_skill_density_and_suffix_audit(rec: dict) -> bool:
    """Reject sparse long-JD teacher skill labels and noisy CJK trailing-suffix spans (Silver-Poison Guard)."""
    body = str(rec.get('body') or '')
    body_len = len(body)
    tr = rec.get('teacher_resolution') or {}
    raw_skills = rec.get('teacher_skills')
    if raw_skills is None:
        raw_skills = rec.get('skills')
    if raw_skills is None:
        raw_skills = tr.get('skills')

    if isinstance(raw_skills, list):
        pos_terms = [
            str(s.get('term') or '').strip()
            for s in raw_skills
            if isinstance(s, dict) and s.get('assertion') != 'negated' and str(s.get('term') or '').strip()
        ]
        if not pos_terms:
            return False
        if body_len >= 300 and len(pos_terms) < 5:
            return False
        cjk_terms = [t for t in pos_terms if any('\u4e00' <= ch <= '\u9fff' for ch in t)]
        if cjk_terms:
            noisy = sum(1 for t in cjk_terms if _CJK_SUFFIX_NOISE_RE.search(t))
            if (noisy / len(cjk_terms)) > 0.02:
                return False
        return True

    cnt_raw = tr.get('extracted_skill_count', rec.get('extracted_skill_count'))
    if cnt_raw is None:
        return False
    cnt = int(cnt_raw)
    if body_len >= 300:
        return cnt >= 5
    return cnt >= 2


def compute_eligible_heads_mask(rec: dict) -> dict[str, bool]:
    """Compute per-head training supervision masks to protect skill recall from LLM under-labeling."""
    norm = _normalize_sidecar_record(rec)
    tier = str(norm.get('supervision_tier') or '')
    src = str(norm.get('label_source') or '')
    if tier == 'GOLD_HUMAN' or src in ('human_golden_correction', 'human_audit'):
        return {
            'role_supervise': True,
            'tier1_supervise': True,
            'skill_pos_supervise': True,
            'skill_neg_supervise': True,
        }
    if tier in EXCLUDED_SUPERVISION_TIERS:
        return {
            'role_supervise': False,
            'tier1_supervise': False,
            'skill_pos_supervise': False,
            'skill_neg_supervise': False,
        }
    if tier == 'SILVER_VERIFIED' or src in VALID_TEACHER_SOURCES:
        tr = norm.get('teacher_resolution') or {}
        ehm = rec.get('eligible_heads_mask') if isinstance(rec.get('eligible_heads_mask'), dict) else {}
        has_role = bool(norm.get('teacher_role_id') or tr.get('teacher_l2') or ehm.get('role_l2'))
        has_tier1 = bool(
            ehm.get('seniority')
            or ehm.get('manager')
            or ehm.get('industry')
            or ehm.get('ai_adoption')
            or ehm.get('secondary_role')
            or tr.get('tier1_verified')
            or norm.get('has_tier1_teacher', 'teacher_answers' not in rec)
        )
        return {
            'role_supervise': has_role,
            'tier1_supervise': has_tier1,
            'skill_pos_supervise': passes_skill_density_and_suffix_audit(norm),
            'skill_neg_supervise': True,
        }
    return {
        'role_supervise': False,
        'tier1_supervise': False,
        'skill_pos_supervise': False,
        'skill_neg_supervise': False,
    }


class ActiveLearningFlywheel:
    """Zero-extra-cost production Active Learning sampler & Replay Buffer builder."""

    def __init__(
        self,
        locked_holdout_companies: set[str],
        existing_train_counts: Counter,
        existing_simhash_index: dict[tuple[int, int], list[int]] | None = None,
        *,
        max_per_company_per_cycle: int = 2,
        simhash_max_hamming: int = 4,
        kg_resolver: KgCompanyResolver | None = None,
        locked_holdout_company_ids: set[str] | None = None,
        locked_holdout_group_ids: set[str] | None = None,
        block_same_group_holdout: bool = True,
    ):
        self.kg_resolver = kg_resolver if kg_resolver is not None else KgCompanyResolver.empty()
        self.block_same_group_holdout = bool(block_same_group_holdout)
        self.locked_holdout_companies = {norm_company(c) for c in locked_holdout_companies if norm_company(c)}
        self.locked_holdout_company_ids = {str(c) for c in (locked_holdout_company_ids or ()) if c}
        self.locked_holdout_group_ids = {str(g) for g in (locked_holdout_group_ids or ()) if g}
        if not self.kg_resolver.is_empty:
            for raw_name in locked_holdout_companies:
                cid = self.kg_resolver.resolve_company_id(raw_name)
                if cid:
                    self.locked_holdout_company_ids.add(cid)
                    if self.block_same_group_holdout:
                        gid = self.kg_resolver.resolve_group_id(cid)
                        if gid:
                            self.locked_holdout_group_ids.add(gid)
        self.existing_train_counts = Counter(existing_train_counts)
        self.sim_index: dict[tuple[int, int], list[int]] = existing_simhash_index if existing_simhash_index is not None else {}
        self.max_per_company = max_per_company_per_cycle
        self.max_hamming = simhash_max_hamming

    def _check_holdout_and_key(self, rec: dict) -> tuple[str | None, str]:
        raw_name = rec.get('company_name') or rec.get('company_name_norm')
        co = norm_company(raw_name)
        if co and co in self.locked_holdout_companies:
            return 'locked_holdout_company', ''
        cid = self.kg_resolver.resolve_company_id(raw_name) if not self.kg_resolver.is_empty else None
        if cid:
            if cid in self.locked_holdout_company_ids:
                return 'locked_holdout_kg_company', ''
            if self.block_same_group_holdout:
                gid = self.kg_resolver.resolve_group_id(cid)
                if gid and gid in self.locked_holdout_group_ids:
                    return 'locked_holdout_kg_group', ''
        return None, (cid or co)

    def _is_near_dup(self, text: str) -> tuple[bool, int]:
        h = _simhash64(text)
        seen = set()
        for b in _bands(h, max_hamming=self.max_hamming):
            for other in self.sim_index.get(b, ()):
                if other in seen:
                    continue
                seen.add(other)
                if (h ^ other).bit_count() <= self.max_hamming:
                    return True, h
        return False, h

    def _register_simhash(self, h: int):
        for b in _bands(h, max_hamming=self.max_hamming):
            self.sim_index.setdefault(b, []).append(h)

    def score_candidate(self, rec: dict) -> float:
        """Hybrid acquisition score: Margin Uncertainty + OOT Boundary Proximity + Inverse-Tail Prior."""
        p_top1 = float(rec.get('local_p_top1', 0.5))
        p_top2 = float(rec.get('local_p_top2', 0.0))
        p_oot = float(rec.get('local_p_oot', 0.0))
        pred_role = str(rec.get('local_pred_role') or rec.get('teacher_role_id') or 'unknown')

        margin_unc = max(0.0, min(1.0, 1.0 - (p_top1 - p_top2)))
        oot_border = max(0.0, min(1.0, 1.0 - abs(p_oot - p_top1)))
        cnt = max(1, self.existing_train_counts.get(pred_role, 0))
        tail_bonus = min(1.0, 10.0 / np.sqrt(cnt))
        disagree_bonus = 0.25 if (rec.get('teacher_role_id') and rec.get('local_pred_role') and rec['teacher_role_id'] != rec['local_pred_role']) else 0.0
        return round(0.50 * margin_unc + 0.25 * oot_border + 0.25 * tail_bonus + disagree_bonus, 6)

    def score_multitask_candidate(self, rec: dict) -> float:
        """Multi-task composite AL score combining Role, Industry, OOT Energy, Hybrid/Tier1, Tail, CJK & Disagreement."""
        nrec = _normalize_sidecar_record(rec)
        loc = nrec.get('local_predictions') or {}
        al = nrec.get('al_uncertainty') or {}
        tr = nrec.get('teacher_resolution') or {}

        p_top1 = float(loc.get('p_top1', nrec.get('local_p_top1', 0.5)))
        p_top2 = float(loc.get('p_top2', nrec.get('local_p_top2', 0.0)))
        p_oot = float(loc.get('oot_energy_norm', nrec.get('local_p_oot', 0.0)))
        pred_role = str(loc.get('pred_l2') or nrec.get('local_pred_role') or tr.get('teacher_l2') or nrec.get('teacher_role_id') or 'unknown')

        role_margin_unc = float(al.get('role_margin_unc', max(0.0, min(1.0, 1.0 - (p_top1 - p_top2)))))
        ind_unc = float(al.get('ind_unc', nrec.get('ind_unc', 0.0)))
        oot_border = float(al.get('oot_border', max(0.0, min(1.0, 1.0 - abs(p_oot - p_top1)))))
        if 'hyb_mgr_sen_unc' in al:
            hms_unc = float(al['hyb_mgr_sen_unc'])
        else:
            hyb_b = float(al.get('hyb_border', 0.0))
            ms_u = float(al.get('mgr_sen_unc', 0.0))
            hms_unc = 0.5 * (hyb_b + ms_u) if ('hyb_border' in al and 'mgr_sen_unc' in al) else max(hyb_b, ms_u)
        cjk_grey_density = float(al.get('cjk_grey_density', min(1.0, float(al.get('cjk_grey_spans', 0)) / 4.0)))
        cnt = max(1, self.existing_train_counts.get(pred_role, 0))
        tail_bonus = min(1.0, 10.0 / np.sqrt(cnt))

        tr_role = tr.get('teacher_l2') or nrec.get('teacher_role_id')
        loc_role = loc.get('pred_l2') or nrec.get('local_pred_role')
        disagreed = bool(tr.get('local_teacher_disagreed') or (tr_role and loc_role and tr_role != loc_role))

        score = (
            0.25 * max(0.0, min(1.0, role_margin_unc))
            + 0.18 * max(0.0, min(1.0, ind_unc))
            + 0.15 * max(0.0, min(1.0, oot_border))
            + 0.12 * max(0.0, min(1.0, hms_unc))
            + 0.15 * tail_bonus
            + 0.15 * max(0.0, min(1.0, cjk_grey_density))
            + (0.25 if disagreed else 0.0)
        )
        return round(float(score), 6)

    def select_cycle_batch(self, quarantine_candidates: list[dict], budget_n: int = 500) -> tuple[list[dict], dict]:
        """Select up to budget_n verified, non-leaking, diverse teacher-labeled records."""
        dropped = Counter()
        scored = []
        for rec in quarantine_candidates:
            nrec = _normalize_sidecar_record(rec)
            # 1. Strict teacher-only supervision (never self-trained green predictions!)
            src = str(nrec.get('label_source') or '')
            tier = str(nrec.get('supervision_tier') or '')
            if tier in EXCLUDED_SUPERVISION_TIERS or (src not in VALID_TEACHER_SOURCES and tier not in VALID_TEACHER_TIERS):
                dropped['non_teacher_source'] += 1
                continue
            # 2. Immutable holdout company / KG entity / corporate-group guard
            block_reason, co_key = self._check_holdout_and_key(rec)
            if block_reason is not None:
                dropped[block_reason] += 1
                continue
            score = (
                self.score_multitask_candidate(nrec)
                if ('al_uncertainty' in nrec or 'supervision_tier' in nrec)
                else self.score_candidate(nrec)
            )
            scored.append((score, co_key, rec))

        scored.sort(key=lambda x: -x[0])
        selected: list[dict] = []
        co_counts = Counter()

        for score, co, rec in scored:
            if co and co_counts[co] >= self.max_per_company:
                dropped['company_diversity_cap'] += 1
                continue
            text = f"{rec.get('title') or ''}\n{rec.get('body') or ''}"
            is_dup, h = self._is_near_dup(text)
            if is_dup:
                dropped['simhash_near_dup'] += 1
                continue
            self._register_simhash(h)
            if co:
                co_counts[co] += 1
            out_rec = dict(rec)
            out_rec['al_acquisition_score'] = score
            if 'eligible_heads_mask' not in out_rec or str(out_rec.get('supervision_tier') or '') in ('SILVER_VERIFIED', 'silver_teacher'):
                out_rec['eligible_heads_mask'] = compute_eligible_heads_mask(out_rec)
            selected.append(out_rec)
            if len(selected) >= budget_n:
                break

        stats = {
            'input_candidates': len(quarantine_candidates),
            'selected_count': len(selected),
            'unique_companies_selected': len(co_counts),
            'dropped_reasons': dict(dropped),
        }
        return selected, stats

    def partition_sidecar_supervision(
        self,
        records: list[dict],
        *,
        auto_budget_n: int = 2000,
        human_budget_n: int = 200,
        z_doc_cosine_threshold: float = 0.92,
    ) -> dict:
        """Partition AL sidecar ledger records into Auto-Distill Train, Human Review Queue, and QF Anomaly Pool."""
        dropped = Counter()
        distill_pool: list[tuple[float, str, dict]] = []
        review_pool: list[tuple[float, str, dict]] = []
        qf_pool: list[tuple[str, dict]] = []

        for rec in records:
            block_reason, co = self._check_holdout_and_key(rec)
            if block_reason is not None:
                dropped[block_reason] += 1
                continue

            nrec = _normalize_sidecar_record(rec)
            tier = str(nrec.get('supervision_tier') or '')
            src = str(nrec.get('label_source') or '')
            tr = nrec.get('teacher_resolution') or {}

            if tier in ('GREEN_AUTO', 'SELF_PRED_EXCLUDED') or src == 'local_green':
                dropped['green_self_excluded'] += 1
                continue
            if tier == 'local_self_unverified':
                dropped['self_unverified'] += 1
                continue

            if tier == 'QF_QUARANTINE':
                qf_pool.append((co, dict(rec)))
                continue

            score = self.score_multitask_candidate(nrec)
            is_disagreed = bool(tr.get('local_teacher_disagreed') or rec.get('teacher_disagreed'))
            is_other_role = tr.get('teacher_l2') == 'other' or rec.get('teacher_role_id') == 'other'
            body_len = len(str(rec.get('body') or ''))
            ext_cnt = int(tr.get('extracted_skill_count', rec.get('extracted_skill_count', 999)))
            is_sparse_long = body_len >= 300 and ext_cnt <= 2

            if tier == 'SILVER_DISAGREE_OR_SPARSE' or is_disagreed or is_other_role or is_sparse_long:
                enriched = dict(rec)
                enriched['al_acquisition_score'] = score
                review_pool.append((score, co, enriched))
            elif tier in VALID_TEACHER_TIERS or src in VALID_TEACHER_SOURCES:
                enriched = dict(rec)
                enriched['al_acquisition_score'] = score
                enriched['eligible_heads_mask'] = compute_eligible_heads_mask(nrec)
                distill_pool.append((score, co, enriched))
            else:
                dropped['unknown_supervision_tier'] += 1

        auto_distill_train: list[dict] = []
        co_counts_auto = Counter()
        for score, co, rec in sorted(distill_pool, key=lambda x: -x[0]):
            if co and co_counts_auto[co] >= self.max_per_company:
                dropped['company_diversity_cap'] += 1
                continue
            text = f"{rec.get('title') or ''}\n{rec.get('body') or ''}"
            is_dup, h = self._is_near_dup(text)
            if is_dup:
                dropped['simhash_near_dup'] += 1
                continue
            self._register_simhash(h)
            if co:
                co_counts_auto[co] += 1
            auto_distill_train.append(rec)
            if len(auto_distill_train) >= auto_budget_n:
                break

        human_review_queue: list[dict] = []
        co_counts_rev = Counter()
        selected_vecs: list[np.ndarray] = []
        for score, co, rec in sorted(review_pool, key=lambda x: -x[0]):
            if co and co_counts_rev[co] >= self.max_per_company:
                dropped['company_diversity_cap'] += 1
                continue
            text = f"{rec.get('title') or ''}\n{rec.get('body') or ''}"
            is_dup, h = self._is_near_dup(text)
            if is_dup:
                dropped['simhash_near_dup'] += 1
                continue
            rec_loc = rec.get('local_predictions') or rec.get('local_pred') or {}
            vec_raw = rec.get('z_doc') or (rec_loc.get('z_doc') if isinstance(rec_loc, dict) else None)
            vec_norm: np.ndarray | None = None
            if isinstance(vec_raw, (list, tuple, np.ndarray)) and len(vec_raw) > 0:
                v = np.asarray(vec_raw, dtype=np.float32)
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    vec_norm = v / nrm
                    if selected_vecs and max(float(np.dot(vec_norm, prev)) for prev in selected_vecs) > z_doc_cosine_threshold:
                        dropped['z_doc_redundant'] += 1
                        continue
            self._register_simhash(h)
            if co:
                co_counts_rev[co] += 1
            if vec_norm is not None:
                selected_vecs.append(vec_norm)
            human_review_queue.append(rec)
            if len(human_review_queue) >= human_budget_n:
                break

        qf_anomaly_pool: list[dict] = []
        co_counts_qf = Counter()
        for co, rec in qf_pool:
            if co and co_counts_qf[co] >= self.max_per_company:
                continue
            text = f"{rec.get('title') or ''}\n{rec.get('body') or ''}"
            is_dup, h = self._is_near_dup(text)
            if is_dup:
                continue
            self._register_simhash(h)
            if co:
                co_counts_qf[co] += 1
            qf_anomaly_pool.append(rec)

        return {
            'auto_distill_train': auto_distill_train,
            'human_review_queue': human_review_queue,
            'qf_anomaly_pool': qf_anomaly_pool,
            'stats': {
                'input_records': len(records),
                'auto_distill_count': len(auto_distill_train),
                'human_review_count': len(human_review_queue),
                'qf_anomaly_count': len(qf_anomaly_pool),
                'dropped_reasons': dict(dropped),
            },
        }

    @staticmethod
    def build_replay_training_mix(
        historical_gold: list[dict],
        new_al_batch: list[dict],
        *,
        replay_ratio: float = 0.70,
        seed: int = 2028,
    ) -> list[dict]:
        """Mix 70% stratified historical gold + 30% new AL samples to prevent catastrophic forgetting."""
        rng = random.Random(seed)
        if not new_al_batch:
            return list(historical_gold)
        target_hist = round(len(new_al_batch) * replay_ratio / max(1e-6, 1.0 - replay_ratio))
        by_role: dict[str, list[dict]] = {}
        for r in historical_gold:
            by_role.setdefault(str(r.get('role_id') or 'unknown'), []).append(r)
        for v in by_role.values():
            rng.shuffle(v)

        replay: list[dict] = []
        keys = sorted(by_role.keys())
        while len(replay) < min(target_hist, len(historical_gold)) and keys:
            nxt = []
            for k in keys:
                if by_role[k]:
                    replay.append(by_role[k].pop())
                if by_role[k]:
                    nxt.append(k)
                if len(replay) >= target_hist:
                    break
            keys = nxt

        mixed = replay + list(new_al_batch)
        rng.shuffle(mixed)
        return mixed


def verify_six_gate_promotion(prod_metrics: dict, cand_metrics: dict) -> PromotionGateResult:
    """Automated 6-Gate Canary Promotion Contract for continual learning checkpoints."""
    checks = {
        'gate1_overall_l2': {
            'prod': prod_metrics['l2_acc'],
            'cand': cand_metrics['l2_acc'],
            'rule': 'cand >= prod - 0.001',
            'pass': cand_metrics['l2_acc'] >= prod_metrics['l2_acc'] - 0.001,
        },
        'gate2_macro_f1': {
            'prod': prod_metrics['l2_macro_f1'],
            'cand': cand_metrics['l2_macro_f1'],
            'rule': 'cand >= prod',
            'pass': cand_metrics['l2_macro_f1'] >= prod_metrics['l2_macro_f1'],
        },
        'gate3_tail_and_cjk': {
            'prod': (prod_metrics['new18_l2_acc'], prod_metrics['cjk_skill_r']),
            'cand': (cand_metrics['new18_l2_acc'], cand_metrics['cjk_skill_r']),
            'rule': 'new18 >= prod - 0.002 AND cjk_r >= prod - 0.002',
            'pass': (
                cand_metrics['new18_l2_acc'] >= prod_metrics['new18_l2_acc'] - 0.002
                and cand_metrics['cjk_skill_r'] >= prod_metrics['cjk_skill_r'] - 0.002
            ),
        },
        'gate4_oot_auroc': {
            'prod': prod_metrics['oot_auroc'],
            'cand': cand_metrics['oot_auroc'],
            'rule': 'cand >= prod - 0.003',
            'pass': cand_metrics['oot_auroc'] >= prod_metrics['oot_auroc'] - 0.003,
        },
        'gate5_negated_leak_ceiling': {
            'prod': prod_metrics['negated_leak_rate'],
            'cand': cand_metrics['negated_leak_rate'],
            'rule': 'cand <= 0.015',
            'pass': cand_metrics['negated_leak_rate'] <= 0.015,
        },
        'gate6_calibration_ece': {
            'prod': prod_metrics['ece'],
            'cand': cand_metrics['ece'],
            'rule': 'cand <= prod + 0.005',
            'pass': cand_metrics['ece'] <= prod_metrics['ece'] + 0.005,
        },
    }
    return PromotionGateResult(passed=all(c['pass'] for c in checks.values()), checks=checks)


def verify_eight_gate_promotion(
    prod_metrics: dict,
    cand_metrics: dict,
    *,
    max_p95_ms: float = 120.0,
) -> PromotionGateResult:
    """Automated 8-Gate Canary Promotion Contract adding Tier-1 non-regression & hallucination/latency checks."""
    base = verify_six_gate_promotion(prod_metrics, cand_metrics)
    checks = dict(base.checks)

    tier1_keys = ('industry_mf1', 'seniority_mf1', 'manager_mf1', 'ai_mf1', 'hybrid_set_f1')
    tier1_deltas = {}
    tier1_pass = True
    for k in tier1_keys:
        if k in prod_metrics and k in cand_metrics:
            ok = float(cand_metrics[k]) >= float(prod_metrics[k]) - 0.005
            tier1_deltas[k] = {'prod': prod_metrics[k], 'cand': cand_metrics[k], 'pass': ok}
            tier1_pass = tier1_pass and ok
    checks['gate7_tier1_non_regression'] = {
        'details': tier1_deltas,
        'rule': 'all present Tier-1 MF1/Set-F1 >= prod - 0.005',
        'pass': tier1_pass,
    }

    halluc = int(cand_metrics.get('verbatim_hallucinations', 0))
    p95_ms = float(cand_metrics.get('cpu_p95_ms', 0.0))
    checks['gate8_hallucination_and_latency'] = {
        'verbatim_hallucinations': halluc,
        'cpu_p95_ms': p95_ms,
        'rule': f'hallucinations == 0 AND cpu_p95_ms <= {max_p95_ms}',
        'pass': halluc == 0 and p95_ms <= max_p95_ms,
    }
    return PromotionGateResult(passed=all(c['pass'] for c in checks.values()), checks=checks)
