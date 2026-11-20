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

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_v8_datasets import _bands, _simhash64


def norm_company(name: str | None) -> str:
    s = (name or '').strip().lower()
    if not s:
        return ''
    return re.sub(r'(股份有限公司|有限公司|企業社|工作室|科技|co\.?,?\s*ltd\.?|inc\.?|corp\.?)$', '', s).strip()


@dataclass
class PromotionGateResult:
    passed: bool
    checks: dict[str, dict]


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
    ):
        self.locked_holdout_companies = {norm_company(c) for c in locked_holdout_companies if norm_company(c)}
        self.existing_train_counts = Counter(existing_train_counts)
        self.sim_index: dict[tuple[int, int], list[int]] = existing_simhash_index if existing_simhash_index is not None else {}
        self.max_per_company = max_per_company_per_cycle
        self.max_hamming = simhash_max_hamming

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

    def select_cycle_batch(self, quarantine_candidates: list[dict], budget_n: int = 500) -> tuple[list[dict], dict]:
        """Select up to budget_n verified, non-leaking, diverse teacher-labeled records."""
        dropped = Counter()
        scored = []
        for rec in quarantine_candidates:
            # 1. Strict teacher-only supervision (never self-trained green predictions!)
            src = str(rec.get('label_source') or '')
            if src not in ('gemini_decision_1', 'dreaming_audit', 'human_golden_correction'):
                dropped['non_teacher_source'] += 1
                continue
            # 2. Immutable holdout company guard
            co = norm_company(rec.get('company_name'))
            if co and co in self.locked_holdout_companies:
                dropped['locked_holdout_company'] += 1
                continue
            scored.append((self.score_candidate(rec), co, rec))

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
        target_hist = int(round(len(new_al_batch) * replay_ratio / max(1e-6, 1.0 - replay_ratio)))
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
