"""Shadow Learning & Disagreement Mining runner against recent production BigQuery data.

Runs the local INT8 model alongside live production predictions (read-only by default),
buckets exact failure patterns (role conflicts, condenser vs neural skill misses,
noisy extra neural spans, snippet OOT false rejects, borderline unknown rescues),
and persists hard cases for zero-waste Warm-Start retraining.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from google.cloud import bigquery

from condenser import build_condensed_chunks
from infer import XDataLocalPredictor
from xdata_pipeline.cleaning.contracts import normalize

PROJECT = 'x-data-510511'
DATA_DIR = ROOT / 'data'
SHADOW_DIR = ROOT / 'shadow'
WATERMARK_PATH = SHADOW_DIR / 'shadow_watermark.json'


def analyze_shadow_pair(
    job: dict[str, Any],
    local_out: dict[str, Any],
    *,
    condensed_body_text: str | None = None,
    seen_role: bool = False,
    seen_body: bool = False,
) -> dict[str, Any]:
    """Compare one job's local prediction against production and classify disagreement buckets."""
    title = job.get('title') or ''
    body = job.get('body') or ''
    body_kind = job.get('body_kind') or 'full_description'
    prod_role_id = job.get('prod_role_id') or 'unknown'
    prod_role_family = job.get('prod_role_family') or 'unknown'
    prod_role_src = job.get('prod_role_source') or 'none'
    prod_skills = job.get('prod_skills') or []
    has_prod_llm_skills = bool(job.get('has_prod_llm_skills'))

    jc = local_out.get('job_classification') or {}
    local_role_id = jc.get('role_id') or 'unknown'
    local_role_family = jc.get('role_family') or 'unknown'
    l2_conf = float(jc.get('l2_confidence', 0.0))
    l1_conf = float(jc.get('l1_confidence', 0.0))
    local_skills = local_out.get('skills') or []

    if condensed_body_text is None:
        chunks = build_condensed_chunks(title, body, job.get('company_name'), max_body_chars=3400, chunk_char_limit=500, max_chunks=6)
        condensed_body_text = '\n'.join(
            body[seg.raw_start:seg.raw_end]
            for ch in chunks
            for seg in ch['segments']
            if getattr(seg, 'raw_start', -1) >= 0
        )
    cond_low = condensed_body_text.lower()
    body_low = body.lower()

    bucket_tags: list[str] = []

    # 1. Role audit buckets
    role_match = None
    role_family_match = None
    if prod_role_id != 'unknown':
        role_match = (local_role_id == prod_role_id)
        role_family_match = (local_role_family == prod_role_family)
        if not role_match:
            if prod_role_src == 'decisions':
                bucket_tags.append('role_conflict_decisions')
            elif prod_role_src == 'title_rule':
                bucket_tags.append('role_conflict_title_rule')
            else:
                bucket_tags.append('role_conflict_other')
        if body_kind == 'listing_snippet' and local_role_id == 'unknown':
            bucket_tags.append('snippet_false_oot_reject')
    else:
        if local_role_id == 'unknown':
            bucket_tags.append('oot_rejected')
        elif l2_conf >= 0.70:
            bucket_tags.append('unknown_rescued_high_conf')
        else:
            bucket_tags.append('unknown_rescued_borderline')

    # 2. Skill audit buckets (only on jobs that actually have production LLM skills)
    missed_skills: list[dict[str, str]] = []
    extra_neural_skills: list[dict[str, Any]] = []
    cat_diffs: list[dict[str, str]] = []
    assert_diffs: list[dict[str, str]] = []
    skill_tp = skill_fp = skill_fn = 0

    if has_prod_llm_skills and body_kind == 'full_description':
        local_by_norm: dict[str, dict[str, Any]] = {}
        for s in local_skills:
            nt = normalize(s.get('term') or '')
            if nt and nt not in local_by_norm:
                local_by_norm[nt] = s

        prod_hi_by_norm: dict[str, dict[str, Any]] = {}
        prod_any_norms: set[str] = set()
        for ps in prod_skills:
            if ps.get('mapping_status') == 'context_excluded':
                continue
            asrt = ps.get('assertion') or 'mentioned'
            if asrt not in ('required', 'preferred', 'mentioned'):
                continue
            raw_t = (ps.get('term') or '').strip()
            nt = normalize(raw_t)
            if not nt:
                continue
            prod_any_norms.add(nt)
            if (
                ps.get('confidence') == 'high'
                and len(raw_t) <= 42
                and len(raw_t.split()) <= 5
                and raw_t.lower() in body_low
                and nt not in prod_hi_by_norm
            ):
                prod_hi_by_norm[nt] = ps

        matched_norms = set(local_by_norm) & set(prod_hi_by_norm)
        skill_tp = len(matched_norms)
        skill_fp = len(set(local_by_norm) - set(prod_hi_by_norm))
        skill_fn = len(set(prod_hi_by_norm) - set(local_by_norm))

        for nt in sorted(matched_norms):
            ls = local_by_norm[nt]
            ps = prod_hi_by_norm[nt]
            pcat = ps.get('skill_category') or 'other'
            lcat = ls.get('skill_category') or 'other'
            if pcat != lcat:
                cat_diffs.append({'term': ps.get('term', nt), 'prod_category': pcat, 'local_category': lcat})
            pasrt = ps.get('assertion') or 'mentioned'
            lasrt = ls.get('assertion') or 'mentioned'
            if pasrt != lasrt:
                assert_diffs.append({'term': ps.get('term', nt), 'prod_assertion': pasrt, 'local_assertion': lasrt})

        for nt in sorted(set(prod_hi_by_norm) - set(local_by_norm)):
            ps = prod_hi_by_norm[nt]
            raw_t = (ps.get('term') or '').strip()
            miss_stage = 'in_condensed_window' if raw_t.lower() in cond_low else 'dropped_by_condenser_or_window'
            missed_skills.append({
                'term': raw_t,
                'norm_term': nt,
                'skill_category': ps.get('skill_category') or 'other',
                'assertion': ps.get('assertion') or 'mentioned',
                'miss_stage': miss_stage,
            })

        if missed_skills:
            bucket_tags.append('skill_fn_miss')
        if cat_diffs or assert_diffs:
            bucket_tags.append('skill_cat_or_assert_diff')

        for ls in local_skills:
            nt = normalize(ls.get('term') or '')
            if not nt or nt in prod_any_norms:
                continue
            if float(ls.get('confidence', 1.0)) < 0.97:
                extra_neural_skills.append({
                    'term': ls.get('term'),
                    'norm_term': nt,
                    'skill_category': ls.get('skill_category') or 'other',
                    'assertion': ls.get('assertion') or 'mentioned',
                    'confidence': float(ls.get('confidence', 0.0)),
                })
        if extra_neural_skills:
            bucket_tags.append('skill_fp_neural_candidate')

    return {
        'job_id': job.get('job_id'),
        'body_hash': job.get('body_hash'),
        'source': job.get('source'),
        'body_kind': body_kind,
        'company_name': job.get('company_name') or '',
        'title': title,
        'body_len': len(body),
        'first_seen_at': str(job.get('first_seen_at') or ''),
        'seen_in_train_or_test_roles': seen_role,
        'seen_in_train_or_test_bodies': seen_body,
        'prod_role_id': prod_role_id,
        'prod_role_family': prod_role_family,
        'prod_role_source': prod_role_src,
        'local_role_id': local_role_id,
        'local_role_family': local_role_family,
        'local_role_label': jc.get('role_label') or '資訊不足',
        'local_seniority': jc.get('seniority') or 'unknown',
        'local_l1_conf': l1_conf,
        'local_l2_conf': l2_conf,
        'role_match': role_match,
        'role_family_match': role_family_match,
        'has_prod_llm_skills': has_prod_llm_skills,
        'skill_tp': skill_tp,
        'skill_fp': skill_fp,
        'skill_fn': skill_fn,
        'missed_skills': missed_skills,
        'extra_neural_skills': extra_neural_skills,
        'cat_diffs': cat_diffs,
        'assert_diffs': assert_diffs,
        'local_skills': [
            {
                'term': s.get('term'),
                'skill_category': s.get('skill_category'),
                'assertion': s.get('assertion'),
                'confidence': s.get('confidence'),
            }
            for s in local_skills
        ],
        'prod_skills': prod_skills if has_prod_llm_skills else [],
        'bucket_tags': bucket_tags,
    }


def _load_watermark(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return set(data.get('evaluated_job_ids') or ())
    except Exception:
        return set()


def _save_watermark(path: Path, seen_ids: set[str], model_sig: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep bounded tail of last 50k job_ids so watermark JSON stays compact
    trimmed = sorted(seen_ids)[-50_000:]
    path.write_text(json.dumps({
        'model_signature': model_sig,
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'evaluated_job_ids': trimmed,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def fetch_recent_shadow_batch(
    client: bigquery.Client,
    *,
    hours: int = 24,
    min_age_hours: int = 0,
    max_unlabeled: int = 600,
    snippet_sample: int = 400,
) -> list[dict[str, Any]]:
    """Fetch last-N-hour production jobs across labeled full_desc, unlabeled full_desc, and listing_snippet."""
    upper_clause = (
        f"AND j.first_seen_at < TIMESTAMP_SUB(mx.max_fs, INTERVAL {int(min_age_hours)} HOUR) "
        f"AND j.body_observed_at < TIMESTAMP_SUB(mx.max_bo, INTERVAL {int(min_age_hours)} HOUR)"
    ) if min_age_hours > 0 else ""

    sql_labeled_full = f"""
    WITH mx AS (
      SELECT MAX(first_seen_at) AS max_fs, MAX(body_observed_at) AS max_bo
      FROM `{PROJECT}.x_serving_dev.v_jobs_current`
    ),
    recent AS (
      SELECT
        j.job_id,
        TO_HEX(SHA256(COALESCE(j.body, ''))) AS body_hash,
        j.source,
        j.body_kind,
        COALESCE(j.company_name, '') AS company_name,
        COALESCE(j.title, '') AS title,
        COALESCE(j.body, '') AS body,
        j.first_seen_at,
        COALESCE(r.role_id, 'unknown') AS prod_role_id,
        COALESCE(r.role_family, 'unknown') AS prod_role_family,
        COALESCE(r.role_classification_source, 'none') AS prod_role_source
      FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
      CROSS JOIN mx
      LEFT JOIN `{PROJECT}.x_serving_dev.v_job_role_classifications` r USING (job_id)
      WHERE j.body_kind = 'full_description'
        AND LENGTH(COALESCE(j.body, '')) >= 40
        AND (
          j.first_seen_at >= TIMESTAMP_SUB(mx.max_fs, INTERVAL {int(hours)} HOUR)
          OR j.body_observed_at >= TIMESTAMP_SUB(mx.max_bo, INTERVAL {int(hours)} HOUR)
        )
        {upper_clause}
    ),
    skills_agg AS (
      SELECT
        job_id,
        ARRAY_AGG(STRUCT(
          raw_term AS term,
          skill_category,
          assertion,
          confidence,
          mapping_status
        )) AS prod_skills
      FROM (
        SELECT DISTINCT job_id, raw_term, skill_category, assertion, confidence, mapping_status
        FROM `{PROJECT}.x_serving_dev.v_llm_job_skills`
        WHERE job_id IN (SELECT job_id FROM recent)
          AND LENGTH(TRIM(COALESCE(raw_term, ''))) BETWEEN 1 AND 80
      )
      GROUP BY job_id
    )
    SELECT
      r.*,
      (s.job_id IS NOT NULL) AS has_prod_llm_skills,
      COALESCE(s.prod_skills, []) AS prod_skills
    FROM recent r
    LEFT JOIN skills_agg s USING (job_id)
    WHERE r.prod_role_id != 'unknown' OR s.job_id IS NOT NULL
    ORDER BY r.first_seen_at DESC
    """

    sql_unlabeled_full = f"""
    WITH mx AS (
      SELECT MAX(first_seen_at) AS max_fs, MAX(body_observed_at) AS max_bo
      FROM `{PROJECT}.x_serving_dev.v_jobs_current`
    )
    SELECT
      j.job_id,
      TO_HEX(SHA256(COALESCE(j.body, ''))) AS body_hash,
      j.source,
      j.body_kind,
      COALESCE(j.company_name, '') AS company_name,
      COALESCE(j.title, '') AS title,
      COALESCE(j.body, '') AS body,
      j.first_seen_at,
      'unknown' AS prod_role_id,
      'unknown' AS prod_role_family,
      'none' AS prod_role_source,
      FALSE AS has_prod_llm_skills,
      [] AS prod_skills
    FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
    CROSS JOIN mx
    LEFT JOIN `{PROJECT}.x_serving_dev.v_job_role_classifications` r USING (job_id)
    LEFT JOIN (
      SELECT DISTINCT job_id FROM `{PROJECT}.x_serving_dev.v_llm_job_skills`
    ) s USING (job_id)
    WHERE j.body_kind = 'full_description'
      AND LENGTH(COALESCE(j.body, '')) BETWEEN 80 AND 4500
      AND COALESCE(r.role_id, 'unknown') = 'unknown'
      AND s.job_id IS NULL
      AND (
        j.first_seen_at >= TIMESTAMP_SUB(mx.max_fs, INTERVAL {int(hours)} HOUR)
        OR j.body_observed_at >= TIMESTAMP_SUB(mx.max_bo, INTERVAL {int(hours)} HOUR)
      )
      {upper_clause}
    ORDER BY FARM_FINGERPRINT(j.job_id)
    LIMIT {int(max_unlabeled)}
    """

    sql_snippets = f"""
    WITH mx AS (
      SELECT MAX(first_seen_at) AS max_fs, MAX(body_observed_at) AS max_bo
      FROM `{PROJECT}.x_serving_dev.v_jobs_current`
    )
    SELECT
      j.job_id,
      TO_HEX(SHA256(COALESCE(j.body, ''))) AS body_hash,
      j.source,
      j.body_kind,
      COALESCE(j.company_name, '') AS company_name,
      COALESCE(j.title, '') AS title,
      COALESCE(j.body, '') AS body,
      j.first_seen_at,
      r.role_id AS prod_role_id,
      r.role_family AS prod_role_family,
      COALESCE(r.role_classification_source, 'title_rule') AS prod_role_source,
      FALSE AS has_prod_llm_skills,
      [] AS prod_skills
    FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
    CROSS JOIN mx
    JOIN `{PROJECT}.x_serving_dev.v_job_role_classifications` r USING (job_id)
    WHERE j.body_kind = 'listing_snippet'
      AND r.role_id != 'unknown'
      AND LENGTH(TRIM(COALESCE(j.title, ''))) > 0
      AND (
        j.first_seen_at >= TIMESTAMP_SUB(mx.max_fs, INTERVAL {int(hours)} HOUR)
        OR j.body_observed_at >= TIMESTAMP_SUB(mx.max_bo, INTERVAL {int(hours)} HOUR)
      )
      {upper_clause}
    ORDER BY FARM_FINGERPRINT(j.job_id)
    LIMIT {int(snippet_sample)}
    """

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for name, q in (
        ('labeled_full', sql_labeled_full),
        ('unlabeled_full', sql_unlabeled_full),
        ('labeled_snippets', sql_snippets),
    ):
        batch = []
        for r in client.query(q).result():
            d = dict(r)
            d['prod_skills'] = [dict(x) for x in (d.get('prod_skills') or [])]
            if d['job_id'] not in seen_ids:
                seen_ids.add(d['job_id'])
                batch.append(d)
        print(f'[Fetch {name}] {len(batch)} rows', flush=True)
        rows.extend(batch)
    return rows


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f = 2 * p * r / max(1e-9, p + r)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'p': round(p, 4), 'r': round(r, 4), 'f1': round(f, 4)}


def summarize_shadow_results(results: list[dict[str, Any]], *, elapsed_sec: float) -> dict[str, Any]:
    """Aggregate metrics, top missed/extra skills, and concrete failure examples."""
    def _role_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        labeled = [x for x in subset if x['prod_role_id'] != 'unknown']
        n = len(labeled)
        if not n:
            return {'n': 0}
        l1_ok = sum(1 for x in labeled if x['role_family_match'])
        l2_ok = sum(1 for x in labeled if x['role_match'])
        rej = sum(1 for x in labeled if x['local_role_id'] == 'unknown')
        hi = [x for x in labeled if x['local_l2_conf'] >= 0.70]
        hi_ok = sum(1 for x in hi if x['role_match'])
        return {
            'n': n,
            'l1_acc': round(l1_ok / n, 4),
            'l2_acc': round(l2_ok / n, 4),
            'false_oot_reject_rate': round(rej / n, 4),
            'conf70_cov': round(len(hi) / n, 4),
            'conf70_acc': round(hi_ok / max(1, len(hi)), 4),
        }

    full_res = [x for x in results if x['body_kind'] == 'full_description']
    snip_res = [x for x in results if x['body_kind'] == 'listing_snippet']
    unseen_full = [x for x in full_res if not x['seen_in_train_or_test_roles']]

    full_role_all = _role_stats(full_res)
    full_role_unseen = _role_stats(unseen_full)
    full_decisions = _role_stats([x for x in full_res if x['prod_role_source'] == 'decisions'])
    full_title_rule = _role_stats([x for x in full_res if x['prod_role_source'] == 'title_rule'])
    snip_role = _role_stats(snip_res)

    skill_jobs = [x for x in full_res if x['has_prod_llm_skills']]
    skill_unseen = [x for x in skill_jobs if not x['seen_in_train_or_test_bodies']]

    def _skill_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        tp = sum(x['skill_tp'] for x in subset)
        fp = sum(x['skill_fp'] for x in subset)
        fn = sum(x['skill_fn'] for x in subset)
        matched_total = tp
        cat_ok = matched_total - sum(len(x['cat_diffs']) for x in subset)
        asrt_ok = matched_total - sum(len(x['assert_diffs']) for x in subset)
        miss_in_win = sum(1 for x in subset for m in x['missed_skills'] if m['miss_stage'] == 'in_condensed_window')
        miss_drop = sum(1 for x in subset for m in x['missed_skills'] if m['miss_stage'] == 'dropped_by_condenser_or_window')
        res = _prf(tp, fp, fn)
        res.update({
            'n_jobs': len(subset),
            'matched_cat_acc': round(cat_ok / max(1, matched_total), 4),
            'matched_assert_acc': round(asrt_ok / max(1, matched_total), 4),
            'miss_in_condensed_window': miss_in_win,
            'miss_dropped_by_condenser_or_window': miss_drop,
        })
        return res

    missed_counter: Counter[tuple[str, str, str]] = Counter()
    missed_cat_counter: Counter[str] = Counter()
    extra_neural_counter: Counter[tuple[str, str]] = Counter()
    for x in skill_jobs:
        for m in x['missed_skills']:
            missed_counter[(m['norm_term'], m['skill_category'], m['miss_stage'])] += 1
            missed_cat_counter[m['skill_category']] += 1
        for ex in x['extra_neural_skills']:
            extra_neural_counter[(ex['norm_term'], ex['skill_category'])] += 1

    unknown_full = [x for x in full_res if x['prod_role_id'] == 'unknown']
    oot_rejected_list = [x for x in unknown_full if 'oot_rejected' in x['bucket_tags']]
    rescued_hi_list = [x for x in unknown_full if 'unknown_rescued_high_conf' in x['bucket_tags']]
    rescued_border_list = [x for x in unknown_full if 'unknown_rescued_borderline' in x['bucket_tags']]

    role_conflicts = [
        {
            'job_id': x['job_id'],
            'source': x['source'],
            'body_kind': x['body_kind'],
            'company_name': x['company_name'],
            'title': x['title'],
            'prod_role': f"{x['prod_role_id']} ({x['prod_role_source']})",
            'local_role': f"{x['local_role_id']} ({x['local_role_label']})",
            'l1_conf': x['local_l1_conf'],
            'l2_conf': x['local_l2_conf'],
        }
        for x in results
        if x['prod_role_id'] != 'unknown' and not x['role_match']
    ]

    worst_skill_jobs = sorted(
        (x for x in skill_jobs if len(x['missed_skills']) >= 3),
        key=lambda x: (-len(x['missed_skills']), x['skill_tp']),
    )[:12]

    bucket_counts = Counter(tag for x in results for tag in x['bucket_tags'])

    return {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'total_evaluated': len(results),
        'elapsed_seconds': round(elapsed_sec, 1),
        'ms_per_job': round(elapsed_sec * 1000.0 / max(1, len(results)), 2),
        'bucket_counts': dict(bucket_counts),
        'role_metrics': {
            'full_description_all': full_role_all,
            'full_description_strictly_unseen': full_role_unseen,
            'full_description_vs_gemini_decisions': full_decisions,
            'full_description_vs_title_rule': full_title_rule,
            'listing_snippet_vs_prod': snip_role,
        },
        'skill_metrics': {
            'full_description_all_with_prod_skills': _skill_stats(skill_jobs),
            'full_description_strictly_unseen': _skill_stats(skill_unseen),
            'missed_by_category': dict(missed_cat_counter.most_common()),
        },
        'unknown_audit': {
            'total_unknown_full_desc': len(unknown_full),
            'oot_rejected_cnt': len(oot_rejected_list),
            'rescued_high_conf_cnt': len(rescued_hi_list),
            'rescued_borderline_cnt': len(rescued_border_list),
            'rescued_role_distribution': dict(Counter(x['local_role_id'] for x in rescued_hi_list + rescued_border_list).most_common(15)),
            'sample_oot_rejected': [
                {'source': x['source'], 'company': x['company_name'], 'title': x['title'], 'l1_conf': x['local_l1_conf'], 'l2_conf': x['local_l2_conf']}
                for x in oot_rejected_list[:20]
            ],
            'sample_rescued_high_conf': [
                {'source': x['source'], 'company': x['company_name'], 'title': x['title'], 'local_role': f"{x['local_role_id']} ({x['local_role_label']})", 'l2_conf': x['local_l2_conf']}
                for x in rescued_hi_list[:20]
            ],
            'sample_rescued_borderline': [
                {'source': x['source'], 'company': x['company_name'], 'title': x['title'], 'local_role': f"{x['local_role_id']} ({x['local_role_label']})", 'l2_conf': x['local_l2_conf']}
                for x in rescued_border_list[:20]
            ],
        },
        'top_missed_prod_skills': [
            {'term': t, 'skill_category': c, 'miss_stage': st, 'count': cnt}
            for (t, c, st), cnt in missed_counter.most_common(25)
        ],
        'top_extra_neural_skills': [
            {'term': t, 'skill_category': c, 'count': cnt}
            for (t, c), cnt in extra_neural_counter.most_common(25)
        ],
        'role_conflicts': role_conflicts[:30],
        'worst_skill_miss_examples': [
            {
                'source': x['source'],
                'company_name': x['company_name'],
                'title': x['title'],
                'body_len': x['body_len'],
                'seen_before': x['seen_in_train_or_test_bodies'],
                'local_skills': [s['term'] for s in x['local_skills'][:15]],
                'missed_skills': x['missed_skills'][:15],
            }
            for x in worst_skill_jobs
        ],
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    rm = summary['role_metrics']
    sm = summary['skill_metrics']
    ua = summary['unknown_audit']
    lines = [
        f"# Last-24h Shadow Learning Diagnostic Report ({summary['generated_at']})",
        '',
        f"- **Total Evaluated**: `{summary['total_evaluated']}` jobs in `{summary['elapsed_seconds']}s` (`{summary['ms_per_job']} ms/job` on CPU INT8)",
        f"- **Bucket Counts**: `{summary['bucket_counts']}`",
        '',
        '## 1. Role Classification (Prod vs Local v3 INT8)',
        f"- `full_description` All Labeled: `{rm['full_description_all']}`",
        f"- `full_description` Strictly Unseen: `{rm['full_description_strictly_unseen']}`",
        f"- `full_description` vs Gemini `decisions`: `{rm['full_description_vs_gemini_decisions']}`",
        f"- `listing_snippet` vs Prod: `{rm['listing_snippet_vs_prod']}`",
        '',
        '## 2. Skill Extraction (Prod Atomic High-Conf vs Local v3 INT8)',
        f"- All `full_description` w/ Prod Skills: `{sm['full_description_all_with_prod_skills']}`",
        f"- Strictly Unseen: `{sm['full_description_strictly_unseen']}`",
        f"- Missed By Category: `{sm['missed_by_category']}`",
        '',
        '## 3. Top Missed Production Skills',
    ]
    for item in summary['top_missed_prod_skills'][:15]:
        lines.append(f"- `{item['term']}` ({item['skill_category']}) x{item['count']} — `{item['miss_stage']}`")
    lines.extend(['', '## 4. Top Extra Neural Spans (Not in Prod LLM Skills)'])
    for item in summary['top_extra_neural_skills'][:15]:
        lines.append(f"- `{item['term']}` ({item['skill_category']}) x{item['count']}")
    lines.extend(['', '## 5. Role Conflicts'])
    for rc in summary['role_conflicts'][:15]:
        lines.append(f"- [{rc['body_kind']}][{rc['source']}] `{rc['title']}` | Prod=`{rc['prod_role']}` vs Local=`{rc['local_role']}` (`conf={rc['l2_conf']}`)")
    lines.extend(['', '## 6. Unknown Audit Summary'])
    lines.append(f"- Total `unknown` `full_description`: `{ua['total_unknown_full_desc']}` | OOT Rejected: `{ua['oot_rejected_cnt']}` | Rescued High-Conf (`>=0.70`): `{ua['rescued_high_conf_cnt']}` | Borderline: `{ua['rescued_borderline_cnt']}`")
    return '\n'.join(lines) + '\n'


def run_shadow(
    *,
    hours: int = 24,
    min_age_hours: int = 0,
    max_unlabeled: int = 600,
    snippet_sample: int = 400,
    ignore_watermark: bool = False,
) -> dict[str, Any]:
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    role_known_ids = {json.loads(l)['job_id'] for l in (DATA_DIR / 'roles_stratified.jsonl').open()} if (DATA_DIR / 'roles_stratified.jsonl').exists() else set()
    body_known_hashes = {json.loads(l)['body_hash'] for l in (DATA_DIR / 'bodies_stratified.jsonl').open()} if (DATA_DIR / 'bodies_stratified.jsonl').exists() else set()

    watermark_ids = set() if ignore_watermark else _load_watermark(WATERMARK_PATH)
    client = bigquery.Client(project=PROJECT, location='asia-east1')
    jobs = fetch_recent_shadow_batch(client, hours=hours, min_age_hours=min_age_hours, max_unlabeled=max_unlabeled, snippet_sample=snippet_sample)
    if watermark_ids:
        jobs = [j for j in jobs if j['job_id'] not in watermark_ids]
        print(f'[Watermark] Remaining new jobs to shadow-eval: {len(jobs)}', flush=True)

    pred = XDataLocalPredictor(use_int8=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    hard_cases: list[dict[str, Any]] = []
    hard_tags = {'role_conflict_decisions', 'role_conflict_title_rule', 'skill_fn_miss', 'unknown_rescued_borderline', 'snippet_false_oot_reject'}

    for idx, job in enumerate(jobs, 1):
        out = pred.predict(job['title'], job['body'], job['company_name'])
        chunks = build_condensed_chunks(job['title'], job['body'], job['company_name'], max_body_chars=7200, chunk_char_limit=520, max_chunks=9)
        cond_body = '\n'.join(
            (job['body'] or '')[seg.raw_start:seg.raw_end]
            for ch in chunks
            for seg in ch['segments']
            if getattr(seg, 'raw_start', -1) >= 0
        )
        rec = analyze_shadow_pair(
            job,
            out,
            condensed_body_text=cond_body,
            seen_role=(job['job_id'] in role_known_ids),
            seen_body=(job['body_hash'] in body_known_hashes),
        )
        results.append(rec)
        if set(rec['bucket_tags']) & hard_tags:
            hard_cases.append({
                'job_id': job['job_id'],
                'body_hash': job['body_hash'],
                'source': job['source'],
                'body_kind': job['body_kind'],
                'company_name': job['company_name'],
                'title': job['title'],
                'body': job['body'],
                'prod_role_id': job['prod_role_id'],
                'prod_role_family': job['prod_role_family'],
                'prod_role_source': job['prod_role_source'],
                'local_role_id': rec['local_role_id'],
                'local_l2_conf': rec['local_l2_conf'],
                'missed_skills': rec['missed_skills'],
                'bucket_tags': rec['bucket_tags'],
            })
        if idx % 250 == 0:
            print(f'[Shadow] Evaluated {idx}/{len(jobs)} jobs...', flush=True)

    elapsed = time.perf_counter() - t0
    summary = summarize_shadow_results(results, elapsed_sec=elapsed)

    tag = f'{min_age_hours}to{hours}h' if min_age_hours > 0 else f'{hours}h'
    eval_path = SHADOW_DIR / f'shadow_eval_{tag}.jsonl'
    hard_path = SHADOW_DIR / 'shadow_hard_cases.jsonl'
    summary_path = SHADOW_DIR / f'shadow_summary_{tag}.json'
    report_path = SHADOW_DIR / f'shadow_report_{tag}.md'

    with eval_path.open('w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with hard_path.open('w', encoding='utf-8') as f:
        for h in hard_cases:
            f.write(json.dumps(h, ensure_ascii=False) + '\n')
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    report_path.write_text(render_markdown_report(summary), encoding='utf-8')

    calib_sig = hashlib.md5(json.dumps(pred.calib, sort_keys=True).encode()).hexdigest()[:10]
    _save_watermark(WATERMARK_PATH, watermark_ids | {j['job_id'] for j in jobs}, f'v4-int8-{calib_sig}')
    print(f'[Done] Shadow summary -> {summary_path} | hard_cases={len(hard_cases)} -> {hard_path}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description='Run Shadow Learning evaluation against recent BigQuery production data.')
    parser.add_argument('--hours', type=int, default=24)
    parser.add_argument('--min-age-hours', type=int, default=0)
    parser.add_argument('--max-unlabeled', type=int, default=600)
    parser.add_argument('--snippet-sample', type=int, default=400)
    parser.add_argument('--ignore-watermark', action='store_true')
    args = parser.parse_args()
    run_shadow(
        hours=args.hours,
        min_age_hours=args.min_age_hours,
        max_unlabeled=args.max_unlabeled,
        snippet_sample=args.snippet_sample,
        ignore_watermark=args.ignore_watermark,
    )


if __name__ == '__main__':
    main()
