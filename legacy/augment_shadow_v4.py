"""Leak-free Shadow Replay dataset augmenter for v4 training.

Strictly preserves zero-leakage by ONLY appending 24h shadow rows whose deterministic
`_split_md5` lands in `train` or `val`. Any `_split_md5 == 'test'` job_id / body_hash
remains completely untouched for apples-to-apples v3 vs v4 evaluation.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'legacy'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from google.cloud import bigquery

from condenser import build_condensed_chunks, extract_all_valid_body_segments
from dataset_builder import VALID_CATEGORIES, _split_md5
from domain_rules import domain_lexicon_entries, extract_domain_skills
from xdata_pipeline.cleaning import body_rules
from xdata_pipeline.cleaning.contracts import normalize

PROJECT = 'x-data-510511'
DATA_DIR = ROOT / 'data'
SHADOW_EVAL = ROOT / 'shadow' / 'shadow_eval_24h.jsonl'

_BAD_PHRASE_RE = re.compile(
    r'^(?:plan and|communicate with|sustain and|identifying|committed to|master |'
    r'be responsible|good understanding|assist in|collaborate with|deliver |'
    r'ensure |manage and|participate in)\b',
    re.I,
)


def main():
    lex_path = DATA_DIR / 'approved_skill_lexicon.json'
    lex = json.loads(lex_path.read_text(encoding='utf-8'))
    pos_lex = lex['positive_skills']
    excl_set = set(lex['excluded_non_skills'])
    added_lex = 0
    for alias, meta in domain_lexicon_entries().items():
        if alias and meta['skill_category'] in VALID_CATEGORIES and alias not in pos_lex:
            pos_lex[alias] = meta
            added_lex += 1
    excl_set = excl_set - set(pos_lex.keys())
    lex['positive_skills'] = pos_lex
    lex['excluded_non_skills'] = sorted(excl_set)
    lex_path.write_text(json.dumps(lex, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Lexicon] Merged +{added_lex} new entries -> positive_skills={len(pos_lex)}')

    shadow_rows = [json.loads(l) for l in SHADOW_EVAL.open(encoding='utf-8')]
    all_job_ids = sorted({r['job_id'] for r in shadow_rows if r.get('job_id')})

    client = bigquery.Client(project=PROJECT, location='asia-east1')
    q = f"""
    SELECT job_id, source, COALESCE(company_name, '') AS company_name, COALESCE(title, '') AS title, body
    FROM `{PROJECT}.x_serving_dev.v_jobs_current`
    WHERE job_id IN UNNEST(@job_ids)
    """
    cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter('job_ids', 'STRING', all_job_ids)])
    raw_by_id = {r['job_id']: dict(r) for r in client.query(q, job_config=cfg).result()}
    print(f'[BQ] Fetched full bodies for {len(raw_by_id)} shadow job_ids')

    # 1. Leak-free Bodies Augmentation (train/val ONLY!)
    bodies_path = DATA_DIR / 'bodies_stratified.jsonl'
    existing_bodies = [json.loads(l) for l in bodies_path.open(encoding='utf-8')]
    seen_hashes = {r['body_hash'] for r in existing_bodies}
    appended_bodies = Counter()
    skipped_test_b = 0

    for sr in shadow_rows:
        if sr.get('body_kind') != 'full_description' or not sr.get('has_prod_llm_skills'):
            continue
        bh = sr['body_hash']
        if bh in seen_hashes:
            continue
        sp = _split_md5(bh)
        if sp == 'test':
            skipped_test_b += 1
            continue
        raw = raw_by_id.get(sr['job_id'])
        if not raw or not raw.get('body'):
            continue
        body = raw['body']
        title = raw['title']
        comp = raw['company_name']

        clean_skills = []
        seen_t = set()
        for s in (sr.get('prod_skills') or []):
            if s.get('mapping_status') == 'context_excluded' or s.get('confidence') != 'high':
                continue
            t = (s.get('term') or '').strip()
            tl = normalize(t)
            asrt = s.get('assertion') or 'mentioned'
            if (
                not t
                or len(t) > 42
                or len(t.split()) > 5
                or _BAD_PHRASE_RE.match(t)
                or tl in excl_set
                or asrt not in ('required', 'preferred', 'mentioned')
                or (tl, asrt) in seen_t
            ):
                continue
            cat = s.get('skill_category') or pos_lex.get(tl, {}).get('skill_category', 'other')
            if cat not in VALID_CATEGORIES:
                cat = 'other'
            seen_t.add((tl, asrt))
            clean_skills.append({'term': t, 'skill_category': cat, 'assertion': asrt})

        all_segs = extract_all_valid_body_segments(title, body)
        plan = body_rules.plan(body, company_name=comp)
        domain_hits = extract_domain_skills(body, all_segs, company_name=comp)
        for ks in list(plan['known']) + domain_hits:
            if ks.get('assertion') == 'negated':
                continue
            t = ks['term'].strip()
            tl = normalize(t)
            asrt = ks.get('assertion') or 'mentioned'
            if not t or tl in excl_set or (tl, asrt) in seen_t:
                continue
            cat = ks.get('skill_category') or pos_lex.get(tl, {}).get('skill_category', 'other')
            if cat not in VALID_CATEGORIES:
                cat = 'other'
            seen_t.add((tl, asrt))
            clean_skills.append({'term': t, 'skill_category': cat, 'assertion': asrt})

        seen_hashes.add(bh)
        existing_bodies.append({
            'body_hash': bh,
            'source': raw['source'],
            'title': title,
            'company_name': comp,
            'body': body,
            'skills': clean_skills,
            'split': sp,
        })
        appended_bodies[sp] += 1

    with bodies_path.open('w', encoding='utf-8') as f:
        for r in existing_bodies:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'[Bodies Augmented] +{dict(appended_bodies)} (strictly excluded test={skipped_test_b}) -> total={len(existing_bodies)}')

    # 2. Leak-free Roles Augmentation (train/val ONLY, includes full_description + listing_snippet!)
    roles_path = DATA_DIR / 'roles_stratified.jsonl'
    existing_roles = [json.loads(l) for l in roles_path.open(encoding='utf-8')]
    seen_role_ids = {r['job_id'] for r in existing_roles}
    appended_roles = Counter()
    skipped_test_r = 0

    for sr in shadow_rows:
        jid = sr['job_id']
        prod_rid = sr.get('prod_role_id') or 'unknown'
        prod_fam = sr.get('prod_role_family') or 'unknown'
        if prod_rid == 'unknown' or prod_fam == 'unknown' or jid in seen_role_ids:
            continue
        sp_r = _split_md5(jid)
        if sp_r == 'test':
            skipped_test_r += 1
            continue
        raw = raw_by_id.get(jid)
        if not raw or not (raw.get('title') or '').strip():
            continue
        seen_role_ids.add(jid)
        existing_roles.append({
            'job_id': jid,
            'source': raw['source'],
            'title': raw['title'],
            'body': (raw['body'] or '')[:3200],
            'role_id': prod_rid,
            'role_family': prod_fam,
            'role_classification_source': f"shadow_{sr.get('prod_role_source', 'prod')}",
            'split': sp_r,
            'is_synthetic': False,
        })
        appended_roles[sp_r] += 1

    with roles_path.open('w', encoding='utf-8') as f:
        for r in existing_roles:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'[Roles Augmented] +{dict(appended_roles)} (strictly excluded test={skipped_test_r}) -> total={len(existing_roles)}')


if __name__ == '__main__':
    main()
