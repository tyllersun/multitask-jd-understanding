"""Export curated Skill Lexicon, pure full_description Dual-Agreement Roles (63 classes), and clean Skill Bodies."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from google.cloud import bigquery
from condenser import build_condensed_chunks
from domain_rules import domain_lexicon_entries, extract_domain_skills
from xdata_pipeline.cleaning import body_rules, role_classification
from xdata_pipeline.cleaning.contracts import normalize

PROJECT = 'x-data-510511'
DATA_DIR = ROOT / 'data'
TAXONOMY_CSV = PIPELINES_ROOT / 'dbt/seeds/job_role_taxonomy.csv'
SKILL_ALIASES_CSV = PIPELINES_ROOT / 'dbt/seeds/skill_aliases.csv'
VALID_CATEGORIES = frozenset({
    'business', 'cloud', 'data', 'database', 'design', 'devops',
    'framework', 'hardware', 'language', 'office', 'other', 'security', 'soft_skill',
})

TAIL_TITLE_PATTERNS = (
    ('education_support', re.compile(r'教務|課務|助教|education\s*support', re.I)),
    ('hotel_front_desk', re.compile(r'櫃檯接待|飯店櫃檯|front\s*desk|櫃[檯台]人員.*飯店|飯店.*櫃[檯台]', re.I)),
    ('implementation_consultant', re.compile(r'導入顧問|implementation\s*consultant|erp\s*顧問|sap\s*顧問', re.I)),
    ('database_administrator', re.compile(r'\bdba\b|資料庫管理|database\s*administrator', re.I)),
    ('ai_researcher', re.compile(r'ai\s*researcher|ai\s*研究|人工智慧研究|機器學習研究', re.I)),
    ('ux_designer', re.compile(r'\bux\s*designer|使用者體驗設計|ux\s*設計', re.I)),
    ('ui_designer', re.compile(r'\bui\s*designer|介面設計|ui\s*設計', re.I)),
    ('embedded_engineer', re.compile(r'embedded|嵌入式', re.I)),
    ('ic_design_engineer', re.compile(r'ic\s*設計|數位\s*ic|類比\s*ic|ic\s*design|rtl\s*design|asic', re.I)),
    ('supply_chain_planner', re.compile(r'生管|物控|供應鏈規劃|supply\s*chain\s*planner|demand\s*planner|物料規劃', re.I)),
    ('customer_success', re.compile(r'客戶成功|customer\s*success|\bcsm\b', re.I)),
)


def _split_md5(key: str) -> str:
    bucket = int(hashlib.md5(key.encode()).hexdigest()[:4], 16) % 10
    return 'test' if bucket >= 8 else ('val' if bucket == 7 else 'train')


def _latest_suffix(client: bigquery.Client, dataset: str, prefix: str) -> str:
    tables = [t.table_id for t in client.list_tables(f'{PROJECT}.{dataset}') if t.table_id.startswith(prefix)]
    return sorted(tables)[-1]


def export_lexicon(client: bigquery.Client, r_suffix: str) -> dict:
    """Build verified positive skills (13-class) + pure context_excluded blocklist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / 'approved_skill_lexicon.json'

    sql = f"""
    SELECT
      LOWER(TRIM(raw_term)) AS norm_term,
      ANY_VALUE(skill_name) AS skill_name,
      ANY_VALUE(skill_category) AS skill_category,
      COUNTIF(mapping_status IN ('reviewed_alias_llm', 'exact_alias_llm', 'exact_alias_dictionary') AND confidence = 'high') AS pos_cnt,
      COUNTIF(mapping_status = 'context_excluded') AS excl_cnt
    FROM `{PROJECT}.x_mart_labor_dev.llm_job_skills__{r_suffix}`
    WHERE LENGTH(TRIM(COALESCE(raw_term, ''))) BETWEEN 1 AND 80
    GROUP BY 1
    """
    pos_skills: dict[str, dict] = {}
    pure_excluded: list[str] = []
    for row in client.query(sql).result():
        t = (row['norm_term'] or '').strip()
        if not t:
            continue
        cat = row['skill_category'] or 'other'
        if row['pos_cnt'] > 0 and cat in VALID_CATEGORIES:
            pos_skills[t] = {'canonical_name': row['skill_name'] or t, 'skill_category': cat}
        elif row['pos_cnt'] == 0 and row['excl_cnt'] >= 2:
            pure_excluded.append(t)

    # Merge checked-in skill_aliases.csv + precision domain_rules entries so every deterministic alias is covered
    with SKILL_ALIASES_CSV.open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            alias = normalize(r['alias'])
            cat = r.get('skill_category') or 'other'
            if alias and cat in VALID_CATEGORIES:
                pos_skills.setdefault(alias, {'canonical_name': r['canonical_name'], 'skill_category': cat})

    for alias, meta in domain_lexicon_entries().items():
        if alias and meta['skill_category'] in VALID_CATEGORIES:
            pos_skills.setdefault(alias, meta)

    # Remove any positive alias from pure_excluded
    excl_clean = sorted(t for t in set(pure_excluded) if t not in pos_skills and len(t) >= 2)
    payload = {'positive_skills': pos_skills, 'excluded_non_skills': excl_clean}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Lexicon] positive_skills={len(pos_skills)} excluded_non_skills={len(excl_clean)} -> {out_path}')
    return payload


def _dual_agreement_role(title: str, body: str, tax_index) -> str | None:
    """Mine unlabeled full_description jobs only when unambiguous title matches body cues."""
    clean = role_classification.plan_from_clauses(title, lambda: ()).title or normalize(title)
    if not clean:
        return None
    title_matches = role_classification.matching_roles(clean, index=tax_index)
    candidate_role = next(iter(title_matches)) if len(title_matches) == 1 else None
    if candidate_role is None:
        for tail_role, rx in TAIL_TITLE_PATTERNS:
            if rx.search(clean) and not ('ui' in clean.lower() and 'ux' in clean.lower()):
                candidate_role = tail_role
                break
    if candidate_role is None:
        return None

    clauses = role_classification.responsibility_clauses(body)
    body_matches = role_classification.matching_roles(' '.join(clauses or (body[:1500],)), index=tax_index)
    if candidate_role in body_matches:
        return candidate_role
    lex = role_classification.lexical_scores(clean, clauses[:8], index=tax_index)
    if lex:
        top_role = max(lex.items(), key=lambda kv: kv[1])[0]
        if top_role == candidate_role and lex[top_role] >= 1.5:
            return candidate_role
    return None


def export_roles(client: bigquery.Client, r_suffix: str) -> Path:
    """Export pure full_description role jobs + dual-agreement mined unlabeled full_description jobs."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / 'roles_stratified.jsonl'
    tax_index = role_classification.taxonomy()

    with TAXONOMY_CSV.open(encoding='utf-8') as f:
        tax_rows = list(csv.DictReader(f))
    role_meta: dict[str, dict] = {}
    aliases_by_role: dict[str, list[str]] = defaultdict(list)
    for row in tax_rows:
        rid = row['role_id']
        role_meta[rid] = {
            'role_family': row['role_family'],
            'role_family_label': row['role_family_label'],
            'role_label': row['role_label'],
        }
        aliases_by_role[rid].append(row['title_alias'])

    # 1. Pull ALL existing full_description role_id != 'unknown' rows (title_rule + decisions)
    sql_known = f"""
    SELECT
      r.job_id,
      j.source,
      j.title,
      LEFT(j.body, 3200) AS body,
      r.role_id,
      r.role_family,
      r.role_classification_source
    FROM `{PROJECT}.x_mart_labor_dev.job_role_classifications__{r_suffix}` r
    JOIN `{PROJECT}.x_serving_dev.v_jobs_current` j USING (job_id)
    WHERE j.body_kind = 'full_description'
      AND LENGTH(COALESCE(j.body, '')) BETWEEN 120 AND 5000
      AND r.role_id != 'unknown'
      AND r.role_classification_source IN ('title_rule', 'decisions')
      AND LENGTH(TRIM(COALESCE(j.title, ''))) > 0
    """
    known_rows = [dict(r) for r in client.query(sql_known).result()]
    by_role: dict[str, list[dict]] = defaultdict(list)
    seen_ids = set()
    for r in known_rows:
        by_role[r['role_id']].append(r)
        seen_ids.add(r['job_id'])

    # 2. Mine large unknown full_description pool (`156k` jobs) via SQL prefilter + Dual-Agreement check
    roles_needing_data = {rid for rid in role_meta if len(by_role[rid]) < 260}
    print(f'[Roles] Initial full_desc known={len(known_rows)}, roles needing <260 mining={len(roles_needing_data)}')

    sql_mine = f"""
    WITH cands AS (
      SELECT
        j.job_id, j.source, j.title, LEFT(j.body, 3200) AS body
      FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
      LEFT JOIN `{PROJECT}.x_mart_labor_dev.job_role_classifications__{r_suffix}` r USING (job_id)
      WHERE j.body_kind = 'full_description'
        AND LENGTH(COALESCE(j.body, '')) BETWEEN 150 AND 5000
        AND COALESCE(r.role_id, 'unknown') = 'unknown'
        AND LENGTH(TRIM(COALESCE(j.title, ''))) BETWEEN 2 AND 100
      ORDER BY FARM_FINGERPRINT(j.job_id)
      LIMIT 45000
    )
    SELECT * FROM cands
    """
    mined_cnt = 0
    for row in client.query(sql_mine).result():
        jid = row['job_id']
        if jid in seen_ids:
            continue
        rid = _dual_agreement_role(row['title'], row['body'], tax_index)
        if rid is not None and rid in roles_needing_data and len(by_role[rid]) < 320:
            by_role[rid].append({
                'job_id': jid,
                'source': row['source'],
                'title': row['title'],
                'body': row['body'],
                'role_id': rid,
                'role_family': role_meta[rid]['role_family'],
                'role_classification_source': 'dual_agreement',
            })
            seen_ids.add(jid)
            mined_cnt += 1

    # Also specifically query tail rare titles across the entire 156k unknown pool so starved roles get filled
    sql_tail = f"""
    SELECT j.job_id, j.source, j.title, LEFT(j.body, 3200) AS body
    FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
    LEFT JOIN `{PROJECT}.x_mart_labor_dev.job_role_classifications__{r_suffix}` r USING (job_id)
    WHERE j.body_kind = 'full_description'
      AND LENGTH(COALESCE(j.body, '')) BETWEEN 120 AND 5000
      AND COALESCE(r.role_id, 'unknown') = 'unknown'
      AND REGEXP_CONTAINS(
        LOWER(j.title),
        r'教務|課務|助教|飯店櫃檯|櫃檯接待|front desk|導入顧問|erp顧問|sap顧問|dba|資料庫管理|database administrator|ai研究|ai researcher|ux設計|ux designer|ui設計|ui designer|嵌入式|embedded|ic設計|asic|生管|物控|供應鏈規劃|客戶成功|customer success|資料科學|data scientist|機器學習|ml engineer|devops|sre|資安|security engineer|雲端工程師|cloud engineer'
      )
    """
    tail_mined = 0
    for row in client.query(sql_tail).result():
        jid = row['job_id']
        if jid in seen_ids:
            continue
        title = row['title']
        clean = role_classification.plan_from_clauses(title, lambda: ()).title or normalize(title)
        rid = _dual_agreement_role(title, row['body'], tax_index)
        if rid is None:
            for tail_role, rx in TAIL_TITLE_PATTERNS:
                if rx.search(clean) and not ('ui' in clean.lower() and 'ux' in clean.lower()):
                    rid = tail_role
                    break
        if rid is not None and len(by_role[rid]) < 320:
            by_role[rid].append({
                'job_id': jid,
                'source': row['source'],
                'title': title,
                'body': row['body'],
                'role_id': rid,
                'role_family': role_meta[rid]['role_family'],
                'role_classification_source': 'tail_mined',
            })
            seen_ids.add(jid)
            tail_mined += 1

    # Also mine ~850 pure real Out-of-Taxonomy (`unknown`) full_description jobs
    sql_oot = f"""
    SELECT j.job_id, j.source, j.title, LEFT(j.body, 3200) AS body
    FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
    LEFT JOIN `{PROJECT}.x_mart_labor_dev.job_role_classifications__{r_suffix}` r USING (job_id)
    WHERE j.body_kind = 'full_description'
      AND LENGTH(COALESCE(j.body, '')) BETWEEN 120 AND 5000
      AND COALESCE(r.role_id, 'unknown') = 'unknown'
      AND LENGTH(TRIM(COALESCE(j.title, ''))) BETWEEN 2 AND 80
      AND REGEXP_CONTAINS(
        LOWER(j.title),
        r'保全員|機動保全|社區保全|警衛|清潔員|清潔人員|家事服務|洗碗|大貨車司機|聯結車司機|小客車司機|計程車|外送員|宅配司機|美甲師|美睫師|美髮|髮型師|美容師|芳療師|按摩師|寵物美容|水電師傅|水電技師|水電學徒|木工|泥作|油漆|鐵工|裝潢學徒|救生員|健身教練|游泳教練|瑜珈老師|舞蹈老師|派報|舉牌|神秘客|禮儀師|居服員|照服員'
      )
      AND NOT REGEXP_CONTAINS(
        LOWER(j.title),
        r'工程師|設計師|專員|經理|分析師|顧問|助理|主管|主任|護理|藥師|醫師|廚師|會計|出納|人事|人資|採購|業務|行銷|客服|門市|店員|倉管|作業員|技術員|研究員|教務|助教|飯店|櫃檯|櫃台|房務|engineer|designer|manager|analyst|consultant|assistant|director|nurse|pharmacist|cook|chef|accountant'
      )
    ORDER BY FARM_FINGERPRINT(j.job_id)
    LIMIT 1200
    """
    oot_rows: list[dict] = []
    for row in client.query(sql_oot).result():
        jid = row['job_id']
        if jid in seen_ids:
            continue
        clean_t = role_classification.plan_from_clauses(row['title'], lambda: ()).title or normalize(row['title'])
        if role_classification.matching_roles(clean_t, index=tax_index):
            continue
        seen_ids.add(jid)
        oot_rows.append({
            'job_id': jid,
            'source': row['source'],
            'title': row['title'],
            'body': row['body'],
            'role_id': 'unknown',
            'role_family': 'unknown',
            'role_classification_source': 'oot_mined',
        })
        if len(oot_rows) >= 900:
            break

    print(f'[Roles] Mined general dual_agreement={mined_cnt}, tail_mined={tail_mined}, oot_mined={len(oot_rows)}')

    # Cap each role_id at 260 diverse real rows (keeping all decisions rows) and split 80/10/10 per role_id
    rng = random.Random(42)
    final_rows: list[dict] = []
    real_counts = Counter()

    def _assign_splits(items_list: list[dict]) -> list[str]:
        n = len(items_list)
        if n == 0:
            return []
        if n == 1:
            return ['train']
        if n == 2:
            return ['train', 'test']
        if n <= 5:
            return ['test', 'val'] + ['train'] * (n - 2)
        n_test = max(1, round(0.10 * n))
        n_val = max(1, round(0.10 * n))
        return ['test'] * n_test + ['val'] * n_val + ['train'] * (n - n_test - n_val)

    for rid in sorted(role_meta):
        items = by_role.get(rid, [])
        dec = [x for x in items if x['role_classification_source'] == 'decisions']
        rest = sorted([x for x in items if x['role_classification_source'] != 'decisions'], key=lambda x: x['job_id'])
        rng.shuffle(rest)
        selected = dec + rest[:max(0, 260 - len(dec))]
        rng.shuffle(selected)

        for item, sp in zip(selected, _assign_splits(selected)):
            item['split'] = sp
            item['is_synthetic'] = False
            final_rows.append(item)
            real_counts[rid] += 1

    rng.shuffle(oot_rows)
    for item, sp in zip(oot_rows, _assign_splits(oot_rows)):
        item['split'] = sp
        item['is_synthetic'] = False
        final_rows.append(item)

    synth_count = 0
    for rid, meta in sorted(role_meta.items()):
        if real_counts[rid] < 10:
            for alias in sorted(set(aliases_by_role[rid])):
                final_rows.append({
                    'job_id': f'synth_{rid}_{hashlib.md5(alias.encode()).hexdigest()[:8]}',
                    'source': 'taxonomy',
                    'title': alias,
                    'body': f'工作內容：負責{meta["role_label"]}（{alias}）相關核心業務執行與維運。\n條件要求：具備{meta["role_family_label"]}相關專業經驗。',
                    'role_id': rid,
                    'role_family': meta['role_family'],
                    'role_classification_source': 'taxonomy_anchor',
                    'split': 'train',
                    'is_synthetic': True,
                })
                synth_count += 1

    with out_path.open('w', encoding='utf-8') as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    rarest = sorted((real_counts[rid], rid) for rid in role_meta)[:10]
    print(f'[Roles] Final taxonomy_real={sum(real_counts.values())} oot={len(oot_rows)} synth={synth_count} total={len(final_rows)} '
          f'unique_roles={len({r["role_id"] for r in final_rows})} | rarest_10_real={rarest}')
    return out_path


def export_bodies(client: bigquery.Client, r_suffix: str, lexicon: dict) -> Path:
    """Export 12,000 domain-balanced full_description bodies with atomic skills + zero-skill negatives."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / 'bodies_stratified.jsonl'
    excluded_set = set(lexicon['excluded_non_skills'])
    pos_lex = lexicon['positive_skills']

    sql_pos = f"""
    WITH clean_skills AS (
      SELECT
        body_hash,
        ARRAY_AGG(STRUCT(raw_term AS term, skill_category, assertion) ORDER BY raw_term) AS skills,
        COUNTIF(skill_category = 'hardware') AS hw_hits,
        COUNTIF(skill_category IN ('cloud', 'devops', 'framework', 'database', 'security', 'design', 'data')) AS tech_hits,
        COUNTIF(skill_category IN ('business', 'office', 'soft_skill', 'language')) AS gen_hits
      FROM (
        SELECT DISTINCT body_hash, raw_term, skill_category, assertion
        FROM `{PROJECT}.x_mart_labor_dev.llm_job_skills__{r_suffix}`
        WHERE mapping_status != 'context_excluded'
          AND confidence = 'high'
          AND assertion IN ('required', 'preferred', 'mentioned')
          AND LENGTH(TRIM(COALESCE(raw_term, ''))) BETWEEN 1 AND 42
          AND ARRAY_LENGTH(SPLIT(TRIM(raw_term), ' ')) <= 5
          AND NOT REGEXP_CONTAINS(
            LOWER(TRIM(raw_term)),
            r'^(?:plan and|communicate with|sustain and|identifying|committed to|master |be responsible|good understanding|assist in|collaborate with|deliver |ensure |manage and|participate in)\\b'
          )
      )
      GROUP BY body_hash
    ),
    bodies AS (
      SELECT
        TO_HEX(SHA256(body)) AS body_hash,
        ANY_VALUE(source) AS source,
        ANY_VALUE(COALESCE(title, '')) AS title,
        ANY_VALUE(company_name) AS company_name,
        ANY_VALUE(body) AS body
      FROM `{PROJECT}.x_serving_dev.v_jobs_current`
      WHERE body_kind = 'full_description' AND LENGTH(body) BETWEEN 80 AND 4500
      GROUP BY body_hash
    ),
    joined AS (
      SELECT
        b.body_hash, b.source, b.title, b.company_name, b.body, c.skills,
        CASE
          WHEN c.hw_hits > 0 THEN 'hw'
          WHEN c.tech_hits = 0 AND c.gen_hits > 0 THEN 'nontech'
          ELSE 'tech'
        END AS bucket
      FROM bodies b
      JOIN clean_skills c USING (body_hash)
    ),
    ranked AS (
      SELECT *, ROW_NUMBER() OVER (PARTITION BY bucket ORDER BY FARM_FINGERPRINT(body_hash)) AS rn
      FROM joined
    )
    SELECT body_hash, source, title, company_name, body, skills
    FROM ranked
    WHERE (bucket = 'hw' AND rn <= 2500)
       OR (bucket = 'nontech' AND rn <= 3000)
       OR (bucket = 'tech' AND rn <= 5000)
    """
    pos_rows = [dict(r) for r in client.query(sql_pos).result()]

    sql_neg = f"""
    WITH neg_keys AS (
      SELECT input_key AS body_hash
      FROM `{PROJECT}.x_core_reference_dev.cleaning_approved__{r_suffix}`
      WHERE task = 'body'
        AND COALESCE(ARRAY_LENGTH(JSON_QUERY_ARRAY(result_json, '$.skills')), 0) = 0
    ),
    bodies AS (
      SELECT
        TO_HEX(SHA256(body)) AS body_hash,
        ANY_VALUE(source) AS source,
        ANY_VALUE(COALESCE(title, '')) AS title,
        ANY_VALUE(company_name) AS company_name,
        ANY_VALUE(body) AS body
      FROM `{PROJECT}.x_serving_dev.v_jobs_current`
      WHERE body_kind = 'full_description' AND LENGTH(body) BETWEEN 80 AND 4500
      GROUP BY body_hash
    )
    SELECT b.body_hash, b.source, b.title, b.company_name, b.body
    FROM bodies b
    JOIN neg_keys n USING (body_hash)
    ORDER BY FARM_FINGERPRINT(b.body_hash)
    LIMIT 1500
    """
    neg_rows = [dict(r) for r in client.query(sql_neg).result()]

    seen_hashes = set()
    final_rows = []
    cat_c = Counter()

    for r in pos_rows + [{**x, 'skills': []} for x in neg_rows]:
        bh = r['body_hash']
        if bh in seen_hashes:
            continue
        seen_hashes.add(bh)

        clean_skills = []
        seen_t = set()
        for s in (r.get('skills') or []):
            t = (s.get('term') or '').strip()
            tl = normalize(t)
            if not t or tl in excluded_set:
                continue
            asrt = s.get('assertion') or 'mentioned'
            cat = s.get('skill_category') or 'other'
            if cat not in VALID_CATEGORIES:
                cat = pos_lex.get(tl, {}).get('skill_category', 'other')
            if (tl, asrt) not in seen_t:
                seen_t.add((tl, asrt))
                clean_skills.append({'term': t, 'skill_category': cat, 'assertion': asrt})

        # Reconcile deterministic body_rules + precision domain_rules matches within body segments
        plan = body_rules.plan(r['body'], company_name=r.get('company_name'))
        chunks = build_condensed_chunks(r['title'], r['body'], r.get('company_name'), max_body_chars=3400, chunk_char_limit=500, max_chunks=6)
        all_segs = [seg for ch in chunks for seg in ch['segments']]
        domain_hits = extract_domain_skills(r['body'], all_segs, company_name=r.get('company_name')) if r.get('skills') else []
        for ks in list(plan['known']) + domain_hits:
            if ks.get('assertion') == 'negated':
                continue
            t = ks['term'].strip()
            tl = normalize(t)
            asrt = ks.get('assertion') or 'mentioned'
            if not t or tl in excluded_set or (tl, asrt) in seen_t:
                continue
            cat = ks.get('skill_category') or pos_lex.get(tl, {}).get('skill_category', 'other')
            if cat not in VALID_CATEGORIES:
                cat = 'other'
            seen_t.add((tl, asrt))
            clean_skills.append({'term': t, 'skill_category': cat, 'assertion': asrt})

        for s in clean_skills:
            cat_c[s['skill_category']] += 1
        final_rows.append({
            'body_hash': bh,
            'source': r['source'],
            'title': r['title'],
            'company_name': r.get('company_name') or '',
            'body': r['body'],
            'skills': clean_skills,
            'split': _split_md5(bh),
        })

    with out_path.open('w', encoding='utf-8') as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    split_c = Counter(r['split'] for r in final_rows)
    print(f'[Bodies] total={len(final_rows)} splits={dict(split_c)} total_skills={sum(cat_c.values())} categories={dict(cat_c)}')
    return out_path


def main():
    client = bigquery.Client(project=PROJECT, location='asia-east1')
    latest_cd = _latest_suffix(client, 'x_core_reference_dev', 'cleaning_decisions__')
    r_suffix = latest_cd.split('__', 1)[1]
    print('Using snapshot suffix:', r_suffix)
    lexicon = export_lexicon(client, r_suffix)
    if not (DATA_DIR / 'roles_stratified.jsonl').exists() or (DATA_DIR / 'roles_stratified.jsonl').stat().st_size < 1_000_000:
        export_roles(client, r_suffix)
    export_bodies(client, r_suffix, lexicon)


if __name__ == '__main__':
    main()
