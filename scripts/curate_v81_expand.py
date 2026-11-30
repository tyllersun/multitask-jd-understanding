"""V8.1 High-ROI Training Data Expansion ($0 Recovery + Bounded Gemini Distillation):
- Stage A ($0):
  1. Recover already-paid Stage-4 `gemini-decision-1` job-role-v4 decisions from BigQuery
     (`x_core_reference_dev.cleaning_decisions__*`) joined with full job text.
  2. Mine bottom tail L2 roles (< 240 rows) from BigQuery `jobs_current__*` via V4 title rules.
- Stage B (cap <= $1.50, gemini-decision-1):
  Targeted labeling for remaining tail roles + diverse genuine job-role-v4 OOT samples.
- Stage C (cap <= $5.50, gemini-3.5-flash-lite with compact JSON output):
  Targeted Chinese 104 + low-recall domain skill augmentation:
  healthcare_clinical, finance_legal, construction_mep, business/hardware non-tech,
  plus cross-platform balance (yourator, taiwanjobs, linkedin).

All stages are resumable and strictly budget-capped in data/v8_gemini_cost_ledger.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from xdata_pipeline.cleaning import body_rules, decisions, role_classification
from xdata_pipeline.cleaning.contracts import NEGATION, normalize

from condenser import _EXTRA_NEGATION_RE
from curate_v8_data import (
    CostLedger,
    FLASH_LITE_MODEL,
    PROJECT,
    V4_ROLES_CURATED_PATH,
    ZH_104_SKILLS_PATH,
    _latest_bq_table,
    call_decisions_api,
    call_flash_lite_json,
    fetch_api_key,
)
from train_mac import DATA_DIR, load_jsonl
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8, write_v4_draft_files

V81_ROLES_PATH = DATA_DIR / 'v81_roles_expanded.jsonl'
V81_SKILLS_PATH = DATA_DIR / 'v81_skills_expanded.jsonl'

STAGE_B_NAME = 'v81_stageB_oot_tail_decisions'
STAGE_C_NAME = 'v81_stageC_targeted_skills'

_ASSERT_MAP = {
    'r': 'required',
    'req': 'required',
    'required': 'required',
    'p': 'preferred',
    'pref': 'preferred',
    'preferred': 'preferred',
    'm': 'mentioned',
    'ment': 'mentioned',
    'mentioned': 'mentioned',
}


def _norm_company(name: str | None) -> str:
    s = normalize(name or '')
    if not s:
        return ''
    return re.sub(r'(股份有限公司|有限公司|企業社|工作室|科技|co\.?,?\s*ltd\.?|inc\.?|corp\.?)$', '', s).strip()


def _load_existing_role_state() -> tuple[set[str], Counter, Counter]:
    seen_ids: set[str] = set()
    role_counts: Counter = Counter()
    co_role_counts: Counter = Counter()
    for p in (DATA_DIR / 'roles_stratified_v6.jsonl', V4_ROLES_CURATED_PATH, V81_ROLES_PATH):
        if not p.exists():
            continue
        for r in load_jsonl(p):
            jid = str(r.get('job_id') or '')
            if jid:
                seen_ids.add(jid)
            rid = r.get('role_id') or 'unknown'
            role_counts[rid] += 1
            co = _norm_company(r.get('company_name'))
            if co:
                co_role_counts[(co, rid)] += 1
    return seen_ids, role_counts, co_role_counts


def _plan_tail_worker(args_tuple):
    chunk_rows, v4_data, tail_roles_set = args_tuple
    v4_idx = role_classification.build_taxonomy(v4_data)
    orig_fn = role_classification.taxonomy
    role_classification.taxonomy = lambda: v4_idx
    mined = []
    yellow_tail = []
    yellow_oot = []
    try:
        for r in chunk_rows:
            plan = role_classification.plan(r['title'], r['body'])
            if plan.role in tail_roles_set:
                mined.append((r, plan.role, v4_idx.families[plan.role]))
            elif plan.role is None and plan.evidence:
                opts = set(plan.options or ())
                if opts & tail_roles_set:
                    yellow_tail.append((r, plan))
                else:
                    yellow_oot.append((r, plan))
    finally:
        role_classification.taxonomy = orig_fn
    return mined, yellow_tail, yellow_oot


# ==============================================================================
# STAGE A ($0): Recover paid Stage-4 BQ Decisions + Mine Tail V4 Title Rules
# ==============================================================================
def run_stage_a_free_recovery(tail_target: int = 260, max_per_co_role: int = 4):
    print('\n[Stage A $0] Recovering paid Stage-4 Decisions + mining tail V4 title_rule samples...', flush=True)
    v4_json_path, _ = write_v4_draft_files(DATA_DIR)
    v4_data = json.loads(v4_json_path.read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)

    seen_ids, role_counts, co_role_counts = _load_existing_role_state()
    print(f'  Existing pool: {len(seen_ids)} job_ids across {len(role_counts)} roles', flush=True)

    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    t_dec = _latest_bq_table(client, 'x_core_reference_dev', 'cleaning_decisions__')
    print(f'  BQ tables: {t_jobs}, {t_dec}', flush=True)

    # A1: Recover paid gemini-decision-1 job-role-v4 rows from cleaning_decisions__*
    sql_dec = f"""
    SELECT
      j.job_id, j.source, j.title, j.company_name, j.body,
      JSON_VALUE(d.result_json, '$.role_id') AS role_id,
      SAFE_CAST(JSON_VALUE(d.result_json, '$.confidence') AS FLOAT64) AS conf,
      d.prompt_version
    FROM `{PROJECT}.x_core_reference_dev.{t_dec}` d
    JOIN `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
      ON d.input_key = j.job_id
    WHERE d.task = 'job_role'
      AND d.model = 'gemini-decision-1'
      AND j.body_kind = 'full_description'
      AND LENGTH(j.body) >= 60
    QUALIFY ROW_NUMBER() OVER (PARTITION BY j.job_id ORDER BY SAFE_CAST(JSON_VALUE(d.result_json, '$.confidence') AS FLOAT64) DESC) = 1
    """
    a1_added = Counter()
    a1_rows = []
    for row in client.query(sql_dec).result():
        jid = str(row['job_id'])
        if jid in seen_ids:
            continue
        rid = str(row['role_id'] or '')
        conf = float(row['conf'] or 0.0)
        if rid not in v4_idx.families or conf < 0.85:
            continue
        co = _norm_company(row['company_name'])
        if co and co_role_counts[(co, rid)] >= max_per_co_role:
            continue
        if role_counts[rid] >= 950:
            continue
        seen_ids.add(jid)
        role_counts[rid] += 1
        if co:
            co_role_counts[(co, rid)] += 1
        a1_added[rid] += 1
        a1_rows.append({
            'job_id': jid,
            'source': row['source'] or 'unknown',
            'title': row['title'] or '',
            'company_name': row['company_name'] or '',
            'body': row['body'] or '',
            'role_id': rid,
            'role_family': v4_idx.families[rid],
            'role_classification_source': 'v81_recovered_stage4_decisions',
            'teacher_confidence': round(conf, 4),
            'is_synthetic': False,
        })
    print(f'  [A1] Recovered {len(a1_rows)} paid Stage-4 gemini-decision-1 rows across {len(a1_added)} roles', flush=True)

    # A2: Identify tail roles still < tail_target and mine from full 820k BQ jobs_current__* ($0)
    tail_roles = sorted([rid for rid in v4_idx.families if role_counts[rid] < tail_target], key=lambda r: role_counts[r])
    print(f'  [A2] Tail roles (< {tail_target} rows): {len(tail_roles)} -> {[(r, role_counts[r]) for r in tail_roles[:15]]}', flush=True)

    a2_rows = []
    if tail_roles:
        tail_set = set(tail_roles)
        # Broad sample across all platforms (prioritize Cake/LinkedIn/Yourator + 104 for tech/design/finance/social tail roles)
        sql_mine = f"""
        WITH ranked AS (
          SELECT
            j.job_id, j.source, j.title, j.company_name, j.body,
            ROW_NUMBER() OVER (PARTITION BY TO_HEX(SHA256(j.body)) ORDER BY j.job_id) AS bh_rn,
            ROW_NUMBER() OVER (PARTITION BY LOWER(TRIM(COALESCE(j.company_name, ''))) ORDER BY FARM_FINGERPRINT(j.job_id)) AS co_rn
          FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
          WHERE j.body_kind = 'full_description'
            AND LENGTH(j.body) >= 80
            AND LENGTH(TRIM(COALESCE(j.title, ''))) >= 2
        )
        SELECT job_id, source, title, company_name, body
        FROM ranked
        WHERE bh_rn = 1 AND co_rn <= 12
        ORDER BY CASE WHEN source IN ('cake', 'linkedin', 'yourator') THEN 0 ELSE 1 END, FARM_FINGERPRINT(job_id)
        LIMIT 120000
        """
        pool_rows = [dict(r) for r in client.query(sql_mine).result() if str(r['job_id']) not in seen_ids]
        print(f'  [A2] Loaded {len(pool_rows)} distinct BQ jobs for 8-core V4 tail title_rule mining', flush=True)
        chunk_size = max(500, len(pool_rows) // 24)
        chunks = [(pool_rows[i: i + chunk_size], v4_data, tail_set) for i in range(0, len(pool_rows), chunk_size)]
        a2_added = Counter()
        with ProcessPoolExecutor(max_workers=8) as pool:
            for mined_c, _, _ in pool.map(_plan_tail_worker, chunks):
                for r, rid, fam in mined_c:
                    jid = str(r['job_id'])
                    if jid in seen_ids or role_counts[rid] >= tail_target:
                        continue
                    co = _norm_company(r.get('company_name'))
                    if co and co_role_counts[(co, rid)] >= max_per_co_role:
                        continue
                    seen_ids.add(jid)
                    role_counts[rid] += 1
                    if co:
                        co_role_counts[(co, rid)] += 1
                    a2_added[rid] += 1
                    a2_rows.append({
                        'job_id': jid,
                        'source': r['source'] or 'unknown',
                        'title': r['title'] or '',
                        'company_name': r.get('company_name') or '',
                        'body': r['body'] or '',
                        'role_id': rid,
                        'role_family': fam,
                        'role_classification_source': 'v81_tail_title_rule_mined',
                        'teacher_confidence': 1.0,
                        'is_synthetic': False,
                    })
        print(f'  [A2] Mined {len(a2_rows)} $0 tail title_rule rows across {len(a2_added)} roles', flush=True)
        for rid, cnt in a2_added.most_common(15):
            print(f'    {rid:34s}: +{cnt:3d} (now {role_counts[rid]})', flush=True)

    with V81_ROLES_PATH.open('a', encoding='utf-8') as fout:
        for rec in a1_rows + a2_rows:
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(f'[Stage A DONE] Appended {len(a1_rows) + len(a2_rows)} $0 role rows -> {V81_ROLES_PATH.name}', flush=True)


# ==============================================================================
# STAGE B (<= $1.50): Targeted Gemini Decisions for OOT + Remaining Tail Roles
# ==============================================================================
def run_stage_b_oot_and_tail_decisions(
    api_key: str,
    ledger: CostLedger,
    *,
    max_requests: int = 16000,
    stage_budget_usd: float = 1.50,
    tail_target: int = 240,
):
    already_usd = ledger.stage_usd(STAGE_B_NAME)
    if already_usd >= stage_budget_usd:
        print(f'\n[Stage B] Already spent ${already_usd:.4f} >= cap ${stage_budget_usd:.2f}, skipping.', flush=True)
        return
    print(f'\n[Stage B] Targeted OOT + Tail Role Decisions (max_req={max_requests}, cap=${stage_budget_usd:.2f}, spent=${already_usd:.4f})...', flush=True)

    v4_json_path, _ = write_v4_draft_files(DATA_DIR)
    v4_data = json.loads(v4_json_path.read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)

    seen_ids, role_counts, co_role_counts = _load_existing_role_state()
    tail_set = {rid for rid in v4_idx.families if role_counts[rid] < tail_target}
    print(f'  Current OOT (unknown) count={role_counts["unknown"]}, remaining tail roles (<{tail_target}): {len(tail_set)}', flush=True)

    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    t_rc = _latest_bq_table(client, 'x_mart_labor_dev', 'job_role_classifications__')

    # Fetch fresh distinct unknown jobs (non-target / ambiguous 104 + cross-platform)
    sql = f"""
    WITH ranked AS (
      SELECT
        j.job_id, j.source, j.title, j.company_name, j.body,
        ROW_NUMBER() OVER (PARTITION BY TO_HEX(SHA256(j.body)) ORDER BY j.job_id) AS bh_rn,
        ROW_NUMBER() OVER (PARTITION BY LOWER(TRIM(COALESCE(j.company_name, ''))) ORDER BY FARM_FINGERPRINT(j.job_id)) AS co_rn
      FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
      JOIN `{PROJECT}.x_mart_labor_dev.{t_rc}` r USING (job_id)
      WHERE j.body_kind = 'full_description'
        AND r.role_id = 'unknown'
        AND LENGTH(j.body) BETWEEN 100 AND 4500
        AND LENGTH(TRIM(COALESCE(j.title, ''))) >= 2
    )
    SELECT job_id, source, title, company_name, body
    FROM ranked
    WHERE bh_rn = 1 AND co_rn <= 3
    ORDER BY FARM_FINGERPRINT(CONCAT('v81b_', job_id))
    LIMIT 45000
    """
    rows = [dict(r) for r in client.query(sql).result() if str(r['job_id']) not in seen_ids]
    print(f'  Fetched {len(rows)} fresh unknown jobs for 8-core planning', flush=True)

    chunk_size = max(400, len(rows) // 24)
    chunks = [(rows[i: i + chunk_size], v4_data, tail_set) for i in range(0, len(rows), chunk_size)]
    yellow_tail: list[tuple[dict, role_classification.RolePlan]] = []
    yellow_oot: list[tuple[dict, role_classification.RolePlan]] = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for _, yt, yo in pool.map(_plan_tail_worker, chunks):
            yellow_tail.extend(yt)
            yellow_oot.extend(yo)

    rng = random.Random(2029)
    rng.shuffle(yellow_tail)
    rng.shuffle(yellow_oot)
    # 45% tail-role candidates, 55% general/OOT-likely ambiguous jobs
    n_tail = min(len(yellow_tail), int(max_requests * 0.45))
    n_oot = min(len(yellow_oot), max_requests - n_tail)
    selected = yellow_tail[:n_tail] + yellow_oot[:n_oot]
    print(f'  Selected {len(selected)} scopes for gemini-decision-1 (tail_cands={n_tail}, oot_general_cands={n_oot})', flush=True)

    def _v4_role_request(plan: role_classification.RolePlan):
        text = plan.title
        if plan.evidence:
            text = 'Title: ' + text + '\nDuties: ' + '\n'.join(plan.evidence)
        options = {
            role: role_classification.ROLE_CRITERIA.get(role) or v4_idx.criteria.get(role, role.replace('_', ' '))
            for role in plan.options if role not in role_classification.FALLBACK_OPTIONS
        }
        options.update(role_classification.FALLBACK_OPTIONS)
        return text, {'role': {'type': 'choice', 'instructions': role_classification.ROLE_INSTRUCTIONS, 'criteria': options}}

    stop_flag = threading.Event()
    write_lock = threading.Lock()
    stats = Counter()
    t0 = time.time()

    def _run_one(item):
        if stop_flag.is_set():
            return None
        r, plan = item
        text, questions = _v4_role_request(plan)
        resp, in_tok = call_decisions_api(text, questions, api_key)
        if in_tok > 0:
            ledger.record(STAGE_B_NAME, decisions.MODEL, in_tok, 0)
            if ledger.stage_usd(STAGE_B_NAME) >= stage_budget_usd:
                stop_flag.set()
        if not isinstance(resp, dict):
            return None
        ans = (resp.get('answers') or {}).get('role') or {}
        choice = ans.get('choice')
        conf = float(ans.get('confidence') or 0.0)
        if not choice or conf < 0.85:
            return None
        if choice in ('other', 'unknown'):
            rid, fam = 'unknown', 'unknown'
            src_tag = 'v81_decisions_oot_gold90' if conf >= 0.90 else 'v81_decisions_oot_silver85'
        elif choice in v4_idx.families:
            rid, fam = choice, v4_idx.families[choice]
            src_tag = 'v81_decisions_pos_gold90' if conf >= 0.90 else 'v81_decisions_pos_silver85'
        else:
            return None
        return {
            'job_id': str(r['job_id']),
            'source': r['source'] or 'unknown',
            'title': r['title'] or '',
            'company_name': r.get('company_name') or '',
            'body': r['body'] or '',
            'role_id': rid,
            'role_family': fam,
            'role_classification_source': src_tag,
            'teacher_confidence': round(conf, 4),
            'is_synthetic': False,
        }

    with V81_ROLES_PATH.open('a', encoding='utf-8') as fout:
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_run_one, it) for it in selected]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with write_lock:
                    if rec is not None:
                        rid = rec['role_id']
                        co = _norm_company(rec['company_name'])
                        # Keep OOT up to 3,500 and any positive role up to 950 (per company cap 4)
                        cap_r = 3500 if rid == 'unknown' else 950
                        if role_counts[rid] < cap_r and (not co or co_role_counts[(co, rid)] < 4):
                            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                            role_counts[rid] += 1
                            if co:
                                co_role_counts[(co, rid)] += 1
                            stats['admitted'] += 1
                            stats['oot' if rid == 'unknown' else ('tail' if rid in tail_set else 'other_pos')] += 1
                        else:
                            stats['capped'] += 1
                    else:
                        stats['lowconf'] += 1
                    if i % 500 == 0 or i == len(selected) or stop_flag.is_set():
                        fout.flush()
                        print(
                            f'  [Stage B] {i}/{len(selected)} ({time.time() - t0:.1f}s) | admitted={stats["admitted"]} '
                            f'(oot={stats["oot"]}, tail={stats["tail"]}, other={stats["other_pos"]}) | '
                            f'stage_usd=${ledger.stage_usd(STAGE_B_NAME):.4f} | total_usd=${ledger.total_usd():.4f}',
                            flush=True,
                        )
                if stop_flag.is_set():
                    break
    print(f'[Stage B DONE] {dict(stats)} (oot_now={role_counts["unknown"]}) -> {V81_ROLES_PATH.name}', flush=True)


# ==============================================================================
# STAGE C (<= $5.50): Compact-JSON Targeted Skill Augmentation (zh-104 + weak domains)
# ==============================================================================
def run_stage_c_targeted_skills(
    api_key: str,
    ledger: CostLedger,
    *,
    target_new_docs: int = 9000,
    stage_budget_usd: float = 5.50,
):
    already_usd = ledger.stage_usd(STAGE_C_NAME)
    if already_usd >= stage_budget_usd:
        print(f'\n[Stage C] Already spent ${already_usd:.4f} >= cap ${stage_budget_usd:.2f}, skipping.', flush=True)
        return
    print(f'\n[Stage C] Compact-JSON Targeted Skill Augmentation (target={target_new_docs}, cap=${stage_budget_usd:.2f}, spent=${already_usd:.4f})...', flush=True)

    existing_hashes: set[str] = set()
    for p in (DATA_DIR / 'bodies_stratified.jsonl', ZH_104_SKILLS_PATH, V81_SKILLS_PATH):
        if not p.exists():
            continue
        for r in load_jsonl(p):
            if r.get('body_hash'):
                existing_hashes.add(r['body_hash'])
    already_v81 = sum(1 for _ in V81_SKILLS_PATH.open()) if V81_SKILLS_PATH.exists() else 0
    need = max(0, target_new_docs - already_v81)
    if need == 0:
        print(f'  Already have {already_v81} expanded skill docs, skipping.', flush=True)
        return

    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    t_rc = _latest_bq_table(client, 'x_mart_labor_dev', 'job_role_classifications__')

    # Stratified buckets targeting our exact weak recall slices!
    bucket_specs = [
        (
            'healthcare_clinical',
            int(need * 0.18),
            """j.source = '104' AND REGEXP_CONTAINS(CONCAT(j.title, ' ', j.body),
               r'(護理師|護士|藥師|醫師|牙助|物理治療|職能治療|營養師|醫檢|放射|呼吸治療|臨床|病歷|長照|照服|診所|醫療器材|醫美)')""",
        ),
        (
            'finance_legal',
            int(need * 0.18),
            """j.source = '104' AND REGEXP_CONTAINS(CONCAT(j.title, ' ', j.body),
               r'(會計|財務報表|稅務|稽核|審計|記帳|出納|法務|律師|智財|專利|合規|風控|授信|理專|核保|精算|證券|銀行|IFRS|ERP)')""",
        ),
        (
            'construction_mep',
            int(need * 0.16),
            """j.source = '104' AND REGEXP_CONTAINS(CONCAT(j.title, ' ', j.body),
               r'(機電|水電|空調|冷凍|消防|弱電|土木|建築|營造|工地|室內設計|結構|品管工程師|職安|甲級|乙級|AutoCAD|Revit|BIM|PLC)')""",
        ),
        (
            'zh104_business_hardware',
            int(need * 0.30),
            """j.source = '104' AND ARRAY_LENGTH(REGEXP_EXTRACT_ALL(j.body, r'[\\x{4e00}-\\x{9fff}]')) >= 50""",
        ),
        (
            'cross_platform',
            int(need * 0.18),
            """j.source IN ('yourator', 'taiwanjobs', 'linkedin')""",
        ),
    ]

    candidates: list[dict] = []
    seen_local = set(existing_hashes)
    for bname, quota, cond in bucket_specs:
        if quota <= 0:
            continue
        sql = f"""
        WITH pool AS (
          SELECT
            TO_HEX(SHA256(j.body)) AS body_hash,
            j.source, j.title, j.company_name, j.body,
            COALESCE(r.role_family, 'unknown') AS role_family,
            ROW_NUMBER() OVER (PARTITION BY TO_HEX(SHA256(j.body)) ORDER BY j.job_id) AS bh_rn,
            ROW_NUMBER() OVER (PARTITION BY LOWER(TRIM(COALESCE(j.company_name, ''))) ORDER BY FARM_FINGERPRINT(CONCAT('v81c_', j.job_id))) AS co_rn
          FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
          LEFT JOIN `{PROJECT}.x_mart_labor_dev.{t_rc}` r USING (job_id)
          WHERE j.body_kind = 'full_description'
            AND LENGTH(j.body) BETWEEN 180 AND 4000
            AND ({cond})
        )
        SELECT body_hash, source, title, company_name, body, role_family
        FROM pool
        WHERE bh_rn = 1 AND co_rn <= 3
        ORDER BY co_rn, FARM_FINGERPRINT(CONCAT('v81c_', body_hash))
        LIMIT {int(quota * 1.5) + 300}
        """
        added_b = 0
        for row in client.query(sql).result():
            bh = row['body_hash']
            if bh in seen_local:
                continue
            seen_local.add(bh)
            rec = dict(row)
            rec['_bucket'] = bname
            candidates.append(rec)
            added_b += 1
            if added_b >= quota:
                break
        print(f'  Bucket {bname:26s}: queued {added_b}/{quota} fresh docs', flush=True)

    # Interleave buckets so even if budget stops early, every slice gets proportional coverage!
    by_b = defaultdict(list)
    for c in candidates:
        by_b[c['_bucket']].append(c)
    interleaved: list[dict] = []
    keys = list(by_b.keys())
    idx = 0
    while any(by_b[k] for k in keys):
        k = keys[idx % len(keys)]
        if by_b[k]:
            interleaved.append(by_b[k].pop(0))
        idx += 1
    candidates = interleaved
    print(f'  Total interleaved skill candidates: {len(candidates)}', flush=True)

    cats_str = ','.join(SKILL_CATEGORIES_V8)
    write_lock = threading.Lock()
    stop_flag = threading.Event()
    stats = Counter()
    t0 = time.time()

    def _extract_one(doc: dict):
        if stop_flag.is_set():
            return None
        body = (doc['body'] or '')[:2800]
        title = (doc['title'] or '').strip()
        # Compact array output cuts output tokens ~55% -> ~$0.55/1k docs!
        prompt = (
            '從台灣職缺抽取所有具體技能、工具、證照、語言、臨床/法務/工程專業與軟實力。\n'
            '規則：\n'
            '1. term 必須是內文一字不差的原文字串(exact verbatim substring)。\n'
            '2. 絕不抽福利/薪資/工時/聯絡方式/公司簡介/否定或豁免條件(如無經驗可/不需會)。\n'
            '3. 中英文皆完整抽取。\n'
            f'4. cat必選:[{cats_str}]\n'
            '5. a必選:"r"(必備)/"p"(加分尤佳)/"m"(工作內容提及)\n'
            '6. 精簡JSON回傳:{"s":[["term","cat","a"],...]}\n\n'
            f'職稱:{title}\n內文:\n{body}'
        )
        res, in_tok, out_tok = call_flash_lite_json(prompt, api_key, max_output_tokens=768)
        if in_tok or out_tok:
            ledger.record(STAGE_C_NAME, FLASH_LITE_MODEL, in_tok, out_tok)
            if ledger.stage_usd(STAGE_C_NAME) >= stage_budget_usd:
                stop_flag.set()
        if not isinstance(res, dict):
            return None
        raw_items = res.get('s') if isinstance(res.get('s'), list) else res.get('skills')
        if not isinstance(raw_items, list):
            return None

        clean_skills = []
        seen = set()
        raw_body = doc['body']
        for item in raw_items:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                term, cat, asrt_raw = str(item[0] or '').strip(), str(item[1] or 'other').strip().lower(), str(item[2] or 'm').strip().lower()
            elif isinstance(item, dict):
                term = str(item.get('term') or '').strip()
                cat = str(item.get('skill_category') or item.get('cat') or 'other').strip().lower()
                asrt_raw = str(item.get('assertion') or item.get('a') or 'm').strip().lower()
            else:
                continue
            asrt = _ASSERT_MAP.get(asrt_raw)
            if not term or not (2 <= len(term) <= 60) or cat not in SKILL_CATEGORIES_V8 or not asrt:
                continue
            idx_pos = raw_body.find(term)
            if idx_pos < 0:
                continue
            ctx = raw_body[max(0, idx_pos - 25): min(len(raw_body), idx_pos + len(term) + 25)]
            if NEGATION.search(ctx) or _EXTRA_NEGATION_RE.search(ctx):
                continue
            if body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                continue
            nt = normalize(term)
            if not nt or nt in seen:
                continue
            seen.add(nt)
            clean_skills.append({
                'term': raw_body[idx_pos: idx_pos + len(term)],
                'skill_category': cat,
                'assertion': asrt,
                'evidence_type': f'gemini_v81_{doc["_bucket"]}',
            })
        return {
            'body_hash': doc['body_hash'],
            'source': doc['source'],
            'title': doc['title'],
            'company_name': doc.get('company_name') or '',
            'role_family': doc.get('role_family') or 'unknown',
            'body': raw_body,
            'skills': clean_skills,
            'augmentation_source': f'v81_{doc["_bucket"]}',
        }

    with V81_SKILLS_PATH.open('a', encoding='utf-8') as fout:
        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_extract_one, d) for d in candidates]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with write_lock:
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        stats['ok'] += 1
                        stats['spans'] += len(rec['skills'])
                    else:
                        stats['skip'] += 1
                    if i % 250 == 0 or i == len(candidates) or stop_flag.is_set():
                        fout.flush()
                        print(
                            f'  [Stage C] {i}/{len(candidates)} ({time.time() - t0:.1f}s) | ok={stats["ok"]} spans={stats["spans"]} '
                            f'avg={stats["spans"]/max(1,stats["ok"]):.2f} | stage_usd=${ledger.stage_usd(STAGE_C_NAME):.4f} | total_usd=${ledger.total_usd():.4f}',
                            flush=True,
                        )
                if stop_flag.is_set():
                    break
    print(f'[Stage C DONE] +{stats["ok"]} docs ({stats["spans"]} verbatim spans) -> {V81_SKILLS_PATH.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='V8.1 High-ROI Training Data Expansion')
    parser.add_argument('--stage', choices=['all', 'a', 'b', 'c'], default='all')
    parser.add_argument('--stage-b-budget', type=float, default=1.50)
    parser.add_argument('--stage-b-max-req', type=int, default=16000)
    parser.add_argument('--stage-c-budget', type=float, default=5.50)
    parser.add_argument('--stage-c-docs', type=int, default=9000)
    args = parser.parse_args()

    ledger = CostLedger()
    print(f'[CurateV8.1] Start | existing_ledger_total=${ledger.total_usd():.4f}', flush=True)
    if args.stage in ('all', 'a'):
        run_stage_a_free_recovery()
    api_key = fetch_api_key() if args.stage in ('all', 'b', 'c') else ''
    if args.stage in ('all', 'b'):
        run_stage_b_oot_and_tail_decisions(api_key, ledger, max_requests=args.stage_b_max_req, stage_budget_usd=args.stage_b_budget)
    if args.stage in ('all', 'c'):
        run_stage_c_targeted_skills(api_key, ledger, target_new_docs=args.stage_c_docs, stage_budget_usd=args.stage_c_budget)
    print(f'\n[CurateV8.1] ALL DONE | Ledger:\n{json.dumps(ledger.data, ensure_ascii=False, indent=2)}', flush=True)


if __name__ == '__main__':
    main()
