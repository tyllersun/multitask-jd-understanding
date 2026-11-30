"""Budget-enforced Gemini-assisted V8 Data Curation:
1. Canonical 17-class skill category cleanup (fixes 207 drifted terms + 'other' black hole + language split).
2. Taiwanese Chinese 104 non-tech & underrepresented job skill augmentation (erases 78.8% ASCII/English bias).
3. job-role-v4 (16 L1 / 81 L2) dual-agreement mining ($0) + bounded gemini-decision-1 labeling for new roles & OOT.

Hard USD budget tracking is enforced across every stage and persisted in data/v8_gemini_cost_ledger.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time

import requests
from requests.adapters import HTTPAdapter
from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from xdata_pipeline.cleaning import body_rules, decisions, role_classification
from xdata_pipeline.cleaning.contracts import NEGATION, normalize

from condenser import _EXTRA_NEGATION_RE
from infer import DEFAULT_LEXICON_JSON
from train_mac import DATA_DIR, load_jsonl
from v8_taxonomy_v4 import (
    NATURAL_LANGUAGE_TERMS,
    PROGRAMMING_LANGUAGE_TERMS,
    SKILL_CATEGORIES_V8,
    build_job_role_v4_taxonomy,
    write_v4_draft_files,
)

PROJECT = 'x-data-510511'
FLASH_LITE_MODEL = 'gemini-3.5-flash-lite'
# Official pricing from xdata-pipelines/xdata_pipeline/cleaning/gemini_usage.py
PRICING = {
    'gemini-3.5-flash-lite': {'in': 0.30 / 1_000_000, 'out': 2.50 / 1_000_000},
    'gemini-decision-1': {'in': 0.30 / 1_000_000, 'out': 0.0},
}

LEDGER_PATH = DATA_DIR / 'v8_gemini_cost_ledger.json'
SKILL_CANON_PATH = DATA_DIR / 'v8_skill_canonical_map.json'
ZH_104_SKILLS_PATH = DATA_DIR / 'v8_chinese_104_skills.jsonl'
V4_ROLES_CURATED_PATH = DATA_DIR / 'v8_new_roles_curated.jsonl'
SKILL_ALIASES_CSV = PIPELINES_ROOT / 'dbt/seeds/skill_aliases.csv'

_TLS = threading.local()


def _session() -> requests.Session:
    s = getattr(_TLS, 'sess', None)
    if s is None:
        s = requests.Session()
        ad = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        s.mount('https://', ad)
        _TLS.sess = s
    return s


def fetch_api_key() -> str:
    return subprocess.check_output(
        ['gcloud', 'secrets', 'versions', 'access', '1', '--secret=xdata-web-admin-gemini-api-key', f'--project={PROJECT}'],
        text=True,
    ).strip()


class CostLedger:
    def __init__(self, path: Path = LEDGER_PATH):
        self.path = path
        self.lock = threading.Lock()
        if path.exists():
            self.data = json.loads(path.read_text(encoding='utf-8'))
        else:
            self.data = {'stages': {}, 'total_usd': 0.0, 'updated_at': ''}

    def stage_usd(self, stage: str) -> float:
        with self.lock:
            return float(self.data['stages'].get(stage, {}).get('usd', 0.0))

    def total_usd(self) -> float:
        with self.lock:
            return float(self.data.get('total_usd', 0.0))

    def record(self, stage: str, model: str, in_tok: int, out_tok: int, reqs: int = 1):
        p = PRICING.get(model, {'in': 0.30 / 1_000_000, 'out': 2.50 / 1_000_000})
        cost = in_tok * p['in'] + out_tok * p['out']
        with self.lock:
            st = self.data['stages'].setdefault(stage, {'model': model, 'requests': 0, 'input_tokens': 0, 'output_tokens': 0, 'usd': 0.0})
            st['requests'] += reqs
            st['input_tokens'] += int(in_tok)
            st['output_tokens'] += int(out_tok)
            st['usd'] = round(st['usd'] + cost, 6)
            self.data['total_usd'] = round(sum(v['usd'] for v in self.data['stages'].values()), 6)
            self.data['updated_at'] = datetime.now(timezone.utc).isoformat()
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding='utf-8')
        return cost


def call_flash_lite_json(prompt: str, api_key: str, *, max_output_tokens: int = 2048, timeout: int = 35):
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{FLASH_LITE_MODEL}:generateContent'
    payload = {
        'contents': [{'parts': [{'text': prompt}]}],
        'generationConfig': {
            'temperature': 0.0,
            'maxOutputTokens': max_output_tokens,
            'responseMimeType': 'application/json',
            'thinkingConfig': {'thinkingLevel': 'minimal'},
        },
    }
    sess = _session()
    for attempt in range(5):
        try:
            r = sess.post(url, headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key}, json=payload, timeout=timeout)
            if r.status_code == 200:
                j = r.json()
                usage = j.get('usageMetadata') or {}
                in_tok = int(usage.get('promptTokenCount') or 0)
                out_tok = int(usage.get('candidatesTokenCount') or 0) + int(usage.get('thoughtsTokenCount') or 0)
                cands = j.get('candidates') or []
                txt = ''
                if cands and cands[0].get('content', {}).get('parts'):
                    txt = cands[0]['content']['parts'][0].get('text') or ''
                return json.loads(txt), in_tok, out_tok
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(min(12.0, 1.0 * (2 ** attempt)) + random.uniform(0, 0.5))
                continue
            print(f'  [FlashLite WARN] HTTP {r.status_code}: {r.text[:160]}', flush=True)
            return None, 0, 0
        except Exception:
            if attempt < 4:
                time.sleep(min(12.0, 1.0 * (2 ** attempt)) + random.uniform(0, 0.5))
                continue
            return None, 0, 0
    return None, 0, 0


def call_decisions_api(text: str, questions: dict, api_key: str):
    body = json.dumps({'model': decisions.MODEL, 'input': text, 'questions': questions}, ensure_ascii=False).encode()
    sess = _session()
    for attempt in range(5):
        try:
            r = sess.post(
                'https://generativelanguage.googleapis.com/v1beta/decisions',
                data=body,
                headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key},
                timeout=18,
            )
            if r.status_code == 200:
                j = r.json()
                in_tok = int((j.get('usage') or {}).get('total_input_tokens') or 0)
                return j, in_tok
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(min(10.0, 0.7 * (2 ** attempt)) + random.uniform(0, 0.4))
                continue
            return None, 0
        except Exception:
            if attempt < 4:
                time.sleep(min(10.0, 0.7 * (2 ** attempt)) + random.uniform(0, 0.4))
                continue
            return None, 0
    return None, 0


def _latest_bq_table(client: bigquery.Client, dataset: str, prefix: str) -> str:
    ts = sorted([t.table_id for t in client.list_tables(f'{PROJECT}.{dataset}') if t.table_id.startswith(prefix)])
    if not ts:
        raise RuntimeError(f'No table matching {dataset}.{prefix}*')
    return ts[-1]


# ==============================================================================
# STAGE 1: Canonical 17-Class Skill Category Cleanup (Budget Cap: $0.25)
# ==============================================================================
def run_stage1_skill_cleanup(api_key: str, ledger: CostLedger, *, stage_budget_usd: float = 0.25):
    print(f'\n[Stage 1] Canonical 17-Class Skill Cleanup (budget cap=${stage_budget_usd:.2f})...', flush=True)
    existing_map: dict[str, str] = json.loads(SKILL_CANON_PATH.read_text(encoding='utf-8')) if SKILL_CANON_PATH.exists() else {}

    bodies = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    lex = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
    pos_lex = lex.get('positive_skills') or {}

    term_cat_counts: dict[str, Counter] = defaultdict(Counter)
    term_freq = Counter()
    for r in bodies:
        for s in (r.get('skills') or ()):
            t = normalize(s.get('term') or '')
            if t and s.get('assertion') != 'negated':
                c = s.get('skill_category') or 'other'
                term_cat_counts[t][c] += 1
                term_freq[t] += 1

    # Also include all skill_aliases.csv and approved_skill_lexicon terms
    alias_cats: dict[str, str] = {}
    if SKILL_ALIASES_CSV.exists():
        with SKILL_ALIASES_CSV.open(encoding='utf-8') as f:
            for row in csv.DictReader(f):
                a = normalize(row['alias'])
                if a:
                    alias_cats[a] = (row.get('skill_category') or 'other').strip()
    for t, meta in pos_lex.items():
        nt = normalize(t)
        if nt:
            alias_cats.setdefault(nt, (meta.get('skill_category') or 'other').strip())

    # Deterministic rules for unambiguous programming vs natural languages + clean single-category non-other terms
    to_query: list[tuple[str, str]] = []
    all_candidates = set(alias_cats.keys()) | {t for t, c in term_freq.items() if c >= 3}
    for t in sorted(all_candidates, key=lambda x: (-term_freq[x], x)):
        if t in existing_map and existing_map[t] in SKILL_CATEGORIES_V8:
            continue
        if t in NATURAL_LANGUAGE_TERMS:
            existing_map[t] = 'natural_language'
            continue
        if t in PROGRAMMING_LANGUAGE_TERMS:
            existing_map[t] = 'programming_language'
            continue

        obs = term_cat_counts.get(t, Counter())
        top_old = obs.most_common(1)[0][0] if obs else alias_cats.get(t, 'other')
        is_drifted = len(obs) > 1 and term_freq[t] >= 5
        needs_llm = (
            top_old in ('language', 'other')
            or is_drifted
            or alias_cats.get(t) in ('language', 'other')
            or (top_old in ('business', 'hardware', 'framework', 'database') and term_freq[t] >= 10)
        )
        if not needs_llm and top_old in SKILL_CATEGORIES_V8:
            existing_map[t] = top_old
        else:
            hint = f'{top_old} (freq={term_freq[t]})'
            to_query.append((t, hint))

    print(f'  Deterministic mapped: {len(existing_map)} | Needs Gemini disambiguation: {len(to_query)}', flush=True)
    # Cap to highest-value ~2400 terms (30 batches of 80) -> ~$0.12 total!
    to_query = to_query[:2400]
    cats_str = ', '.join(SKILL_CATEGORIES_V8)
    batches = [to_query[i: i + 80] for i in range(0, len(to_query), 80)]

    def _classify_batch(batch_items):
        lines = '\n'.join(f'- {t}  [prev: {h}]' for t, h in batch_items)
        prompt = (
            'Classify each job skill term into EXACTLY ONE of these 17 canonical skill categories:\n'
            f'[{cats_str}]\n\n'
            'Category guidelines:\n'
            '- programming_language: coding/scripting/markup/HDL languages (Python, Java, C++, SQL? no SQL->database, HTML, CSS, Verilog, VBA, Shell)\n'
            '- natural_language: human languages & language exams (English, Japanese, TOEIC, JLPT, 中文, 台語, 韓文)\n'
            '- framework: software/web/mobile frameworks & libraries (React, Vue, Django, Spring, PyTorch, TensorFlow, Flutter, .NET)\n'
            '- cloud: public cloud platforms & cloud services (AWS, GCP, Azure, EC2, S3, Cloud Run)\n'
            '- database: databases, query languages, data stores (SQL, MySQL, PostgreSQL, Oracle DB, MongoDB, Redis, BigQuery)\n'
            '- data: AI/ML/analytics/BI/statistics (AI, Machine Learning, Data Analysis, Power BI, Tableau, ETL, Spark)\n'
            '- devops: Linux/OS/CI-CD/containers/infra/networking (Linux, Docker, Kubernetes, Git, Jenkins, Terraform, TCP/IP)\n'
            '- design: UI/UX/graphic/CAD/video/creative design tools & skills (Figma, Photoshop, AutoCAD, SolidWorks, Premiere, 平面設計)\n'
            '- office: general office software & clerical tools (Excel, Word, PowerPoint, Google Workspace, 文書處理)\n'
            '- security: cybersecurity, infosec, compliance audits (ISO 27001, Firewall, VPN, Penetration Testing, SIEM)\n'
            '- hardware: semiconductor, IC, PCB, embedded, mechanical/manufacturing engineering (SoC, Verification, PCB, SMT, CNC, PLC, LabVIEW)\n'
            '- construction_mep: civil/construction/architecture/MEP/HVAC/electrical wiring/EHS safety (水電, 空調, 消防, 營造, 室內裝修, 職業安全衛生, 堆高機, 汽修)\n'
            '- finance_legal: accounting, tax, audit, banking, securities, insurance, real estate, legal, patents (會計, 稅務, ERP財務, 審計, 契約審閱, 專利, 不動產)\n'
            '- healthcare_clinical: medical, nursing, pharmacy, caregiving, clinical, rehab, vet (護理, 調劑, 長照, 照服, 急救, CPR, 臨床試驗)\n'
            '- business: sales, marketing, CRM, ERP/SAP operations, supply chain, HR, PM, customer service, retail/hospitality ops (ERP, SAP, CRM, SEO, 專案管理, 庫存管理, 採購, 烘焙, 烹飪)\n'
            '- soft_skill: interpersonal/cognitive traits (Communication, Leadership, 團隊合作, 溝通協調, 問題解決, 抗壓性)\n'
            '- other: ONLY if truly none of the above 16 fit.\n\n'
            'Return a single JSON object mapping each exact input term string to its category string.\n'
            f'Terms:\n{lines}'
        )
        return call_flash_lite_json(prompt, api_key, max_output_tokens=2048)

    done_batches = 0
    for bi, batch_items in enumerate(batches, 1):
        if ledger.stage_usd('stage1_skill_cleanup') >= stage_budget_usd:
            print(f'  [Stage 1] Reached budget cap (${ledger.stage_usd("stage1_skill_cleanup"):.4f}), stopping early.', flush=True)
            break
        res, in_tok, out_tok = _classify_batch(batch_items)
        ledger.record('stage1_skill_cleanup', FLASH_LITE_MODEL, in_tok, out_tok)
        if isinstance(res, dict):
            for k, v in res.items():
                nk = normalize(str(k))
                sv = str(v).strip().lower()
                if nk and sv in SKILL_CATEGORIES_V8:
                    existing_map[nk] = sv
        done_batches += 1
        if bi % 5 == 0 or bi == len(batches):
            SKILL_CANON_PATH.write_text(json.dumps(existing_map, ensure_ascii=False, indent=2), encoding='utf-8')
            print(
                f'  [Stage 1] batch {bi}/{len(batches)} | mapped={len(existing_map)} | '
                f'stage_usd=${ledger.stage_usd("stage1_skill_cleanup"):.4f} | total_usd=${ledger.total_usd():.4f}',
                flush=True,
            )

    SKILL_CANON_PATH.write_text(json.dumps(existing_map, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Stage 1] DONE: {len(existing_map)} canonical skill terms -> {SKILL_CANON_PATH.name} (${ledger.stage_usd("stage1_skill_cleanup"):.4f})', flush=True)


# ==============================================================================
# STAGE 2: Taiwanese Chinese 104 Skill Augmentation (Budget Cap: $2.20)
# ==============================================================================
def run_stage2_chinese_104_skills(api_key: str, ledger: CostLedger, *, target_docs: int = 2600, stage_budget_usd: float = 2.20):
    print(f'\n[Stage 2] Taiwanese Chinese 104 Skill Augmentation (target={target_docs}, budget cap=${stage_budget_usd:.2f})...', flush=True)
    existing_hashes: set[str] = set()
    existing_count = 0
    if ZH_104_SKILLS_PATH.exists():
        for row in load_jsonl(ZH_104_SKILLS_PATH):
            existing_hashes.add(row['body_hash'])
            existing_count += 1
    if existing_count >= target_docs:
        print(f'  Already have {existing_count} augmented 104 docs, skipping Stage 2.', flush=True)
        return

    # Exclude body_hashes already in bodies_stratified.jsonl
    base_bodies = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    base_hashes = {r['body_hash'] for r in base_bodies if r.get('body_hash')}

    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    t_rc = _latest_bq_table(client, 'x_mart_labor_dev', 'job_role_classifications__')
    need_more = target_docs - existing_count

    # Stratified sample of Taiwanese Chinese 104 full_description jobs spanning diverse domains (including unknown/new-taxonomy jobs!)
    sql = f"""
    WITH pool AS (
      SELECT
        TO_HEX(SHA256(j.body)) AS body_hash,
        j.source,
        j.title,
        j.company_name,
        j.body,
        COALESCE(r.role_family, 'unknown') AS role_family,
        COALESCE(r.role_id, 'unknown') AS role_id,
        ROW_NUMBER() OVER (PARTITION BY TO_HEX(SHA256(j.body)) ORDER BY j.job_id) AS bh_rn,
        ROW_NUMBER() OVER (PARTITION BY LOWER(TRIM(COALESCE(j.company_name, ''))) ORDER BY FARM_FINGERPRINT(j.job_id)) AS co_rn
      FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
      LEFT JOIN `{PROJECT}.x_mart_labor_dev.{t_rc}` r USING (job_id)
      WHERE j.source = '104'
        AND j.body_kind = 'full_description'
        AND LENGTH(j.body) BETWEEN 180 AND 4500
        AND ARRAY_LENGTH(REGEXP_EXTRACT_ALL(j.body, r'[\\x{{4e00}}-\\x{{9fff}}]')) >= 40
    ), dedup AS (
      SELECT *,
        ROW_NUMBER() OVER (PARTITION BY role_family ORDER BY FARM_FINGERPRINT(body_hash)) AS fam_rn
      FROM pool
      WHERE bh_rn = 1 AND co_rn <= 3
    )
    SELECT body_hash, source, title, company_name, body, role_family, role_id
    FROM dedup
    ORDER BY fam_rn, FARM_FINGERPRINT(body_hash)
    LIMIT {int(need_more * 1.6) + 500}
    """
    candidates = []
    for row in client.query(sql).result():
        bh = row['body_hash']
        if bh in base_hashes or bh in existing_hashes:
            continue
        candidates.append(dict(row))
        if len(candidates) >= need_more:
            break
    print(f'  Fetched {len(candidates)} fresh Chinese 104 full-description jobs from BQ ({t_jobs})', flush=True)

    cats_str = ', '.join(SKILL_CATEGORIES_V8)
    write_lock = threading.Lock()
    stop_flag = threading.Event()
    stats = Counter()
    t0 = time.time()

    def _extract_one(doc: dict):
        if stop_flag.is_set():
            return None
        body = (doc['body'] or '')[:3200]
        title = (doc['title'] or '').strip()
        prompt = (
            '你是台灣職缺技能標註專家。請從以下職缺內文中，精準抽取出所有「具體工作技能、工具、證照、語言能力、專業知識與軟實力」。\n'
            '嚴格規定：\n'
            '1. 每個 term 必須是內文(body)中「一字不差的原文字串」(exact verbatim substring)，不可改寫、翻譯或腦補。\n'
            '2. 絕不可抽取公司福利、薪資獎金、上班時間、聯絡方式、公司簡介，以及被否定/豁免條件（例如「無經驗可」「不需會Excel」）內的技能。\n'
            '3. 中英文技能都要完整抽取（特別是台灣職場常見中文專業技能、軟體工具、證照如乙級水電/護理師執照/堆高機/財務報表/AutoCAD/Excel/英文/溝通協調等）。\n'
            f'4. skill_category 必選其一：[{cats_str}]\n'
            '5. assertion 必選其一：["required", "preferred", "mentioned"]（必備條件=required，加分/尤佳=preferred，工作內容提及=mentioned）。\n'
            '6. 回傳 JSON：{"skills": [{"term": "...", "skill_category": "...", "assertion": "..."}]}\n\n'
            f'職稱：{title}\n內文：\n{body}'
        )
        res, in_tok, out_tok = call_flash_lite_json(prompt, api_key, max_output_tokens=1024)
        ledger.record('stage2_zh104_skills', FLASH_LITE_MODEL, in_tok, out_tok)
        if ledger.stage_usd('stage2_zh104_skills') >= stage_budget_usd:
            stop_flag.set()
        if not isinstance(res, dict) or not isinstance(res.get('skills'), list):
            return None

        # Strict verbatim & negation verification against raw body
        clean_skills = []
        seen = set()
        raw_body = doc['body']
        for sp in res['skills']:
            if not isinstance(sp, dict):
                continue
            term = str(sp.get('term') or '').strip()
            cat = str(sp.get('skill_category') or 'other').strip().lower()
            asrt = str(sp.get('assertion') or 'mentioned').strip().lower()
            if not term or not (2 <= len(term) <= 60) or cat not in SKILL_CATEGORIES_V8 or asrt not in ('required', 'preferred', 'mentioned'):
                continue
            idx = raw_body.find(term)
            if idx < 0:
                continue
            # Check immediate surrounding clause for negation
            ctx = raw_body[max(0, idx - 25): min(len(raw_body), idx + len(term) + 25)]
            if NEGATION.search(ctx) or _EXTRA_NEGATION_RE.search(ctx):
                continue
            if body_rules.NON_SKILL.match(term) or body_rules.CONTACT.search(term):
                continue
            nt = normalize(term)
            if not nt or nt in seen:
                continue
            seen.add(nt)
            clean_skills.append({
                'term': raw_body[idx: idx + len(term)],
                'skill_category': cat,
                'assertion': asrt,
                'evidence_type': 'gemini_v8_zh104',
            })
        return {
            'body_hash': doc['body_hash'],
            'source': doc['source'],
            'title': doc['title'],
            'company_name': doc.get('company_name') or '',
            'role_family': doc.get('role_family') or 'unknown',
            'body': raw_body,
            'skills': clean_skills,
            'augmentation_source': 'v8_zh104_gemini',
        }

    with ZH_104_SKILLS_PATH.open('a', encoding='utf-8') as fout:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_extract_one, doc) for doc in candidates]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with write_lock:
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        stats['ok'] += 1
                        stats['spans'] += len(rec['skills'])
                    else:
                        stats['skip'] += 1
                    if i % 150 == 0 or i == len(candidates) or stop_flag.is_set():
                        fout.flush()
                        print(
                            f'  [Stage 2] {i}/{len(candidates)} ({time.time() - t0:.1f}s) | ok={stats["ok"]} spans={stats["spans"]} '
                            f'avg={stats["spans"]/max(1,stats["ok"]):.2f} | stage_usd=${ledger.stage_usd("stage2_zh104_skills"):.4f} | total_usd=${ledger.total_usd():.4f}',
                            flush=True,
                        )
                if stop_flag.is_set():
                    break
    print(f'[Stage 2] DONE: +{stats["ok"]} Chinese 104 docs ({stats["spans"]} verbatim skills) -> {ZH_104_SKILLS_PATH.name}', flush=True)


def _plan_v4_worker(args_tuple):
    chunk_rows, v4_data, new_roles_set = args_tuple
    v4_idx = role_classification.build_taxonomy(v4_data)
    orig_fn = role_classification.taxonomy
    role_classification.taxonomy = lambda: v4_idx
    mined = []
    yellow = []
    try:
        for r in chunk_rows:
            plan = role_classification.plan(r['title'], r['body'])
            if plan.role in new_roles_set:
                mined.append((r, plan.role, v4_idx.families[plan.role]))
            elif plan.role is None and plan.evidence:
                has_new = any(opt in new_roles_set for opt in (plan.options or ()))
                yellow.append((r, plan, has_new))
    finally:
        role_classification.taxonomy = orig_fn
    return mined, yellow


# ==============================================================================
# STAGE 3: job-role-v4 New Roles Mining ($0) + Bounded Gemini Decisions ($1.80)
# ==============================================================================
def run_stage3_v4_roles(api_key: str, ledger: CostLedger, *, max_decisions: int = 4500, stage_budget_usd: float = 1.80):
    print(f'\n[Stage 3] job-role-v4 New Roles Mining ($0) + Bounded Gemini Decisions (max={max_decisions}, cap=${stage_budget_usd:.2f})...', flush=True)
    v4_json_path, _ = write_v4_draft_files(DATA_DIR)
    v4_data = json.loads(v4_json_path.read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)

    # Identify the 18 brand-new L2 roles in job-role-v4
    base_v3 = json.loads((PIPELINES_ROOT / 'config/job-role-taxonomy.json').read_text(encoding='utf-8'))
    v3_roles = {rid for f in base_v3['families'].values() for rid in f['roles']}
    v4_roles = set(v4_idx.families.keys())
    new_roles = sorted(v4_roles - v3_roles)
    new_roles_set = set(new_roles)
    print(f'  New L2 roles ({len(new_roles)}): {new_roles}', flush=True)

    existing_ids: set[str] = set()
    existing_counts = Counter()
    if V4_ROLES_CURATED_PATH.exists():
        for r in load_jsonl(V4_ROLES_CURATED_PATH):
            existing_ids.add(r['job_id'])
            existing_counts[r['role_id']] += 1
    print(f'  Already curated in {V4_ROLES_CURATED_PATH.name}: {len(existing_ids)} rows', flush=True)

    # Query candidate full_description jobs from BQ currently classified as unknown
    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    t_rc = _latest_bq_table(client, 'x_mart_labor_dev', 'job_role_classifications__')
    sql = f"""
    SELECT j.job_id, j.source, j.title, j.company_name, j.body
    FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
    JOIN `{PROJECT}.x_mart_labor_dev.{t_rc}` r USING (job_id)
    WHERE j.body_kind = 'full_description'
      AND r.role_id = 'unknown'
      AND LENGTH(j.body) >= 60
      AND LENGTH(TRIM(COALESCE(j.title, ''))) >= 2
    QUALIFY ROW_NUMBER() OVER (PARTITION BY TO_HEX(SHA256(j.body)) ORDER BY j.job_id) = 1
    ORDER BY FARM_FINGERPRINT(j.job_id)
    LIMIT 24000
    """
    rows = [dict(r) for r in client.query(sql).result() if r['job_id'] not in existing_ids]
    print(f'  Loaded {len(rows)} fresh distinct full_description unknown jobs from BQ for 8-core v4 mining', flush=True)

    # Step 3A ($0): Parallel 8-core title_rule mining + yellow candidate planning
    t_mine = time.time()
    mined_by_role: dict[str, list[dict]] = defaultdict(list)
    yellow_for_decisions: list[tuple[dict, role_classification.RolePlan, bool]] = []
    chunk_size = max(200, len(rows) // 24)
    chunks = [(rows[i: i + chunk_size], v4_data, new_roles_set) for i in range(0, len(rows), chunk_size)]
    done_rows = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for mined_c, yellow_c in pool.map(_plan_v4_worker, chunks):
            done_rows += chunk_size
            for r, rid, fam in mined_c:
                if len(mined_by_role[rid]) < 350:
                    mined_by_role[rid].append({
                        'job_id': r['job_id'],
                        'source': r['source'],
                        'title': r['title'],
                        'company_name': r.get('company_name') or '',
                        'body': r['body'],
                        'role_id': rid,
                        'role_family': fam,
                        'role_classification_source': 'v4_title_rule_mined',
                        'teacher_confidence': 1.0,
                        'is_synthetic': False,
                    })
            yellow_for_decisions.extend(yellow_c)
            if done_rows % (chunk_size * 4) == 0 or done_rows >= len(rows):
                print(
                    f'    [Step 3A 8-core] ~{min(done_rows, len(rows))}/{len(rows)} ({time.time() - t_mine:.1f}s) | '
                    f'mined={sum(len(v) for v in mined_by_role.values())} yellow={len(yellow_for_decisions)}',
                    flush=True,
                )

    mined_total = sum(len(v) for v in mined_by_role.values())
    print(f'  [Step 3A $0 Mining] Mined {mined_total} title-rule samples across {len(mined_by_role)}/{len(new_roles)} new roles:', flush=True)
    for nr in new_roles:
        print(f'    {nr:34s}: mined={len(mined_by_role[nr]):3d} (existing={existing_counts[nr]})', flush=True)

    with V4_ROLES_CURATED_PATH.open('a', encoding='utf-8') as fout:
        for nr in new_roles:
            for rec in mined_by_role[nr]:
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                existing_ids.add(rec['job_id'])
                existing_counts[nr] += 1

    # Step 3B: Run bounded gemini-decision-1 on targeted Yellow/new-role candidates & hard OOT boundaries
    # Balance selection: prioritize candidates mentioning underrepresented new roles + diverse true OOT
    rng = random.Random(2028)
    new_role_cands = [x for x in yellow_for_decisions if x[2]]
    other_cands = [x for x in yellow_for_decisions if not x[2]]
    rng.shuffle(new_role_cands)
    rng.shuffle(other_cands)
    selected = new_role_cands[:int(max_decisions * 0.8)] + other_cands[:int(max_decisions * 0.2)]
    selected = selected[:max_decisions]
    print(f'  [Step 3B Decisions API] Calling {decisions.MODEL} on {len(selected)} targeted scopes (new_role_cands={len(new_role_cands[:int(max_decisions * 0.8)])})...', flush=True)

    # Temporarily build v4 role_request helper using v4_idx criteria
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
    d_stats = Counter()
    t0 = time.time()

    def _run_dec(item):
        if stop_flag.is_set():
            return None
        r, plan, _ = item
        text, questions = _v4_role_request(plan)
        resp, in_tok = call_decisions_api(text, questions, api_key)
        ledger.record('stage3_v4_role_decisions', decisions.MODEL, in_tok, 0)
        if ledger.stage_usd('stage3_v4_role_decisions') >= stage_budget_usd:
            stop_flag.set()
        if not isinstance(resp, dict):
            return None
        ans = (resp.get('answers') or {}).get('role') or {}
        choice = ans.get('choice')
        conf = float(ans.get('confidence') or 0.0)
        if not choice or conf < 0.85:
            return None
        if choice in ('other', 'unknown'):
            role_id, role_fam = 'unknown', 'unknown'
            src_tag = 'v4_decisions_oot_gold90' if conf >= 0.90 else 'v4_decisions_oot_silver85'
        elif choice in v4_idx.families:
            role_id, role_fam = choice, v4_idx.families[choice]
            src_tag = 'v4_decisions_pos_gold90' if conf >= 0.90 else 'v4_decisions_pos_silver85'
        else:
            return None
        return {
            'job_id': r['job_id'],
            'source': r['source'],
            'title': r['title'],
            'company_name': r.get('company_name') or '',
            'body': r['body'],
            'role_id': role_id,
            'role_family': role_fam,
            'role_classification_source': src_tag,
            'teacher_confidence': round(conf, 4),
            'is_synthetic': False,
        }

    with V4_ROLES_CURATED_PATH.open('a', encoding='utf-8') as fout:
        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(_run_dec, item) for item in selected]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with write_lock:
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        d_stats['admitted'] += 1
                        if rec['role_id'] == 'unknown':
                            d_stats['oot'] += 1
                        elif rec['role_id'] in new_roles:
                            d_stats['new_role_pos'] += 1
                        else:
                            d_stats['existing_role_pos'] += 1
                    else:
                        d_stats['skipped_lowconf'] += 1
                    if i % 300 == 0 or i == len(selected) or stop_flag.is_set():
                        fout.flush()
                        print(
                            f'  [Stage 3B] {i}/{len(selected)} ({time.time() - t0:.1f}s) | admitted={d_stats["admitted"]} '
                            f'(new_pos={d_stats["new_role_pos"]}, old_pos={d_stats["existing_role_pos"]}, oot={d_stats["oot"]}) | '
                            f'stage_usd=${ledger.stage_usd("stage3_v4_role_decisions"):.4f} | total_usd=${ledger.total_usd():.4f}',
                            flush=True,
                        )
                if stop_flag.is_set():
                    break
    print(f'[Stage 3] DONE: {dict(d_stats)} -> {V4_ROLES_CURATED_PATH.name} (total_usd=${ledger.total_usd():.4f})', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Budget-enforced Gemini-assisted V8 Data Curation')
    parser.add_argument('--stage', choices=['all', '1', '2', '3'], default='all')
    parser.add_argument('--stage1-budget', type=float, default=0.25)
    parser.add_argument('--stage2-budget', type=float, default=2.20)
    parser.add_argument('--stage2-docs', type=int, default=2600)
    parser.add_argument('--stage3-budget', type=float, default=1.80)
    parser.add_argument('--stage3-decisions', type=int, default=4500)
    args = parser.parse_args()

    api_key = fetch_api_key()
    ledger = CostLedger()
    print(f'[CurateV8] Starting curation (current total_usd=${ledger.total_usd():.4f})', flush=True)
    if args.stage in ('all', '1'):
        run_stage1_skill_cleanup(api_key, ledger, stage_budget_usd=args.stage1_budget)
    if args.stage in ('all', '2'):
        run_stage2_chinese_104_skills(api_key, ledger, target_docs=args.stage2_docs, stage_budget_usd=args.stage2_budget)
    if args.stage in ('all', '3'):
        run_stage3_v4_roles(api_key, ledger, max_decisions=args.stage3_decisions, stage_budget_usd=args.stage3_budget)
    print(f'\n[CurateV8] ALL DONE | Ledger:\n{json.dumps(ledger.data, ensure_ascii=False, indent=2)}', flush=True)


if __name__ == '__main__':
    main()
