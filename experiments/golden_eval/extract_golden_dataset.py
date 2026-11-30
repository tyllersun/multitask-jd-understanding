"""Extract a 300-JD Strictly Zero-Leakage Golden Human-Annotation Dataset from BigQuery.

Guarantees:
1. ZERO company overlap with ANY train/val/test company in data/roles_v8.jsonl or data/bodies_v8.jsonl.
2. ZERO job_id overlap and ZERO 5-band full-text SimHash near-duplicates against existing datasets.
3. Max 1 JD per company (300 distinct unseen companies) for maximum generalization power.
4. Stratified across 7 critical evaluation strata (Head/Mid all 16 L1s, New-18 V4 roles, Hard-Confusion
   pairs, OOT non-taxonomy candidates, CJK weak domains, Ultra-Long >=1800c JDs, Negated-clause JDs).
5. Blinded annotation outputs (UTF-8-SIG CSV for Google Sheets/Excel + JSONL for Label Studio)
   with ZERO model or Gemini predictions shown to annotators (eliminates anchoring bias).
6. Designated 50-JD stratified Dual-Annotator IAA subset (iaa_double_annotate=True).
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[2]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from xdata_pipeline.cleaning import role_classification
from xdata_pipeline.cleaning.contracts import normalize

from build_v8_datasets import _bands, _simhash64
from curate_v81_expand import PROJECT, _latest_bq_table, _norm_company
from model import load_taxonomy_vocab
from train_mac import DATA_DIR, load_jsonl
from train_v8 import BODIES_V8_PATH, CONFUSION_ROLES, ROLES_V8_PATH, V3_TAX_CSV_PATH, V4_TAX_CSV_PATH

_HERE = Path(__file__).resolve().parent
OUT_DIR = _HERE / 'data'
MANIFEST_PATH = _HERE / 'golden_v1_manifest.json'

NEGATION_RE = re.compile(
    r'(無經驗可|不限經驗|不需具備|無須具備|無需具備|非必要|免經驗|免證照|不限科系|no\s+prior\s+experience|not\s+required)',
    re.IGNORECASE,
)
WEAK_DOMAIN_CUES = {
    'healthcare_clinical': re.compile(r'(護理師|藥師|醫師|復健|物理治療|職能治療|臨床|病歷|衛教|醫檢|牙醫|長照|照服員|診所|醫院)'),
    'finance_legal': re.compile(r'(會計師|審計|稅務|IFRS|財務報表|法務|契約審閱|智慧財產|專利|投信|券商|風控|稽核|精算|合規|KYC|AML)'),
    'construction_mep': re.compile(r'(水電|機電|HVAC|空調|消防|土木|結構技師|工地主任|品管工程師|AutoCAD|Revit|BIM|弱電|配電|營造|甲級電匠)'),
    'business': re.compile(r'(KPI|OKR|B2B|陌生開發|客戶維繫|通路開發|供應鏈|採購議價|進出口報關|ERP|SAP|專案管理|商業分析|預算編列)'),
}
NEW18_TITLE_HINTS = re.compile(
    r'(保全|物業管理|大樓管理|清潔|房務|司機|駕駛|外送|快遞|水電|空調|機電|弱電|汽修|汽車維修|機車維修|'
    r'土木|建築師|室內設計|工地主任|職安|工安|環安衛|美容師|美髮|彩妝|美甲|健身教練|瑜伽|游泳教練|'
    r'獸醫|寵物美容|社工|托育|教保員|幼教|專利|智財|理財專員|保險業務|房仲|不動產經紀|'
    r'攝影師|剪輯|影音|文字編輯|文案|翻譯|直播主|主持人)',
    re.IGNORECASE,
)
OOT_TITLE_HINTS = re.compile(
    r'(空服員|地勤|機師|飛航|導遊|領隊|旅遊企劃|OP人員|農藝|農業技術|園藝|花藝師|景觀維護|畜牧|養殖|漁業|'
    r'禮儀師|殯葬|牧師|傳道|神職|職業軍人|志願役|船員|船務|海員|徵信|命理|風水|'
    r'議員助理|國會助理|選務|婚禮企劃|婚顧|打版師|車縫|裁縫|珠寶鑑定|古董|拍賣官|調酒師|侍酒師|咖啡師|'
    r'總經理|執行長|CEO|COO|副總經理|董事長特助|儲備幹部|MA儲備|工讀生|打工|暑期實習)',
    re.IGNORECASE,
)


def _load_blocked_state() -> tuple[set[str], set[str], dict[tuple[int, int], list[int]]]:
    blocked_ids: set[str] = set()
    blocked_cos: set[str] = set()
    sim_buckets: dict[tuple[int, int], list[int]] = {}

    for p in (ROLES_V8_PATH, BODIES_V8_PATH):
        if not p.exists():
            continue
        for r in load_jsonl(p):
            jid = str(r.get('job_id') or '')
            if jid:
                blocked_ids.add(jid)
            co = _norm_company(r.get('company_name'))
            if co:
                blocked_cos.add(co)
            h = _simhash64(f"{r.get('title') or ''}\n{r.get('body') or ''}")
            for b in _bands(h, max_hamming=4):
                sim_buckets.setdefault(b, []).append(h)
    return blocked_ids, blocked_cos, sim_buckets


def _is_near_dup(text: str, sim_buckets: dict[tuple[int, int], list[int]], max_hamming: int = 4) -> tuple[bool, int, list[tuple[int, int]]]:
    h = _simhash64(text)
    bands = list(_bands(h, max_hamming=max_hamming))
    seen = set()
    for b in bands:
        for other in sim_buckets.get(b, ()):
            if other in seen:
                continue
            seen.add(other)
            if (h ^ other).bit_count() <= max_hamming:
                return True, h, bands
    return False, h, bands


def main():
    rng = random.Random(20281120)
    v3_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v4_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4_roles = set(v4_vocab['l2_labels']) - set(v3_vocab['l2_labels'])

    v4_json_path = DATA_DIR / 'job-role-taxonomy-v4.json'
    v4_data = json.loads(v4_json_path.read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)
    orig_tax_fn = role_classification.taxonomy
    role_classification.taxonomy = lambda: v4_idx

    print('[GoldenExtract] Loading blocked companies, job_ids, and 5-band SimHash index from roles_v8 & bodies_v8...', flush=True)
    blocked_ids, blocked_cos, sim_buckets = _load_blocked_state()
    print(f'  Blocked: {len(blocked_ids)} job_ids, {len(blocked_cos)} companies', flush=True)

    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    print(f'[GoldenExtract] Querying fresh candidate pool from {PROJECT}.x_core_jobs_dev.{t_jobs}...', flush=True)

    # Pull balanced pool across all sources + extra ultra-long JDs
    sql = f"""
    WITH dedup AS (
      SELECT
        j.job_id,
        j.source,
        j.title,
        j.company_name,
        j.body,
        LENGTH(j.body) AS body_len,
        ROW_NUMBER() OVER (PARTITION BY LOWER(TRIM(COALESCE(j.company_name, ''))) ORDER BY FARM_FINGERPRINT(j.job_id)) AS co_rn
      FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}` j
      WHERE j.body_kind = 'full_description'
        AND LENGTH(j.body) >= 120
        AND LENGTH(TRIM(COALESCE(j.title, ''))) >= 2
        AND LENGTH(TRIM(COALESCE(j.company_name, ''))) >= 2
    )
    (
      SELECT job_id, source, title, company_name, body, body_len
      FROM dedup
      WHERE co_rn = 1 AND source IN ('104', '1111', 'cake', 'yourator', 'taiwanjobs', 'linkedin')
      ORDER BY CASE WHEN source IN ('cake', 'yourator', 'taiwanjobs', 'linkedin') THEN 0 ELSE 1 END, FARM_FINGERPRINT(job_id)
      LIMIT 18000
    )
    UNION ALL
    (
      SELECT job_id, source, title, company_name, body, body_len
      FROM dedup
      WHERE co_rn <= 2 AND body_len >= 1800
      ORDER BY FARM_FINGERPRINT(job_id)
      LIMIT 2500
    )
    """
    raw_pool = [dict(r) for r in client.query(sql).result()]
    print(f'  Fetched {len(raw_pool)} raw BQ candidates', flush=True)

    # Filter strictly to ZERO company overlap + ZERO job_id overlap + ZERO SimHash near-dup
    clean_pool = []
    seen_co_pool = set()
    seen_jid_pool = set()
    for r in raw_pool:
        jid = str(r['job_id'])
        co = _norm_company(r.get('company_name'))
        if not co or jid in blocked_ids or jid in seen_jid_pool or co in blocked_cos or co in seen_co_pool:
            continue
        is_dup, h, bands = _is_near_dup(f"{r['title']}\n{r['body']}", sim_buckets)
        if is_dup:
            continue
        seen_jid_pool.add(jid)
        seen_co_pool.add(co)
        r['_norm_co'] = co
        r['_simhash'] = (h, bands)
        clean_pool.append(r)

    rng.shuffle(clean_pool)
    print(f'  After strict zero-leakage filter: {len(clean_pool)} unique-company unseen candidates', flush=True)

    # Tag each candidate heuristically ONLY for stratified sampling (NEVER shown to annotators!)
    buckets: dict[str, list[dict]] = {
        'S6_ultra_long_jds': [],
        'S7_negated_clauses': [],
        'S4_oot_candidates': [],
        'S2_new18_v4_roles': [],
        'S3_hard_confusion': [],
        'S5_cjk_weak_domains': [],
        'S1_head_mid_roles': [],
    }
    try:
        for r in clean_pool:
            title = r['title'] or ''
            body = r['body'] or ''
            blen = len(body)
            plan = role_classification.plan(title, body)
            rule_role = plan.role
            rule_fam = v4_idx.families.get(rule_role) if rule_role else None
            r['_hint_role'] = rule_role
            r['_hint_fam'] = rule_fam
            r['_hint_options'] = list(plan.options or ())
            r['_weak_domain'] = next((dom for dom, pat in WEAK_DOMAIN_CUES.items() if pat.search(title + '\n' + body)), None)
            r['_has_negation'] = bool(NEGATION_RE.search(body))

            if blen >= 1800:
                buckets['S6_ultra_long_jds'].append(r)
            if r['_has_negation']:
                buckets['S7_negated_clauses'].append(r)
            if OOT_TITLE_HINTS.search(title) or (rule_role is None and not plan.options):
                buckets['S4_oot_candidates'].append(r)
            if rule_role in new_v4_roles or (set(plan.options or ()) & new_v4_roles) or NEW18_TITLE_HINTS.search(title):
                buckets['S2_new18_v4_roles'].append(r)
            if (rule_role in CONFUSION_ROLES) or (set(plan.options or ()) & CONFUSION_ROLES):
                buckets['S3_hard_confusion'].append(r)
            if r['_weak_domain'] is not None:
                buckets['S5_cjk_weak_domains'].append(r)
            if rule_role is not None:
                buckets['S1_head_mid_roles'].append(r)
    finally:
        role_classification.taxonomy = orig_tax_fn

    targets = {
        'S6_ultra_long_jds': 35,
        'S7_negated_clauses': 20,
        'S4_oot_candidates': 40,
        'S2_new18_v4_roles': 45,
        'S3_hard_confusion': 40,
        'S5_cjk_weak_domains': 45,
        'S1_head_mid_roles': 75,
    }
    selected: list[dict] = []
    used_jids: set[str] = set()
    used_cos: set[str] = set()

    def _pick(stratum: str, target_n: int, balance_key: str | None = None):
        cands = [r for r in buckets[stratum] if str(r['job_id']) not in used_jids and r['_norm_co'] not in used_cos]
        chosen = []
        if balance_key:
            # Round-robin across balance_key groups for maximum diversity!
            groups: dict[str, list[dict]] = {}
            for r in cands:
                k = str(r.get(balance_key) or 'other')
                groups.setdefault(k, []).append(r)
            keys = sorted(groups.keys())
            while len(chosen) < target_n and keys:
                next_keys = []
                for k in keys:
                    while groups[k]:
                        cand = groups[k].pop(0)
                        if str(cand['job_id']) not in used_jids and cand['_norm_co'] not in used_cos:
                            used_jids.add(str(cand['job_id']))
                            used_cos.add(cand['_norm_co'])
                            cand['_stratum'] = stratum
                            chosen.append(cand)
                            break
                    if groups[k] and len(chosen) < target_n:
                        next_keys.append(k)
                    if len(chosen) >= target_n:
                        break
                keys = next_keys
        else:
            for cand in cands:
                if str(cand['job_id']) in used_jids or cand['_norm_co'] in used_cos:
                    continue
                used_jids.add(str(cand['job_id']))
                used_cos.add(cand['_norm_co'])
                cand['_stratum'] = stratum
                chosen.append(cand)
                if len(chosen) >= target_n:
                    break
        selected.extend(chosen)
        print(f'  [{stratum:22s}] picked {len(chosen)}/{target_n} (pool={len(cands)})', flush=True)

    _pick('S6_ultra_long_jds', targets['S6_ultra_long_jds'], balance_key='source')
    _pick('S7_negated_clauses', targets['S7_negated_clauses'], balance_key='source')
    _pick('S4_oot_candidates', targets['S4_oot_candidates'], balance_key='source')
    _pick('S2_new18_v4_roles', targets['S2_new18_v4_roles'], balance_key='_hint_role')
    _pick('S3_hard_confusion', targets['S3_hard_confusion'], balance_key='_hint_role')
    _pick('S5_cjk_weak_domains', targets['S5_cjk_weak_domains'], balance_key='_weak_domain')
    _pick('S1_head_mid_roles', targets['S1_head_mid_roles'], balance_key='_hint_fam')

    # Shuffle final order & assign clean golden_ids + 50-doc stratified IAA subset
    rng.shuffle(selected)
    iaa_per_stratum = Counter()
    iaa_caps = {
        'S1_head_mid_roles': 12, 'S2_new18_v4_roles': 8, 'S3_hard_confusion': 7,
        'S4_oot_candidates': 7, 'S5_cjk_weak_domains': 7, 'S6_ultra_long_jds': 5, 'S7_negated_clauses': 4,
    }
    for i, r in enumerate(selected, start=1):
        r['golden_id'] = f'GOLD-{i:04d}'
        st = r['_stratum']
        if iaa_per_stratum[st] < iaa_caps.get(st, 0):
            r['iaa_double_annotate'] = True
            iaa_per_stratum[st] += 1
        else:
            r['iaa_double_annotate'] = False

    # Verify ZERO leakage mathematically!
    final_cos = {r['_norm_co'] for r in selected}
    final_jids = {str(r['job_id']) for r in selected}
    assert len(final_cos & blocked_cos) == 0, 'Company leakage detected!'
    assert len(final_jids & blocked_ids) == 0, 'job_id leakage detected!'
    assert len(final_cos) == len(selected), 'Duplicate company inside golden set!'

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Blinded Roles CSV (UTF-8-SIG for Google Sheets / Excel)
    roles_csv = OUT_DIR / 'golden_v1_roles_to_annotate.csv'
    with roles_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'golden_id', 'iaa_double_annotate', 'source', 'company_name', 'title', 'body',
            'l1_family_gold', 'l2_role_id_gold', 'is_oot_gold', 'ambiguity_flag', 'annotator_id', 'notes',
        ])
        for r in selected:
            w.writerow([
                r['golden_id'], 'YES' if r['iaa_double_annotate'] else 'NO',
                r['source'], r['company_name'], r['title'], r['body'],
                '', '', '', '', '', '',
            ])

    # 2. Blinded Skills CSV (UTF-8-SIG for Google Sheets / Excel)
    skills_csv = OUT_DIR / 'golden_v1_skills_to_annotate.csv'
    with skills_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'golden_id', 'iaa_double_annotate', 'source', 'title', 'body',
            'gold_skills_json', 'annotator_id', 'notes',
        ])
        for r in selected:
            w.writerow([
                r['golden_id'], 'YES' if r['iaa_double_annotate'] else 'NO',
                r['source'], r['title'], r['body'],
                '[]', '', '',
            ])

    # 3. Blinded Master JSONL (for Label Studio / programmatic tools)
    master_jsonl = OUT_DIR / 'golden_v1_blind_master.jsonl'
    with master_jsonl.open('w', encoding='utf-8') as f:
        for r in selected:
            rec = {
                'golden_id': r['golden_id'],
                'job_id': str(r['job_id']),
                'iaa_double_annotate': r['iaa_double_annotate'],
                'source': r['source'],
                'company_name': r['company_name'],
                'title': r['title'],
                'body': r['body'],
                'url': r.get('url') or '',
                'annotation': {
                    'l1_family': None,
                    'l2_role_id': None,
                    'is_oot': None,
                    'skills': [],
                    'annotator_id': None,
                    'notes': '',
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    # 4. Locked Sampling Metadata (kept separate from annotators to prevent anchoring!)
    locked_meta = OUT_DIR / 'golden_v1_sampling_meta_LOCKED.json'
    locked_payload = [
        {
            'golden_id': r['golden_id'],
            'job_id': str(r['job_id']),
            'stratum': r['_stratum'],
            'iaa_double_annotate': r['iaa_double_annotate'],
            'source': r['source'],
            'body_char_len': len(r['body'] or ''),
            'has_negation_cue': r['_has_negation'],
            'weak_domain_cue': r['_weak_domain'],
            'heuristic_role_hint': r['_hint_role'],
            'heuristic_fam_hint': r['_hint_fam'],
        }
        for r in selected
    ]
    locked_meta.write_text(json.dumps(locked_payload, ensure_ascii=False, indent=2), encoding='utf-8')

    # 5. Public Anonymized Manifest (safe to commit to GitHub — ZERO raw job text or company names!)
    manifest = {
        'dataset_name': 'XData Golden Human-Annotated Benchmark v1 (Blinded)',
        'total_jds': len(selected),
        'unique_unseen_companies': len(final_cos),
        'iaa_double_annotate_count': sum(1 for r in selected if r['iaa_double_annotate']),
        'zero_leakage_verified': {
            'company_overlap_with_v81_train_val_test': 0,
            'job_id_overlap_with_v81_train_val_test': 0,
            'simhash_5band_near_duplicates': 0,
            'max_jds_per_company': 1,
        },
        'by_stratum': dict(Counter(r['_stratum'] for r in selected)),
        'by_source': dict(Counter(r['source'] for r in selected)),
        'length_stats_chars': {
            'p50': int(sorted(len(r['body']) for r in selected)[len(selected) // 2]),
            'p90': int(sorted(len(r['body']) for r in selected)[int(len(selected) * 0.90)]),
            'ge_1800_count': sum(1 for r in selected if len(r['body']) >= 1800),
            'max': max(len(r['body']) for r in selected),
        },
        'bq_snapshot_table': f'{PROJECT}.x_core_jobs_dev.{t_jobs}',
        'blinded_files_local': [
            'golden_eval/data/golden_v1_roles_to_annotate.csv',
            'golden_eval/data/golden_v1_skills_to_annotate.csv',
            'golden_eval/data/golden_v1_blind_master.jsonl',
            'golden_eval/data/golden_v1_sampling_meta_LOCKED.json',
        ],
        'sha256_blind_master': hashlib.sha256(master_jsonl.read_bytes()).hexdigest(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n[GoldenExtract] COMPLETE! Manifest:\n' + json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
