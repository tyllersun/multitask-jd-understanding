"""Extract a 2,000-JD High-ROI Human-Annotation TRAINING Dataset from BigQuery.

Targeted strictly at the 6 empirically proven highest-impact weaknesses of XData V8.1 & V9:
  T1_cjk_weak_domains  (n=550, P0): finance_legal, healthcare_clinical, construction_mep, business (CJK)
  T2_oot_and_border    (n=300, P0): true V4 OOT + ambiguous near-OOT boundary JDs
  T3_hard_confusion    (n=350, P1): hard sibling role confusion pairs (BE/FS, PM/PjM, DA/DE/DS/ML, DevOps/SRE, etc.)
  T4_tail_and_new18    (n=300, P1): underrepresented V4 tail roles & New-18 promoted roles
  T5_ultra_long_jds    (n=250, P2): >=1,800 chars (>4 windows) bilingual & CJK ultra-long JDs for V9 SP-DyChunk
  T6_negation_assert   (n=250, P2): explicit negation / required-vs-preferred assertion contrast JDs

Zero-Leakage & Hygiene Guarantees:
  1. ZERO company overlap with ANY val, test, OR Golden Eval v1 company!
  2. ZERO job_id overlap with existing train/val/test/golden (never re-annotate already labeled jobs).
  3. ZERO 5-band full-text SimHash near-duplicates against val/test/golden/train or within batch.
  4. Max 2 JDs per company (maximizes company & template diversity).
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
from build_v8_datasets import _bands, _simhash64
from curate_v81_expand import PROJECT, _latest_bq_table, _norm_company
from model import load_taxonomy_vocab
from train_mac import DATA_DIR, load_jsonl
from train_v8 import BODIES_V8_PATH, CONFUSION_ROLES, ROLES_V8_PATH, V3_TAX_CSV_PATH, V4_TAX_CSV_PATH

_HERE = Path(__file__).resolve().parent
GOLDEN_MASTER_PATH = _HERE / 'data' / 'golden_v1_blind_master.jsonl'
OUT_DIR = _HERE / 'data' / 'human_train_v1'
MANIFEST_PATH = _HERE / 'human_train_v1_manifest.json'

NEGATION_ASSERT_RE = re.compile(
    r'(無經驗可|不限經驗|不需具備|無須具備|無需具備|非必要|免經驗|免證照|不限科系|尤佳|優先錄取|加分條件|bonus|nice\s+to\s+have|preferred|not\s+required)',
    re.IGNORECASE,
)
STRICT_NEG_RE = re.compile(
    r'(無經驗可|不限經驗|不需具備|無須具備|無需具備|非必要|免經驗|免證照|不限科系|no\s+prior\s+experience|not\s+required)',
    re.IGNORECASE,
)
WEAK_DOMAIN_CUES = {
    'finance_legal': re.compile(r'(會計師|審計|稅務|營所稅|營業稅|IFRS|財務報表|成本會計|法務|契約審閱|智慧財產|專利|投信|券商|風控|稽核|精算|合規|KYC|AML)'),
    'healthcare_clinical': re.compile(r'(護理師|護士|藥師|醫師|復健|物理治療|職能治療|臨床|病歷|衛教|醫檢|牙醫|長照|照服員|ACLS|BLS|診所|醫院)'),
    'construction_mep': re.compile(r'(水電|機電|HVAC|空調|消防|土木|結構技師|工地主任|工地監工|Revit|BIM|弱電|配電|營造|甲級電匠|乙級室內配線|職安|環安衛)'),
    'business': re.compile(r'(KPI|OKR|B2B|陌生開發|客戶維繫|通路開發|供應鏈|採購議價|進出口報關|SAP|ERP|專案管理|商業分析|預算編列|績效考核|薪資結算)'),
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


def _load_guards() -> tuple[set[str], set[str], dict[tuple[int, int], list[int]], Counter]:
    """Build strict holdout company blocklist (val + test + golden), existing job_id set, SimHash index, and train role counts."""
    blocked_holdout_cos: set[str] = set()
    existing_jids: set[str] = set()
    sim_buckets: dict[tuple[int, int], list[int]] = {}
    train_role_counts: Counter = Counter()

    for p in (ROLES_V8_PATH, BODIES_V8_PATH):
        if not p.exists():
            continue
        for r in load_jsonl(p):
            jid = str(r.get('job_id') or '')
            if jid:
                existing_jids.add(jid)
            sp = r.get('split')
            co = _norm_company(r.get('company_name'))
            if sp in ('val', 'test') and co:
                blocked_holdout_cos.add(co)
            if p == ROLES_V8_PATH and sp == 'train':
                train_role_counts[r.get('role_id') or 'unknown'] += 1
            h = _simhash64(f"{r.get('title') or ''}\n{r.get('body') or ''}")
            for b in _bands(h, max_hamming=4):
                sim_buckets.setdefault(b, []).append(h)

    if GOLDEN_MASTER_PATH.exists():
        for r in load_jsonl(GOLDEN_MASTER_PATH):
            jid = str(r.get('job_id') or '')
            if jid:
                existing_jids.add(jid)
            co = _norm_company(r.get('company_name'))
            if co:
                blocked_holdout_cos.add(co)
            h = _simhash64(f"{r.get('title') or ''}\n{r.get('body') or ''}")
            for b in _bands(h, max_hamming=4):
                sim_buckets.setdefault(b, []).append(h)

    return blocked_holdout_cos, existing_jids, sim_buckets, train_role_counts


def _is_near_dup(text: str, sim_buckets: dict[tuple[int, int], list[int]], max_hamming: int = 4) -> tuple[bool, int]:
    h = _simhash64(text)
    seen = set()
    for b in _bands(h, max_hamming=max_hamming):
        for other in sim_buckets.get(b, ()):
            if other in seen:
                continue
            seen.add(other)
            if (h ^ other).bit_count() <= max_hamming:
                return True, h
    return False, h


def _register_simhash(h: int, sim_buckets: dict[tuple[int, int], list[int]]):
    for b in _bands(h, max_hamming=4):
        sim_buckets.setdefault(b, []).append(h)


def main():
    rng = random.Random(20281121)
    v3_vocab = load_taxonomy_vocab(V3_TAX_CSV_PATH)
    v4_vocab = load_taxonomy_vocab(V4_TAX_CSV_PATH)
    new_v4_roles = set(v4_vocab['l2_labels']) - set(v3_vocab['l2_labels'])

    v4_data = json.loads((DATA_DIR / 'job-role-taxonomy-v4.json').read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)
    orig_tax_fn = role_classification.taxonomy
    role_classification.taxonomy = lambda: v4_idx

    print('[HumanTrainExtract] Loading strict holdout company guards (val + test + Golden v1) & SimHash index...', flush=True)
    blocked_holdout_cos, existing_jids, sim_buckets, train_role_counts = _load_guards()
    tail_roles = {rid for rid in v4_vocab['l2_labels'] if train_role_counts.get(rid, 0) < 180} | new_v4_roles
    print(f'  Holdout blocked companies: {len(blocked_holdout_cos)}, existing job_ids: {len(existing_jids)}, tail+new18 roles: {len(tail_roles)}', flush=True)

    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    print(f'[HumanTrainExtract] Querying fresh candidate pool from {PROJECT}.x_core_jobs_dev.{t_jobs}...', flush=True)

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
      WHERE co_rn <= 2 AND source IN ('104', '1111', 'cake', 'yourator', 'taiwanjobs', 'linkedin')
      ORDER BY CASE WHEN source IN ('taiwanjobs', 'yourator', 'cake', 'linkedin') THEN 0 ELSE 1 END, FARM_FINGERPRINT(job_id)
      LIMIT 32000
    )
    UNION ALL
    (
      SELECT job_id, source, title, company_name, body, body_len
      FROM dedup
      WHERE co_rn <= 2 AND body_len >= 1800
      ORDER BY FARM_FINGERPRINT(job_id)
      LIMIT 4000
    )
    """
    raw_pool = [dict(r) for r in client.query(sql).result()]
    print(f'  Fetched {len(raw_pool)} raw BQ candidates', flush=True)

    clean_pool = []
    seen_jids = set(existing_jids)
    for r in raw_pool:
        jid = str(r['job_id'])
        co = _norm_company(r.get('company_name'))
        if not co or jid in seen_jids or co in blocked_holdout_cos:
            continue
        seen_jids.add(jid)
        r['_norm_co'] = co
        clean_pool.append(r)

    rng.shuffle(clean_pool)
    print(f'  After holdout-company & existing-id guard: {len(clean_pool)} eligible candidates', flush=True)

    buckets: dict[str, list[dict]] = {
        'T1_cjk_weak_domains': [],
        'T2_oot_and_border': [],
        'T3_hard_confusion': [],
        'T4_tail_and_new18': [],
        'T5_ultra_long_jds': [],
        'T6_negation_assert': [],
    }
    try:
        for r in clean_pool:
            title = r['title'] or ''
            body = r['body'] or ''
            blen = len(body)
            plan = role_classification.plan(title, body)
            rule_role = plan.role
            opts = set(plan.options or ())
            r['_rule_role'] = rule_role
            r['_opts'] = sorted(opts)
            r['_weak_domain'] = next((dom for dom, pat in WEAK_DOMAIN_CUES.items() if pat.search(title + '\n' + body)), None)

            if r['_weak_domain'] is not None:
                buckets['T1_cjk_weak_domains'].append(r)
            if OOT_TITLE_HINTS.search(title) or (rule_role is None and not opts):
                buckets['T2_oot_and_border'].append(r)
            if (rule_role in CONFUSION_ROLES) or (opts & CONFUSION_ROLES):
                buckets['T3_hard_confusion'].append(r)
            if (rule_role in tail_roles) or (opts & tail_roles) or NEW18_TITLE_HINTS.search(title):
                buckets['T4_tail_and_new18'].append(r)
            if blen >= 1800:
                buckets['T5_ultra_long_jds'].append(r)
            if STRICT_NEG_RE.search(body) or (NEGATION_ASSERT_RE.search(body) and len(NEGATION_ASSERT_RE.findall(body)) >= 2):
                buckets['T6_negation_assert'].append(r)
    finally:
        role_classification.taxonomy = orig_tax_fn

    targets = [
        ('T1_cjk_weak_domains', 550, 'P0_Critical', '_weak_domain', '重點補強中文弱勢領域技能 (finance_legal / healthcare_clinical / construction_mep / business)'),
        ('T2_oot_and_border', 300, 'P0_Critical', 'source', '重點補強嚴格 V4 OOT 與分類邊界樣本，強化 24 球面原型與 OSR 偵測'),
        ('T3_hard_confusion', 350, 'P1_High', '_rule_role', '重點解決高混淆兄弟職類 (BE/FS, PM/PjM, DA/DE/DS/ML, DevOps/SRE, UI/UX 等)'),
        ('T4_tail_and_new18', 300, 'P1_High', '_rule_role', '重點補強 V4 新晉升 18 職類與低頻長尾職類'),
        ('T5_ultra_long_jds', 250, 'P2_Medium', 'source', '重點補強 >=1,800 字元超長雙語/中文 JD，強化 V9 SP-DyChunk 多窗跨頁理解'),
        ('T6_negation_assert', 250, 'P2_Medium', 'source', '重點補強否定排除句 (無經驗可/不需具備/非必要) 與 required/preferred 語氣對比'),
    ]

    selected: list[dict] = []
    used_jids: set[str] = set()
    co_counts: Counter = Counter()

    for bucket_name, target_n, priority, balance_key, rationale in targets:
        cands = [r for r in buckets[bucket_name] if str(r['job_id']) not in used_jids and co_counts[r['_norm_co']] < 2]
        groups: dict[str, list[dict]] = {}
        for r in cands:
            k = str(r.get(balance_key) or 'other')
            groups.setdefault(k, []).append(r)
        keys = sorted(groups.keys())
        chosen = []
        while len(chosen) < target_n and keys:
            nxt_keys = []
            for k in keys:
                while groups[k]:
                    cand = groups[k].pop(0)
                    jid = str(cand['job_id'])
                    co = cand['_norm_co']
                    if jid in used_jids or co_counts[co] >= 2:
                        continue
                    is_dup, h = _is_near_dup(f"{cand['title']}\n{cand['body']}", sim_buckets)
                    if is_dup:
                        continue
                    _register_simhash(h, sim_buckets)
                    used_jids.add(jid)
                    co_counts[co] += 1
                    cand['_bucket'] = bucket_name
                    cand['_priority'] = priority
                    cand['_rationale'] = rationale
                    chosen.append(cand)
                    break
                if groups[k] and len(chosen) < target_n:
                    nxt_keys.append(k)
                if len(chosen) >= target_n:
                    break
            keys = nxt_keys
        selected.extend(chosen)
        print(f'  [{bucket_name:22s}] ({priority:11s}) picked {len(chosen)}/{target_n} (pool={len(cands)})', flush=True)

    # Sort cleanly by Priority (P0 -> P1 -> P2), shuffled within each priority tier
    by_prio = {'P0_Critical': [], 'P1_High': [], 'P2_Medium': []}
    for r in selected:
        by_prio[r['_priority']].append(r)
    ordered = []
    for pr in ('P0_Critical', 'P1_High', 'P2_Medium'):
        rng.shuffle(by_prio[pr])
        ordered.extend(by_prio[pr])

    for i, r in enumerate(ordered, start=1):
        r['train_item_id'] = f'TRN-{i:04d}'

    # Mathematical zero-leakage verification against val, test, AND Golden Eval v1!
    final_cos = {r['_norm_co'] for r in ordered}
    final_jids = {str(r['job_id']) for r in ordered}
    assert len(final_cos & blocked_holdout_cos) == 0, 'Holdout company leakage!'
    assert len(final_jids & existing_jids) == 0, 'Existing job_id overlap!'
    assert max(co_counts.values()) <= 2, 'Exceeded max 2 JDs per company!'

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Unified Training Annotation CSV (UTF-8-SIG for Google Sheets / Excel) — both Role & Skills in one streamlined table!
    all_csv = OUT_DIR / 'human_train_v1_all_2000.csv'
    with all_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'train_item_id', 'priority_tier', 'target_bucket', 'focus_domain_or_reason',
            'source', 'company_name', 'title', 'body',
            'l1_family_gold', 'l2_role_id_gold', 'is_oot_gold', 'gold_skills_json',
            'annotator_id', 'review_status', 'notes',
        ])
        for r in ordered:
            focus = r.get('_weak_domain') or r['_rationale']
            w.writerow([
                r['train_item_id'], r['_priority'], r['_bucket'], focus,
                r['source'], r['company_name'], r['title'], r['body'],
                '', '', '', '[]', '', 'TODO', '',
            ])

    # 2. Split by Priority Tier CSVs for easy team delegation (P0=850, P1=650, P2=500)
    tier_files = []
    for pr in ('P0_Critical', 'P1_High', 'P2_Medium'):
        p_csv = OUT_DIR / f'human_train_v1_{pr.lower()}.csv'
        tier_files.append(p_csv)
        with p_csv.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow([
                'train_item_id', 'priority_tier', 'target_bucket', 'focus_domain_or_reason',
                'source', 'company_name', 'title', 'body',
                'l1_family_gold', 'l2_role_id_gold', 'is_oot_gold', 'gold_skills_json',
                'annotator_id', 'review_status', 'notes',
            ])
            for r in by_prio[pr]:
                focus = r.get('_weak_domain') or r['_rationale']
                w.writerow([
                    r['train_item_id'], r['_priority'], r['_bucket'], focus,
                    r['source'], r['company_name'], r['title'], r['body'],
                    '', '', '', '[]', '', 'TODO', '',
                ])

    # 3. Label Studio / Programmatic Master JSONL
    master_jsonl = OUT_DIR / 'human_train_v1_master.jsonl'
    with master_jsonl.open('w', encoding='utf-8') as f:
        for r in ordered:
            rec = {
                'train_item_id': r['train_item_id'],
                'job_id': str(r['job_id']),
                'priority_tier': r['_priority'],
                'target_bucket': r['_bucket'],
                'focus_domain': r.get('_weak_domain'),
                'source': r['source'],
                'company_name': r['company_name'],
                'title': r['title'],
                'body': r['body'],
                'annotation': {'l1_family': None, 'l2_role_id': None, 'is_oot': None, 'skills': [], 'annotator_id': None, 'notes': ''},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    manifest = {
        'dataset_name': 'XData High-ROI Human-Annotation Training Queue v1',
        'total_jds': len(ordered),
        'unique_companies': len(final_cos),
        'max_jds_per_company': int(max(co_counts.values())),
        'zero_leakage_verified': {
            'company_overlap_with_val_test_and_golden_v1': 0,
            'job_id_overlap_with_all_existing_sets': 0,
            'simhash_5band_near_duplicates': 0,
        },
        'by_priority_tier': {pr: len(by_prio[pr]) for pr in ('P0_Critical', 'P1_High', 'P2_Medium')},
        'by_target_bucket': dict(Counter(r['_bucket'] for r in ordered)),
        'by_weak_domain_in_T1': dict(Counter(r['_weak_domain'] for r in ordered if r['_bucket'] == 'T1_cjk_weak_domains')),
        'by_source': dict(Counter(r['source'] for r in ordered)),
        'length_stats_chars': {
            'p50': int(sorted(len(r['body']) for r in ordered)[len(ordered) // 2]),
            'p90': int(sorted(len(r['body']) for r in ordered)[int(len(ordered) * 0.90)]),
            'ge_1800_count': sum(1 for r in ordered if len(r['body']) >= 1800),
            'max': max(len(r['body']) for r in ordered),
        },
        'bq_snapshot_table': f'{PROJECT}.x_core_jobs_dev.{t_jobs}',
        'sha256_master_jsonl': hashlib.sha256(master_jsonl.read_bytes()).hexdigest(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n[HumanTrainExtract] COMPLETE! Manifest:\n' + json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
