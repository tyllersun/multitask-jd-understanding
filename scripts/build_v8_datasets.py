"""Build Leakage-Free, Company-Grouped, Near-Deduped V8 Datasets:
- data/roles_v8.jsonl (16 L1 / 81 L2 job-role-v4 + genuine v4 OOT)
- data/bodies_v8.jsonl (17-class canonical skill schema + Chinese 104 augmentation)
- data/approved_skill_lexicon_v8.json (cleaned 17-class lexicon, zero label drift)

Guarantees:
1. Exact + SimHash near-duplicate body deduplication across train/val/test.
2. Strict company_name group splitting (0% company overlap between train and val/test).
3. Unified 1-to-1 canonical skill category mapping (eliminating the 207 drifted terms).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from xdata_pipeline.cleaning import role_classification
from xdata_pipeline.cleaning.contracts import normalize

from infer import DEFAULT_LEXICON_JSON
from train_mac import DATA_DIR, load_jsonl
from v8_taxonomy_v4 import (
    NATURAL_LANGUAGE_TERMS,
    PROGRAMMING_LANGUAGE_TERMS,
    SKILL_CATEGORIES_V8,
    write_v4_draft_files,
)

SKILL_CANON_PATH = DATA_DIR / 'v8_skill_canonical_map.json'
ZH_104_SKILLS_PATH = DATA_DIR / 'v8_chinese_104_skills.jsonl'
V81_SKILLS_PATH = DATA_DIR / 'v81_skills_expanded.jsonl'
V4_ROLES_CURATED_PATH = DATA_DIR / 'v8_new_roles_curated.jsonl'
V81_ROLES_PATH = DATA_DIR / 'v81_roles_expanded.jsonl'
SKILL_ALIASES_CSV = PIPELINES_ROOT / 'dbt/seeds/skill_aliases.csv'

ROLES_V8_PATH = DATA_DIR / 'roles_v8.jsonl'
BODIES_V8_PATH = DATA_DIR / 'bodies_v8.jsonl'
LEXICON_V8_PATH = DATA_DIR / 'approved_skill_lexicon_v8.json'

_WS_PUNCT = re.compile(r'[\s\W_]+', re.UNICODE)


def _norm_company(name: str | None) -> str:
    s = normalize(name or '')
    if not s:
        return ''
    s = re.sub(r'(股份有限公司|有限公司|企業社|工作室|科技|co\.?,?\s*ltd\.?|inc\.?|corp\.?)$', '', s).strip()
    return s


def _simhash64(text: str) -> int:
    """Fast 64-bit character 4-gram SimHash for near-duplicate job body detection."""
    clean = _WS_PUNCT.sub('', normalize(text or ''))
    if len(clean) < 20:
        return int(hashlib.md5(clean.encode()).hexdigest()[:16], 16)
    v = [0] * 64
    grams = Counter(clean[i:i + 4] for i in range(len(clean) - 3))
    for gram, count in grams.items():
        h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest())
        for b in range(64):
            v[b] += count if (h >> b) & 1 else -count
    out = 0
    for b in range(64):
        if v[b] > 0:
            out |= (1 << b)
    return out


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _bands(value: int, max_hamming: int = 4):
    shift = 0
    bands = max_hamming + 1
    for band in range(bands):
        width = 64 // bands + (band < 64 % bands)
        yield band, (value >> shift) & ((1 << width) - 1)
        shift += width


def _joint_splits(roles: list[dict], bodies: list[dict]) -> None:
    rows = [*roles, *bodies]
    parents = list(range(len(rows)))
    anchors = {}
    buckets = defaultdict(dict)

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        a, b = root(i), root(j)
        parents[max(a, b)] = min(a, b)

    row_keys = []
    for i, row in enumerate(rows):
        raw = row.get('body') or ''
        clean = _WS_PUNCT.sub('', normalize(raw))
        keys = []
        if company := _norm_company(row.get('company_name')):
            keys.append('company:' + company)
        if job := row.get('job_id'):
            keys.append('job:' + job)
        if len(clean) >= 20:
            keys.append('body:' + hashlib.sha256(clean.encode()).hexdigest())
        for key in keys:
            union(i, anchors.setdefault(key, i))
        if len(clean) >= 120:
            fingerprint = _simhash64(raw)
            for band in _bands(fingerprint):
                for prev, prev_index in buckets[band].items():
                    if _hamming(fingerprint, prev) <= 4:
                        union(i, prev_index)
                buckets[band].setdefault(fingerprint, i)
        row_keys.append(keys or ['title:' + normalize(row.get('title') or '')])

    group_keys = {}
    for i, keys in enumerate(row_keys):
        key = min(keys)
        group = root(i)
        group_keys[group] = min(group_keys.get(group, key), key)
    for i, row in enumerate(rows):
        row['split'] = _company_group_split('', group_keys[root(i)])


def _near_dedup_rows(rows: list[dict], *, max_hamming: int = 4) -> list[dict]:
    """Deduplicate exact normalized bodies + near-duplicate bodies via SimHash LSH."""
    seen_exact: set[tuple[str, str]] = set()
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    kept: list[dict] = []
    dup_exact = dup_near = 0

    for r in rows:
        body = (r.get('body') or '').strip()
        key_exact = (normalize(r.get('title') or ''), _WS_PUNCT.sub('', normalize(body)))
        if key_exact in seen_exact:
            dup_exact += 1
            continue
        sh = _simhash64(body)
        is_near = False
        if len(body) >= 120:
            for bkey in _bands(sh, max_hamming):
                for prev in buckets[bkey]:
                    if _hamming(sh, prev) <= max_hamming:
                        is_near = True
                        break
                if is_near:
                    break
        if is_near:
            dup_near += 1
            continue
        seen_exact.add(key_exact)
        if len(body) >= 120:
            for bkey in _bands(sh, max_hamming):
                buckets[bkey].append(sh)
        kept.append(r)
    print(f'  [Dedup] in={len(rows)} -> kept={len(kept)} (exact_dups={dup_exact}, near_dups={dup_near})', flush=True)
    return kept


def _company_group_split(company_key: str, fallback_key: str) -> str:
    """Deterministic 80/10/10 group split by normalized company (0% company overlap across splits)."""
    k = f'co:{company_key}' if company_key else f'doc:{fallback_key}'
    bucket = int(hashlib.md5(k.encode()).hexdigest()[:6], 16) % 100
    if bucket < 10:
        return 'test'
    if bucket < 20:
        return 'val'
    return 'train'


def _canonical_skill_cat(term: str, old_cat: str, canon_map: dict[str, str]) -> str:
    nt = normalize(term)
    if nt in canon_map and canon_map[nt] in SKILL_CATEGORIES_V8:
        return canon_map[nt]
    if nt in NATURAL_LANGUAGE_TERMS:
        return 'natural_language'
    if nt in PROGRAMMING_LANGUAGE_TERMS:
        return 'programming_language'
    if old_cat == 'language':
        # Heuristic fallback: non-ASCII or contains '文'/'語' -> natural_language, else programming_language
        if any(ord(ch) > 127 for ch in nt) or any(w in nt for w in ('english', 'chinese', 'japanese', 'korean', 'language', 'fluent', 'speaking', 'writing')):
            return 'natural_language'
        return 'programming_language'
    return old_cat if old_cat in SKILL_CATEGORIES_V8 else 'other'


def build_v8_lexicon(canon_map: dict[str, str]) -> dict:
    old_lex = json.loads(DEFAULT_LEXICON_JSON.read_text(encoding='utf-8')) if DEFAULT_LEXICON_JSON.exists() else {}
    pos_new: dict[str, dict] = {}
    for term, meta in (old_lex.get('positive_skills') or {}).items():
        nt = normalize(term)
        if not nt:
            continue
        old_c = (meta.get('skill_category') or 'other').strip()
        pos_new[nt] = {
            'canonical_name': meta.get('canonical_name') or term,
            'skill_category': _canonical_skill_cat(nt, old_c, canon_map),
        }
    if SKILL_ALIASES_CSV.exists():
        with SKILL_ALIASES_CSV.open(encoding='utf-8') as f:
            for row in csv.DictReader(f):
                nt = normalize(row['alias'])
                if not nt:
                    continue
                pos_new[nt] = {
                    'canonical_name': row['canonical_name'],
                    'skill_category': _canonical_skill_cat(nt, (row.get('skill_category') or 'other').strip(), canon_map),
                }
    # Also add any high-confidence canonicalized terms from canon_map
    for nt, cat in canon_map.items():
        if nt and cat in SKILL_CATEGORIES_V8 and nt not in pos_new:
            pos_new[nt] = {'canonical_name': nt, 'skill_category': cat}

    excl = sorted(t for t in set(old_lex.get('excluded_non_skills') or ()) if t not in pos_new)
    payload = {'positive_skills': pos_new, 'excluded_non_skills': excl}
    LEXICON_V8_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    cat_c = Counter(v['skill_category'] for v in pos_new.values())
    print(f'[LexiconV8] positive={len(pos_new)}, excluded={len(excl)} -> {LEXICON_V8_PATH.name}')
    print('  Lexicon 17-cat counts:', cat_c.most_common())
    return payload


def build_v8_bodies(canon_map: dict[str, str]):
    print('\n[BuildBodiesV8] Merging bodies_stratified + v8_chinese_104_skills + v81_skills_expanded with canonical 17-class map & company-group split...', flush=True)
    base_rows = load_jsonl(DATA_DIR / 'bodies_stratified.jsonl')
    aug_rows = load_jsonl(ZH_104_SKILLS_PATH) if ZH_104_SKILLS_PATH.exists() else []
    v81_rows = load_jsonl(V81_SKILLS_PATH) if V81_SKILLS_PATH.exists() else []
    print(f'  Loaded base_bodies={len(base_rows)}, aug_zh104={len(aug_rows)}, v81_expanded={len(v81_rows)}', flush=True)

    # Preserve existing lockbox test body hashes? NO — let's build a clean company-grouped split AND tag original lockbox test hashes
    orig_test_hashes = {r['body_hash'] for r in base_rows if r.get('split') == 'test' and r.get('body_hash')}

    merged_raw = []
    seen_bh = set()
    for r in base_rows + aug_rows + v81_rows:
        bh = r.get('body_hash') or hashlib.sha256((r.get('body') or '').encode()).hexdigest()
        if bh in seen_bh:
            continue
        seen_bh.add(bh)
        new_skills = []
        for sp in (r.get('skills') or ()):
            term = (sp.get('term') or '').strip()
            if not term:
                continue
            asrt = sp.get('assertion') or 'mentioned'
            old_c = sp.get('skill_category') or 'other'
            new_c = _canonical_skill_cat(term, old_c, canon_map)
            new_skills.append({
                'term': term,
                'skill_category': new_c,
                'assertion': asrt,
                'evidence_type': sp.get('evidence_type') or 'llm_extracted',
            })
        merged_raw.append({
            'body_hash': bh,
            'source': r.get('source') or 'unknown',
            'title': r.get('title') or '',
            'company_name': r.get('company_name') or '',
            'body': r.get('body') or '',
            'skills': new_skills,
            'is_orig_lockbox_test': bh in orig_test_hashes,
            'augmentation_source': r.get('augmentation_source') or 'base',
        })

    deduped = _near_dedup_rows(merged_raw)

    return deduped


def write_v8_bodies(deduped):
    split_counts = Counter()
    co_by_split: dict[str, set[str]] = defaultdict(set)
    cat_counts = Counter()
    ascii_spans = cjk_spans = 0
    src_counts = Counter()

    with BODIES_V8_PATH.open('w', encoding='utf-8') as fout:
        for r in deduped:
            co_norm = _norm_company(r.get('company_name'))
            sp = r['split']
            split_counts[sp] += 1
            if co_norm:
                co_by_split[sp].add(co_norm)
            src_counts[(sp, r['source'])] += 1
            for s in r['skills']:
                if s['assertion'] != 'negated':
                    cat_counts[s['skill_category']] += 1
                    if all(ord(ch) < 128 for ch in s['term']):
                        ascii_spans += 1
                    else:
                        cjk_spans += 1
            fout.write(json.dumps(r, ensure_ascii=False) + '\n')

    overlap_tr_te = len(co_by_split['train'] & co_by_split['test'])
    overlap_tr_va = len(co_by_split['train'] & co_by_split['val'])
    tot_sp = max(1, ascii_spans + cjk_spans)
    print(f'[BuildBodiesV8] DONE -> {BODIES_V8_PATH.name} | splits={dict(split_counts)}', flush=True)
    print(f'  Company leakage audit: train∩test={overlap_tr_te}, train∩val={overlap_tr_va} (MUST BE 0)', flush=True)
    print(f'  Script share: ASCII={ascii_spans/tot_sp:.1%}, CJK/mixed={cjk_spans/tot_sp:.1%} (up from 21.2% in v6/v7)', flush=True)
    print('  17-cat span counts:', cat_counts.most_common(), flush=True)


def build_v8_roles():
    print('\n[BuildRolesV8] Merging roles_stratified_v6 + v8_new_roles_curated under job-role-v4 (16 L1 / 81 L2)...', flush=True)
    v4_json_path, _ = write_v4_draft_files(DATA_DIR)
    v4_data = json.loads(v4_json_path.read_text(encoding='utf-8'))
    v4_idx = role_classification.build_taxonomy(v4_data)

    base_v6 = load_jsonl(DATA_DIR / 'roles_stratified_v6.jsonl')
    curated_v4 = load_jsonl(V4_ROLES_CURATED_PATH) if V4_ROLES_CURATED_PATH.exists() else []
    expanded_v81 = load_jsonl(V81_ROLES_PATH) if V81_ROLES_PATH.exists() else []
    print(f'  Loaded base_roles_v6={len(base_v6)}, curated_v4={len(curated_v4)}, expanded_v81={len(expanded_v81)}', flush=True)

    # Upgrade any old v6 'unknown' rows that now unambiguously match one of the 18 new job-role-v4 title rules!
    upgraded_old_oot = 0
    dropped_stale_oot = 0
    combined: list[dict] = []
    seen_jids: set[str] = set()

    # Curated v4 & v8.1 expanded rows take precedence (labeled directly against job-role-v4)
    for r in curated_v4 + expanded_v81:
        jid = str(r.get('job_id') or '')
        if jid and jid in seen_jids:
            continue
        if jid:
            seen_jids.add(jid)
        rid = r['role_id']
        if rid != 'unknown' and rid not in v4_idx.families:
            continue
        combined.append({
            'job_id': jid,
            'source': r.get('source') or 'unknown',
            'title': r.get('title') or '',
            'company_name': r.get('company_name') or '',
            'body': r.get('body') or '',
            'role_id': rid,
            'role_family': 'unknown' if rid == 'unknown' else v4_idx.families[rid],
            'role_classification_source': r.get('role_classification_source') or 'v4_curated',
            'teacher_confidence': float(r.get('teacher_confidence') or 1.0),
            'is_synthetic': bool(r.get('is_synthetic', False)),
        })

    v3_csv = DATA_DIR / 'job_role_taxonomy_v3.csv'
    if v3_csv.exists():
        with v3_csv.open(encoding='utf-8') as f:
            v3_roles = {row['role_id'].strip() for row in csv.DictReader(f) if row.get('role_id')}
    else:
        base_v3 = json.loads((PIPELINES_ROOT / 'config/job-role-taxonomy.json').read_text(encoding='utf-8'))
        v3_roles = {rid for f in base_v3['families'].values() for rid in f['roles']}
    new_v4_roles = set(v4_idx.families.keys()) - v3_roles

    orig_tax_fn = role_classification.taxonomy
    role_classification.taxonomy = lambda: v4_idx
    try:
        for r in base_v6:
            jid = str(r.get('job_id') or '')
            if jid and jid in seen_jids:
                continue
            if jid:
                seen_jids.add(jid)
            rid = r['role_id']
            fam = r['role_family']
            src = r.get('role_classification_source') or ''
            if rid == 'unknown':
                # Re-check against job-role-v4: if it matches a new role clearly, upgrade; if candidate options strongly hit a new role, drop stale v3 unknown so we don't poison v4!
                plan = role_classification.plan(r.get('title') or '', r.get('body') or '')
                if plan.role in new_v4_roles:
                    rid = plan.role
                    fam = v4_idx.families[rid]
                    src = 'v4_upgraded_from_v6_oot'
                    upgraded_old_oot += 1
                elif plan.role is None and any(opt in new_v4_roles for opt in (plan.options or ())):
                    # Stale v3 OOT that might actually belong to one of the 18 new v4 roles -> drop instead of falsely training as OOT!
                    dropped_stale_oot += 1
                    continue
            elif rid not in v4_idx.families:
                continue
            else:
                fam = v4_idx.families[rid]

            combined.append({
                'job_id': jid,
                'source': r.get('source') or 'unknown',
                'title': r.get('title') or '',
                'company_name': r.get('company_name') or '',
                'body': r.get('body') or '',
                'role_id': rid,
                'role_family': fam,
                'role_classification_source': src,
                'teacher_confidence': float(r.get('teacher_confidence') or 1.0),
                'is_synthetic': bool(r.get('is_synthetic', False)),
            })
    finally:
        role_classification.taxonomy = orig_tax_fn

    print(f'  Reconciled old v6 OOT against v4: upgraded_to_new_role={upgraded_old_oot}, dropped_stale_ambiguous_oot={dropped_stale_oot}', flush=True)
    deduped = _near_dedup_rows(combined)

    return deduped, new_v4_roles


def write_v8_roles(deduped, new_v4_roles):
    split_counts = Counter()
    co_by_split: dict[str, set[str]] = defaultdict(set)

    with ROLES_V8_PATH.open('w', encoding='utf-8') as fout:
        for r in deduped:
            co_norm = _norm_company(r.get('company_name'))
            sp = r['split']
            split_counts[sp] += 1
            if co_norm:
                co_by_split[sp].add(co_norm)
            fout.write(json.dumps(r, ensure_ascii=False) + '\n')

    tr_roles = Counter(r['role_id'] for r in deduped if r['split'] == 'train')
    missing_new = [nr for nr in sorted(new_v4_roles) if tr_roles[nr] < 10]
    print(f'[BuildRolesV8] DONE -> {ROLES_V8_PATH.name} | splits={dict(split_counts)} | unique_roles_in_train={len(tr_roles)}', flush=True)
    print(f'  Company leakage audit (labeled companies): train∩test={len(co_by_split["train"] & co_by_split["test"])}', flush=True)
    print(f'  New v4 roles train counts: { {nr: tr_roles[nr] for nr in sorted(new_v4_roles)} }', flush=True)
    if missing_new:
        print(f'  [WARN] New roles with <10 train samples: {missing_new}', flush=True)


def main():
    canon_map = json.loads(SKILL_CANON_PATH.read_text(encoding='utf-8')) if SKILL_CANON_PATH.exists() else {}
    print(f'[BuildV8Datasets] Loaded {len(canon_map)} canonical skill mappings from {SKILL_CANON_PATH.name}', flush=True)
    build_v8_lexicon(canon_map)
    bodies = build_v8_bodies(canon_map)
    roles, new_roles = build_v8_roles()
    _joint_splits(roles, bodies)
    write_v8_bodies(bodies)
    write_v8_roles(roles, new_roles)


if __name__ == '__main__':
    main()
