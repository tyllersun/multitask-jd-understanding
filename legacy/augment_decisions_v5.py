"""Leak-free augmentation of roles_stratified.jsonl from Gemini Decisions API backfill (v5)."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'legacy'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from infer import DEFAULT_TAXONOMY_CSV
from model import load_taxonomy_vocab


def _split_md5(key: str) -> str:
    bucket = int(hashlib.md5(key.encode()).hexdigest()[:4], 16) % 10
    return 'test' if bucket >= 8 else ('val' if bucket == 7 else 'train')

DATA_DIR = ROOT / 'data'
ROLES_PATH = DATA_DIR / 'roles_stratified.jsonl'
ROLES_BACKUP_V4 = DATA_DIR / 'roles_stratified_v4_backup.jsonl'
BACKFILL_PATH = DATA_DIR / 'decisions_backfill_v5.jsonl'
TEST_HOLDOUT_PATH = DATA_DIR / 'decisions_backfill_test_holdout.jsonl'


def main():
    vocab = load_taxonomy_vocab(DEFAULT_TAXONOMY_CSV)
    l2_to_family = vocab['role_to_family']

    if not ROLES_BACKUP_V4.exists():
        shutil.copy2(ROLES_PATH, ROLES_BACKUP_V4)
        print(f'[AugmentV5] Backed up v4 roles -> {ROLES_BACKUP_V4.name}')

    with ROLES_PATH.open(encoding='utf-8') as f:
        existing = [json.loads(line) for line in f if line.strip()]
    seen_ids = {r['job_id'] for r in existing}
    print(f'[AugmentV5] Loaded existing roles={len(existing)} (unique_ids={len(seen_ids)})')

    with BACKFILL_PATH.open(encoding='utf-8') as f:
        backfill_rows = [json.loads(line) for line in f if line.strip()]
    stats = Counter()
    added_rows = []
    test_holdout = []
    seen_test = set()

    for rec in backfill_rows:
        jid = rec.get('job_id')
        if not jid:
            continue
        ans = rec.get('answer')
        eff = rec.get('effective_confidence')
        if eff is None:
            continue
        split = _split_md5(jid)
        is_pos = (ans in l2_to_family) and (eff >= 0.90)
        is_oot = (ans == 'other') and (eff >= 0.85)
        if not (is_pos or is_oot):
            stats['skipped_low_conf_or_unknown'] += 1
            continue

        row = {
            'job_id': jid,
            'source': rec.get('source', 'unknown'),
            'title': rec['title'],
            'body': rec['body'][:4800],
            'role_id': ans if is_pos else 'unknown',
            'role_family': l2_to_family[ans] if is_pos else 'unknown',
            'role_classification_source': 'decisions_backfill_v5' if is_pos else 'decisions_oot_v5',
            'split': split,
            'is_synthetic': False,
        }
        if split == 'test':
            if jid not in seen_test:
                seen_test.add(jid)
                test_holdout.append(row)
                stats[f'test_holdout_{"pos" if is_pos else "oot"}'] += 1
            continue

        if jid in seen_ids:
            stats['skipped_duplicate_id'] += 1
            continue
        seen_ids.add(jid)
        added_rows.append(row)
        stats[f'added_{split}_{"pos" if is_pos else "oot"}'] += 1

    with ROLES_PATH.open('a', encoding='utf-8') as f:
        for r in added_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    with TEST_HOLDOUT_PATH.open('w', encoding='utf-8') as f:
        for r in test_holdout:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(
        f'[AugmentV5] Done | appended_train_val={len(added_rows)} | '
        f'test_holdout={len(test_holdout)} | total_roles={len(existing) + len(added_rows)} | '
        f'stats={dict(stats)}'
    )


if __name__ == '__main__':
    main()
