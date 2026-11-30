"""Backfill unresolved active full_description job roles via Gemini Decisions API (L0.5)."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from google.cloud import bigquery, storage
import requests

from xdata_pipeline.cleaning import candidates, decisions, role_classification, role_publication
from xdata_pipeline.cleaning.contracts import digest, input_key, normalize
from xdata_pipeline.cleaning.store import Cloud

PROJECT = 'x-data-510511'
OUT_JSONL = ROOT / 'data/decisions_backfill_v5.jsonl'
TARGET_CALLS = int(os.environ.get('BACKFILL_TARGET_CALLS', '3500'))
MAX_WORKERS = int(os.environ.get('BACKFILL_WORKERS', '8'))

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, 'session', None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


def _fetch_api_key() -> str:
    env_key = (os.environ.get('GEMINI_API_KEY') or '').strip()
    if env_key:
        return env_key
    key = subprocess.check_output(
        [
            'gcloud', 'secrets', 'versions', 'access', '1',
            '--secret=xdata-web-admin-gemini-api-key',
            f'--project={PROJECT}',
        ],
        text=True,
    ).strip()
    if not key:
        raise RuntimeError('Empty GEMINI_API_KEY from Secret Manager')
    return key


def _retrying_request(text: str, questions: dict, key: str):
    body = json.dumps({'model': decisions.MODEL, 'input': text, 'questions': questions}, ensure_ascii=False).encode()
    sess = _get_session()
    last_status = 0
    for attempt in range(5):
        try:
            resp = sess.post(
                'https://generativelanguage.googleapis.com/v1beta/decisions',
                data=body,
                headers={'Content-Type': 'application/json', 'x-goog-api-key': key},
                timeout=12,
                stream=True,
            )
            try:
                last_status = resp.status_code
                if resp.status_code == 200:
                    chunks = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=8192):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > 32768:
                            raise ValueError('Decisions response too large')
                        chunks.append(chunk)
                    return 200, json.loads(b''.join(chunks))
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                    delay = (0.6 * (2 ** attempt)) + random.uniform(0.0, 0.5)
                    time.sleep(delay)
                    continue
                return resp.status_code, None
            finally:
                resp.close()
        except requests.RequestException:
            if attempt < 4:
                time.sleep((0.6 * (2 ** attempt)) + random.uniform(0.0, 0.5))
                continue
            raise
    return last_status, None


def _query_candidates(bq_client: bigquery.Client, fetch_limit: int = 15000) -> list[dict]:
    title_key_expr = candidates._sql_cleaning_key('title', 'j.title')
    sql = f"""
    WITH base AS (
      SELECT
        j.source,
        j.job_id,
        j.title,
        j.body,
        j.last_seen_at,
        {title_key_expr} AS title_key,
        TO_HEX(SHA256(j.body)) AS body_hash
      FROM `{PROJECT}.x_serving_dev.v_jobs_current` j
      LEFT JOIN `{PROJECT}.x_serving_dev.v_job_role_classifications` r USING (job_id)
      WHERE j.still_listed = TRUE
        AND j.body_kind = 'full_description'
        AND COALESCE(r.role_classification_source, 'unknown') = 'unknown'
        AND NULLIF(TRIM(j.title), '') IS NOT NULL
        AND LENGTH(j.body) BETWEEN 1 AND 32000
    ),
    deduped AS (
      SELECT
        title_key,
        body_hash,
        ARRAY_AGG(STRUCT(source, job_id, title, body, last_seen_at) ORDER BY last_seen_at DESC, job_id LIMIT 1)[OFFSET(0)] AS sample,
        COUNT(*) AS frequency
      FROM base
      GROUP BY title_key, body_hash
    ),
    ranked AS (
      SELECT
        title_key,
        body_hash,
        sample.source AS source,
        sample.job_id AS job_id,
        sample.title AS title,
        sample.body AS body,
        frequency,
        ROW_NUMBER() OVER (PARTITION BY sample.source ORDER BY frequency DESC, sample.last_seen_at DESC, sample.job_id) AS source_rank
      FROM deduped
    )
    SELECT source, job_id, title, body, title_key, body_hash, frequency, source_rank
    FROM ranked
    ORDER BY source_rank, frequency DESC, job_id
    LIMIT {fetch_limit}
    """
    rows = list(bq_client.query(sql, location='asia-east1').result())
    return [dict(r) for r in rows]


def main():
    t0 = time.time()
    api_key = _fetch_api_key()
    bq = bigquery.Client(project=PROJECT)
    store = Cloud(storage.Client(project=PROJECT))

    # Install retry-safe, thread-local HTTP session into decisions module
    decisions.request = _retrying_request

    print('[Backfill] Reading existing GCS role-lookups/ to avoid duplicate work...', flush=True)
    existing_scopes = set()
    for _, stored in store.read_many(role_publication.PREFIX):
        row = (stored or {}).get('row', stored)
        if isinstance(row, dict) and row.get('scope'):
            existing_scopes.add(row['scope'])
    print(f'[Backfill] Existing role-lookups scopes={len(existing_scopes)}', flush=True)

    print('[Backfill] Querying BigQuery active unresolved full_description scopes...', flush=True)
    raw_rows = _query_candidates(bq, fetch_limit=16000)
    print(f'[Backfill] Fetched {len(raw_rows)} deduped BigQuery candidate scopes in {time.time() - t0:.1f}s', flush=True)

    eligible: list[tuple[dict, decisions.RoleSample]] = []
    skipped_existing = 0
    skipped_uneligible = 0
    for row in raw_rows:
        title = row['title']
        body = row['body']
        tk = input_key('title', title)
        bh = input_key('body', body)
        scope = f'{tk}.{bh}'
        if scope in existing_scopes:
            skipped_existing += 1
            continue
        plan = role_classification.plan(title, body)
        if plan.role is not None or not plan.evidence:
            skipped_uneligible += 1
            continue
        sample = decisions.RoleSample(
            item_key=bh,
            title_key=tk,
            job_id=row['job_id'],
            plan=plan,
            body_hash=bh,
            source_title=normalize(title),
        )
        eligible.append((row, sample))
        if len(eligible) >= TARGET_CALLS:
            break

    print(
        f'[Backfill] Selected {len(eligible)} eligible scopes '
        f'(skipped_existing={skipped_existing}, skipped_no_evidence_or_rule={skipped_uneligible}, '
        f'total_active_jobs_covered={sum(r["frequency"] for r, _ in eligible)})',
        flush=True,
    )

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    prior_done = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get('answer'):
                prior_done[rec['scope']] = rec

    lock = threading.Lock()
    stats = Counter()
    fatal_errors = []

    def process_one(pair: tuple[dict, decisions.RoleSample]):
        row, sample = pair
        scope = f'{sample.title_key}.{sample.body_hash}'
        if scope in prior_done and not (os.environ.get('BACKFILL_FORCE_REFRESH')):
            return prior_done[scope], True
        local_report = {
            'attempted': 0, 'completed': 0, 'input_tokens': 0, 'role_rules': 0,
            'role_abstained': 0, 'role_result_hits': 0, 'role_cache_hits': 0,
            'role_rule_or_unpublishable': 0,
        }
        decisions.observe_role(store, sample, api_key, local_report, publish_roles=True)

        text, questions = role_classification.role_request(sample.plan)
        fp = role_classification.request_fingerprint(text, questions)
        obs_rec, _ = store.read(decisions.PREFIX + fp + '.json')
        ans = ((obs_rec or {}).get('answers') or {}).get('role') or {}
        score = ans.get('score')
        conf = ans.get('confidence')
        answer = ans.get('answer')
        eff_conf = min(score, conf) if (score is not None and conf is not None) else None
        admitted = bool(
            answer
            and answer not in ('other', 'unknown')
            and eff_conf is not None
            and eff_conf >= role_publication.MIN_CONFIDENCE
        )
        out_rec = {
            'job_id': row['job_id'],
            'source': row['source'],
            'title': row['title'],
            'body': row['body'],
            'title_key': sample.title_key,
            'body_hash': sample.body_hash,
            'scope': scope,
            'frequency': int(row['frequency']),
            'options': list(sample.plan.options),
            'evidence': list(sample.plan.evidence),
            'answer': answer,
            'score': score,
            'confidence': conf,
            'effective_confidence': eff_conf,
            'admitted': admitted,
            'outcome': local_report.get('outcome'),
            'http_status': local_report.get('http_status'),
            'input_tokens': local_report.get('input_tokens', 0),
        }
        return out_rec, False

    out_mode = 'a' if prior_done else 'w'
    done_cnt = 0
    with OUT_JSONL.open(out_mode, encoding='utf-8') as f_out:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futs = [pool.submit(process_one, pair) for pair in eligible]
            for fut in as_completed(futs):
                rec, from_local = fut.result()
                done_cnt += 1
                with lock:
                    stats['total'] += 1
                    stats['local_skip'] += int(from_local)
                    stats['input_tokens'] += int(rec.get('input_tokens') or 0)
                    if rec.get('answer'):
                        stats['has_answer'] += 1
                        if rec.get('admitted'):
                            stats['admitted'] += 1
                            stats['admitted_jobs_covered'] += rec['frequency']
                        elif rec['answer'] == 'other':
                            stats['other'] += 1
                        elif rec['answer'] == 'unknown':
                            stats['unknown_ans'] += 1
                        else:
                            stats['low_conf'] += 1
                        if not from_local:
                            f_out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    else:
                        stats['failed'] += 1
                        if rec.get('outcome') == 'provider_error' and rec.get('http_status') in (400, 401, 403):
                            fatal_errors.append(rec.get('http_status'))
                    if done_cnt % 100 == 0 or done_cnt == len(eligible):
                        f_out.flush()
                        elapsed = time.time() - t0
                        print(
                            f'[Backfill] {done_cnt}/{len(eligible)} ({elapsed:.1f}s) | '
                            f'answered={stats["has_answer"]} admitted={stats["admitted"]} '
                            f'(jobs_cov={stats["admitted_jobs_covered"]}) '
                            f'other={stats["other"]} low_conf={stats["low_conf"]} '
                            f'failed={stats["failed"]} tokens={stats["input_tokens"]}',
                            flush=True,
                        )

    print(f'[Backfill] COMPLETE in {time.time() - t0:.1f}s | {dict(stats)} | -> {OUT_JSONL}', flush=True)


if __name__ == '__main__':
    main()
