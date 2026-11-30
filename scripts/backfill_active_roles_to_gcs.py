"""Low-memory (<2.5 GB RAM) parallel ARM64 planning + single-session INT8 ONNX cascade + uncapped Yellow Decisions API backfill."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import json
import multiprocessing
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

from google.api_core.exceptions import PreconditionFailed
from google.cloud import bigquery, storage
import numpy as np
import requests
from requests.adapters import HTTPAdapter

from xdata_pipeline.cleaning import candidates, decisions, local_unified_onnx, review, role_classification, role_publication
from xdata_pipeline.cleaning.contracts import digest, input_key, normalize
from xdata_pipeline.cleaning.store import Cloud

PROJECT = 'x-data-510511'
BUNDLE_DIR = ROOT / 'onnx_bundle_v5'
CACHE_PATH = ROOT / 'data/backfill_eligible_cache.jsonl'
PLAN_WORKERS = int(os.environ.get('BACKFILL_PLAN_WORKERS', '6'))
ONNX_THREADS = int(os.environ.get('BACKFILL_ONNX_THREADS', '8'))
BATCH_SIZE = int(os.environ.get('BACKFILL_BATCH_SIZE', '64'))
YELLOW_DECISIONS_CAP = int(os.environ.get('BACKFILL_YELLOW_DECISIONS_CAP', '0'))
DECISIONS_WORKERS = int(os.environ.get('BACKFILL_DECISIONS_WORKERS', '24'))
GCS_WORKERS = int(os.environ.get('BACKFILL_GCS_WORKERS', '36'))

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, 'session', None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount('https://', adapter)
        sess.mount('http://', adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _fetch_api_key() -> str:
    env_key = (os.environ.get('GEMINI_API_KEY') or '').strip()
    if env_key:
        return env_key
    return subprocess.check_output(
        ['gcloud', 'secrets', 'versions', 'access', '1', '--secret=xdata-web-admin-gemini-api-key', f'--project={PROJECT}'],
        text=True,
    ).strip()


def _retrying_request(text: str, questions: dict, key: str):
    body = json.dumps({'model': decisions.MODEL, 'input': text, 'questions': questions}, ensure_ascii=False).encode()
    sess = _get_session()
    last_status = 0
    for attempt in range(7):
        try:
            resp = sess.post(
                'https://generativelanguage.googleapis.com/v1beta/decisions',
                data=body,
                headers={'Content-Type': 'application/json', 'x-goog-api-key': key},
                timeout=15,
                stream=True,
            )
            try:
                last_status = resp.status_code
                if resp.status_code == 200:
                    chunks, total = [], 0
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            total += len(chunk)
                            if total > 32768:
                                raise ValueError('Decisions response too large')
                            chunks.append(chunk)
                    return 200, json.loads(b''.join(chunks))
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 6:
                    time.sleep(min(15.0, 0.6 * (2 ** attempt)) + random.uniform(0.0, 0.5))
                    continue
                return resp.status_code, None
            finally:
                resp.close()
        except requests.RequestException:
            if attempt < 6:
                time.sleep(min(15.0, 0.6 * (2 ** attempt)) + random.uniform(0.0, 0.5))
                continue
            raise
    return last_status, None


def _plan_chunk(task: tuple) -> dict:
    """Lightweight worker: ONLY runs regex planning & condensing (no ONNX session in memory)."""
    worker_id, rows_chunk, existing_scopes = task
    counts = Counter()
    eligible_records: list[dict] = []
    t_plan = time.time()

    for idx, rd in enumerate(rows_chunk, 1):
        tk = input_key('title', rd['title'])
        bh = input_key('body', rd['body'])
        scope = f'{tk}.{bh}'
        if scope in existing_scopes:
            counts['already_in_lookups'] += 1
            continue
        plan = role_classification.plan(rd['title'], rd['body'])
        if plan.role is not None:
            counts['title_rule_or_unambiguous'] += 1
            continue
        if not plan.evidence:
            counts['no_evidence'] += 1
            continue

        cond = local_unified_onnx._condense_for_role(rd['title'], rd['body'], max_body_chars=2400)
        text, questions = role_classification.role_request(plan)
        fp = role_classification.request_fingerprint(text, questions)
        eligible_records.append({
            'job_id': rd['job_id'],
            'title': rd['title'],
            'norm_title': normalize(rd['title']),
            'tk': tk,
            'bh': bh,
            'scope': scope,
            'frequency': int(rd['frequency']),
            'last_seen_iso': rd['last_seen_iso'],
            'fp': fp,
            'options': list(plan.options or ()),
            'clauses': list(plan.replay_clauses),
            'condensed_text': cond['condensed_text'],
            'has_title': int(cond['has_title']),
            'segments': [(s.cond_start, s.cond_end, s.zone_id) for s in cond['segments']],
        })
        if idx % 3000 == 0 or idx == len(rows_chunk):
            print(
                f'  [PlanWorker {worker_id}] {idx}/{len(rows_chunk)} ({time.time() - t_plan:.1f}s) | eligible={len(eligible_records)}',
                flush=True,
            )

    return {'counts': dict(counts), 'eligible': eligible_records}


def _score_condensed_batch(model: local_unified_onnx.UnifiedOnnxCascade, batch: list[dict], valid_tax: dict[str, str]) -> list[dict]:
    texts = [item['condensed_text'] for item in batch]
    encs = model.tokenizer.encode_batch(texts)
    bsz = len(encs)
    max_seq = max((len(e.ids) for e in encs), default=1)
    ids = np.full((bsz, max_seq), 1, dtype=np.int64)
    mask = np.zeros((bsz, max_seq), dtype=np.int64)
    zones = np.zeros((bsz, max_seq), dtype=np.int64)
    ht = np.zeros((bsz,), dtype=np.float32)

    for bi, (enc, item) in enumerate(zip(encs, batch)):
        ln = len(enc.ids)
        ids[bi, :ln] = enc.ids
        mask[bi, :ln] = enc.attention_mask
        has_title = item['has_title']
        segs = item['segments']
        z_row = []
        for ts, te in enc.offsets[:ln]:
            if te <= ts:
                z_row.append(local_unified_onnx.ZONE_PREFIX)
                continue
            mid = (ts + te) // 2
            z = local_unified_onnx.ZONE_PREFIX
            for cs, ce, z_id in segs:
                if cs <= mid < ce:
                    z = local_unified_onnx.ZONE_REQ if z_id == local_unified_onnx.ZONE_TITLE and not has_title else z_id
                    break
            z_row.append(z)
        zones[bi, :ln] = z_row
        ht[bi] = float(has_title)

    l2_raw, l1_raw, _, _, _ = model.session.run(
        None,
        {'input_ids': ids, 'attention_mask': mask, 'zone_ids': zones, 'has_title': ht},
    )

    l2_labels = model.vocab['l2_labels']
    l1_labels = model.vocab['l1_labels']
    parent_l1_idx = model.vocab['parent_l1_idx']
    num_l2 = len(l2_labels)
    num_l1 = len(l1_labels)
    t2 = max(0.05, float(model.calib.get('t2', 1.0)))
    t1 = max(0.05, float(model.calib.get('t1', 1.0)))
    alpha = float(model.calib.get('alpha', 0.5))

    green_l2_min = float(model.role_thr.get('green_l2_min', 0.78))
    green_l1_min = float(model.role_thr.get('green_l1_min', 0.88))
    green_l1_paired_l2_min = float(model.role_thr.get('green_l1_paired_l2_min', 0.62))
    green_margin_min = float(model.role_thr.get('green_margin_min', 0.15))
    green_oot_max = float(model.role_thr.get('green_oot_max', 0.20))
    red_oot_min = float(model.role_thr.get('red_oot_min', 0.72))
    red_l2_max = float(model.role_thr.get('red_l2_max', 0.25))

    results = []
    for bi, item in enumerate(batch):
        s2 = l2_raw[bi] / t2
        s1 = l1_raw[bi] / t1
        p2 = local_unified_onnx._softmax(s2)
        p1 = local_unified_onnx._softmax(s1)

        lp2 = s2 - np.log(np.exp(s2 - s2.max()).sum()) - s2.max()
        lp1 = s1 - np.log(np.exp(s1 - s1.max()).sum()) - s1.max()
        parent_ext = np.asarray(list(parent_l1_idx) + ([num_l1] if len(s2) == num_l2 + 1 else []), dtype=np.int64)
        joint = lp2 + alpha * lp1[parent_ext]

        best_overall = int(joint.argmax())
        best_l2 = int(joint[:num_l2].argmax())
        best_l1 = int(parent_l1_idx[best_l2])

        l2_conf = float(p2[best_l2])
        margin = l2_conf - float(np.delete(p2[:num_l2], best_l2).max(initial=0.0))
        l1_conf = float(p1[best_l1])
        oot_prob = float(p2[num_l2]) if len(p2) > num_l2 else 0.0
        pred_role = l2_labels[best_l2]

        allowed_clean = {r for r in item['options'] if r not in ('other', 'unknown')}
        route = 'fallback_gemini'
        out_role = pred_role
        out_fam = valid_tax.get(pred_role, 'unknown')
        out_conf = l2_conf

        if pred_role in valid_tax and best_overall != num_l2 and oot_prob < green_oot_max:
            in_shortlist = (not allowed_clean) or (pred_role in allowed_clean) or (l2_conf >= 0.85)
            high_l2 = l2_conf >= green_l2_min
            high_hier = l1_conf >= green_l1_min and l2_conf >= green_l1_paired_l2_min and margin >= green_margin_min
            if in_shortlist and (high_l2 or high_hier):
                route = 'local_accept'
                out_conf = min(1.0, round(max(l2_conf, green_l2_min if high_hier else l2_conf), 4))
        if route == 'fallback_gemini' and ((best_overall == num_l2 and oot_prob >= red_oot_min and l2_conf < red_l2_max) or oot_prob >= 0.85):
            route = 'local_abstain_unknown'
            out_role = 'unknown'
            out_fam = 'unknown'
            out_conf = round(oot_prob, 4)

        results.append({
            'route': route,
            'role_id': out_role,
            'family_id': out_fam,
            'confidence': out_conf,
        })
    return results


def _put_if_absent(store: Cloud, path: str, payload: dict) -> bool:
    try:
        store.put(path, payload, generation=0)
        return True
    except PreconditionFailed:
        return False


def _flush_gcs_writes(store: Cloud, writes: list[tuple[str, dict]]) -> int:
    if not writes:
        return 0
    written = 0
    with ThreadPoolExecutor(max_workers=GCS_WORKERS) as pool:
        futs = [pool.submit(_put_if_absent, store, p, val) for p, val in writes]
        for fut in as_completed(futs):
            if fut.result():
                written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description='Low-memory ARM64 backfill for active unresolved roles')
    parser.add_argument('--dry-run-limit', type=int, default=0, help='Test N rows end-to-end without GCS writes or Decisions API calls')
    parser.add_argument('--reuse-plan-cache', action='store_true', help='Reuse existing backfill_eligible_cache.jsonl if present')
    args = parser.parse_args()

    t0 = time.time()
    os.environ['XDATA_CLEANING_UNIFIED_MODEL_DIR'] = str(BUNDLE_DIR)
    os.environ['XDATA_CLEANING_GATE_THREADS'] = str(ONNX_THREADS)
    store = Cloud(storage.Client(project=PROJECT))

    print('[FullBackfill] Reading existing GCS role-lookups/ scopes...', flush=True)
    existing_scopes: set[str] = set()
    existing_lookup_paths = set(store.names(role_publication.PREFIX))
    for _, stored in store.read_many(role_publication.PREFIX):
        row = (stored or {}).get('row', stored)
        if isinstance(row, dict) and row.get('scope'):
            existing_scopes.add(row['scope'])
    print(f'[FullBackfill] Existing role-lookups={len(existing_lookup_paths)}, scopes={len(existing_scopes)}', flush=True)

    # Stage 1: Planning + Condensing (either load disk cache or run lightweight 6-worker BQ+Plan)
    if args.reuse_plan_cache and args.dry_run_limit == 0 and CACHE_PATH.exists():
        print(f'[FullBackfill] Reusing Stage-1 plan cache from {CACHE_PATH}...', flush=True)
        eligible_cnt = sum(1 for _ in CACHE_PATH.open('r', encoding='utf-8'))
    else:
        bq = bigquery.Client(project=PROJECT)
        title_key_expr = candidates._sql_cleaning_key('title', 'j.title')
        limit_clause = f'LIMIT {int(args.dry_run_limit)}' if args.dry_run_limit > 0 else ''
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
        )
        SELECT sample.source AS source, sample.job_id AS job_id, sample.title AS title,
               sample.body AS body, title_key, body_hash, frequency,
               FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', sample.last_seen_at) AS last_seen_iso
        FROM deduped
        ORDER BY frequency DESC, sample.last_seen_at DESC, sample.job_id
        {limit_clause}
        """
        print('[FullBackfill] Querying active unresolved full_description scopes from BigQuery...', flush=True)
        raw_rows = list(bq.query(sql, location='asia-east1').result())
        rows = [
            {
                'job_id': str(r['job_id']),
                'title': str(r['title']),
                'body': str(r['body']),
                'frequency': int(r['frequency']),
                'last_seen_iso': str(r['last_seen_iso'] or ''),
            }
            for r in raw_rows
        ]
        del raw_rows
        gc.collect()
        print(f'[FullBackfill] Fetched {len(rows)} active deduped scopes (covering {sum(r["frequency"] for r in rows)} jobs) in {time.time() - t0:.1f}s', flush=True)

        n_workers = min(PLAN_WORKERS, max(1, len(rows)))
        chunks = [rows[i::n_workers] for i in range(n_workers)]
        del rows
        gc.collect()

        tasks = [(wi, chunk, existing_scopes) for wi, chunk in enumerate(chunks) if chunk]
        del chunks
        print(f'[FullBackfill] Stage 1: Launching {len(tasks)} lightweight ARM64 planning workers...', flush=True)
        counts = Counter()
        eligible_cnt = 0
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        target_cache = CACHE_PATH if args.dry_run_limit == 0 else CACHE_PATH.with_name('backfill_eligible_dryrun.jsonl')
        ctx = multiprocessing.get_context('spawn')
        with target_cache.open('w', encoding='utf-8') as fout, ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as pool:
            for res in pool.map(_plan_chunk, tasks):
                counts.update(res['counts'])
                for item in res['eligible']:
                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                    eligible_cnt += 1
        del tasks
        gc.collect()
        print(f'[FullBackfill] Stage 1 complete in {time.time() - t0:.1f}s | eligible={eligible_cnt} | skipped={dict(counts)}', flush=True)

    # Stage 2: Single-session INT8 ONNX streaming cascade + incremental GCS writes (<1.5 GB RAM)
    target_cache = CACHE_PATH if args.dry_run_limit == 0 else CACHE_PATH.with_name('backfill_eligible_dryrun.jsonl')
    print(f'[FullBackfill] Stage 2: Loading single UnifiedOnnxCascade (threads={ONNX_THREADS}, batch={BATCH_SIZE})...', flush=True)
    model = local_unified_onnx.UnifiedOnnxCascade(BUNDLE_DIR)
    index = role_classification.taxonomy()
    valid_tax = index.families
    if set(model.vocab['l2_labels']) != set(valid_tax):
        raise ValueError('V5 bundle requires its matching taxonomy checkout')
    revision = role_classification.planning_revision()
    now_iso = datetime.now(timezone.utc).isoformat()

    route_stats = Counter()
    yellow_items: list[dict] = []
    pending_buf: list[tuple[str, dict]] = []
    written_cnt = 0
    processed_cnt = 0
    onnx_t0 = time.time()

    with target_cache.open('r', encoding='utf-8') as fin:
        while True:
            batch: list[dict] = []
            for _ in range(BATCH_SIZE):
                line = fin.readline()
                if not line:
                    break
                batch.append(json.loads(line))
            if not batch:
                break

            preds = _score_condensed_batch(model, batch, valid_tax)
            for item, pred in zip(batch, preds):
                processed_cnt += 1
                route = pred['route']
                route_stats[route] += 1
                route_stats[f'{route}_jobs'] += int(item['frequency'])
                scope = item['scope']

                if scope in existing_scopes:
                    continue

                if route == 'local_accept':
                    job_id_low = item['job_id'].lower()
                    record_id = role_publication.lookup_record_id(
                        model.model_name, job_id_low, scope, item['fp'], taxonomy_fingerprint=index.fingerprint,
                        inference_revision=role_publication.ROLE_INFERENCE_REVISION,
                    )
                    lookup_path = role_publication.PREFIX + record_id + '.json'
                    if lookup_path not in existing_lookup_paths:
                        row_obj = {
                            'record_id': record_id,
                            'task': 'job_role',
                            'input_key': job_id_low,
                            'scope': scope,
                            'result_json': json.dumps(
                                {
                                    'role_id': pred['role_id'],
                                    'confidence': float(pred['confidence']),
                                    'taxonomy_fingerprint': index.fingerprint,
                                    'lookup_revision': 2,
                                    'inference_revision': role_publication.ROLE_INFERENCE_REVISION,
                                    'request_fingerprint': item['fp'],
                                    'planning_revision': revision,
                                },
                                separators=(',', ':'),
                            ),
                            'review_status': 'machine_validated',
                            'reviewed_by': '',
                            'reviewed_at': '',
                            'model': model.model_name,
                            'prompt_version': index.version,
                        }
                        role_publication.validate_lookup(row_obj)
                        pending_buf.append((lookup_path, {
                            'row': row_obj,
                            'title': item['norm_title'],
                            'clauses': item['clauses'],
                            'evidence_version': role_classification.EVIDENCE_VERSION,
                            'at': now_iso,
                        }))
                        existing_lookup_paths.add(lookup_path)
                        existing_scopes.add(scope)
                elif route == 'fallback_gemini':
                    yellow_items.append({
                        'job_id': item['job_id'],
                        'title': item['title'],
                        'norm_title': item['norm_title'],
                        'tk': item['tk'],
                        'bh': item['bh'],
                        'frequency': item['frequency'],
                        'last_seen_iso': item['last_seen_iso'],
                        'clauses': item['clauses'],
                    })

            if args.dry_run_limit == 0 and len(pending_buf) >= 1500:
                written_cnt += _flush_gcs_writes(store, pending_buf)
                pending_buf.clear()

            if processed_cnt % 2560 < BATCH_SIZE or processed_cnt == eligible_cnt:
                print(
                    f'  [ONNX] {processed_cnt}/{eligible_cnt} ({time.time() - onnx_t0:.1f}s) | '
                    f'green={route_stats["local_accept"]} (jobs={route_stats["local_accept_jobs"]}) | '
                    f'red={route_stats["local_abstain_unknown"]} (jobs={route_stats["local_abstain_unknown_jobs"]}) | '
                    f'yellow={route_stats["fallback_gemini"]} (jobs={route_stats["fallback_gemini_jobs"]}) | '
                    f'gcs_written={written_cnt}',
                    flush=True,
                )

    if args.dry_run_limit > 0:
        print(
            f'[FullBackfill] DRY RUN complete in {time.time() - t0:.1f}s | '
            f'route_stats={dict(route_stats)} | pending_green={len(pending_buf)} | yellow={len(yellow_items)}',
            flush=True,
        )
        return

    if pending_buf:
        written_cnt += _flush_gcs_writes(store, pending_buf)
        pending_buf.clear()
    print(f'[FullBackfill] Stage 2 ONNX + Green GCS writes complete ({time.time() - t0:.1f}s) | total gcs_written={written_cnt}', flush=True)

    # Free ONNX session RAM before Decisions API stage
    del model
    gc.collect()

    # Stage 3: Uncapped Yellow-Zone Gemini Decision model (`gemini-decision-1`)
    y_stats = Counter()
    if yellow_items:
        yellow_items.sort(key=lambda item: (-int(item['frequency']), item['last_seen_iso'], item['job_id']))
        top_yellow = yellow_items[:YELLOW_DECISIONS_CAP] if YELLOW_DECISIONS_CAP > 0 else yellow_items
        cap_label = f'cap={YELLOW_DECISIONS_CAP}' if YELLOW_DECISIONS_CAP > 0 else 'UNCAPPED (ALL)'
        print(
            f'[FullBackfill Stage 3] Running {len(top_yellow)}/{len(yellow_items)} ({cap_label}) Yellow-Zone scopes '
            f'on {decisions.MODEL} ({DECISIONS_WORKERS} workers)...',
            flush=True,
        )
        api_key = _fetch_api_key()
        decisions.request = _retrying_request
        y_lock = threading.Lock()
        y_t0 = time.time()

        def _run_yellow(item: dict):
            c_tup = tuple(item['clauses'])
            plan = role_classification.plan_from_clauses(item['title'], lambda c=c_tup: c)
            if plan.role is not None or not plan.evidence:
                return {'completed': 0, 'input_tokens': 0, 'role_rules': 0, 'role_abstained': 0, 'role_cache_hits': 0, 'role_rule_or_unpublishable': 1}
            smp = decisions.RoleSample(
                item_key=item['bh'],
                title_key=item['tk'],
                job_id=item['job_id'],
                plan=plan,
                body_hash=item['bh'],
                source_title=item['norm_title'],
            )
            rep = {
                'attempted': 0, 'completed': 0, 'input_tokens': 0, 'role_rules': 0,
                'role_abstained': 0, 'role_result_hits': 0, 'role_cache_hits': 0,
                'role_rule_or_unpublishable': 0,
            }
            decisions.observe_role(store, smp, api_key, rep, publish_roles=True)
            return rep

        with ThreadPoolExecutor(max_workers=DECISIONS_WORKERS) as pool:
            futs = [pool.submit(_run_yellow, item) for item in top_yellow]
            for idx_y, fut in enumerate(as_completed(futs), 1):
                try:
                    rep = fut.result()
                except Exception as exc:
                    with y_lock:
                        y_stats['errors'] += 1
                        if y_stats['errors'] <= 10:
                            print(f'  [Yellow Decisions WARN] {type(exc).__name__}: {exc}', flush=True)
                    continue
                with y_lock:
                    for k in ('completed', 'input_tokens', 'role_rules', 'role_abstained', 'role_cache_hits', 'role_rule_or_unpublishable'):
                        y_stats[k] += rep.get(k, 0)
                if idx_y % 250 == 0 or idx_y == len(top_yellow):
                    print(
                        f'  [Yellow Decisions] {idx_y}/{len(top_yellow)} ({time.time() - y_t0:.1f}s) | '
                        f'completed={y_stats["completed"]} admitted={y_stats["role_rules"]} '
                        f'abstained={y_stats["role_abstained"]} cache_hits={y_stats["role_cache_hits"]} '
                        f'errors={y_stats["errors"]} tokens={y_stats["input_tokens"]}',
                        flush=True,
                    )

    print('[FullBackfill Stage 4] Publishing updated GCS cleaning snapshot (snapshots/current.json)...', flush=True)
    snap = review.publish_snapshot(store)
    print(f'[FullBackfill] Snapshot published cleanly: {json.dumps(snap, ensure_ascii=False)}', flush=True)
    print(f'[FullBackfill] COMPLETE in {time.time() - t0:.1f}s | route_stats={dict(route_stats)} | gcs_written={written_cnt} | yellow_stats={dict(y_stats)}', flush=True)


if __name__ == '__main__':
    main()
