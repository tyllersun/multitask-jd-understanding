"""End-to-end V8 (job-role-v4, 81 L2) Cost-Guarded Full Active-Jobs Backfill to GCS:
1. Upload onnx_bundle_v8 to GCS (cleaning/models/xdata-unified-v8/).
2. Run $0 local INT8 ONNX V8 (4x384 multi-window + Risk-Coverage thresholds) across ALL active BQ full_description jobs.
3. Run bounded gemini-decision-1 on highest-frequency remaining Yellow scopes strictly within total USD budget cap.
4. Publish updated GCS cleaning snapshot (snapshots/current.json) ready for BQ/dbt refresh.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = Path(os.environ['XDATA_PIPELINES_ROOT']).resolve() if os.environ.get('XDATA_PIPELINES_ROOT') else ROOT.parent / 'xdata-pipelines'
for _p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'scripts'), str(ROOT / 'legacy'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from google.api_core.exceptions import PreconditionFailed
from google.cloud import bigquery, storage
import numpy as np
from transformers import AutoTokenizer

from xdata_pipeline.cleaning import decisions, review, role_classification, role_publication
from xdata_pipeline.cleaning.contracts import digest, input_key, normalize
from xdata_pipeline.cleaning.store import Cloud

from backfill_active_roles_to_gcs import _retrying_request
from curate_v8_data import CostLedger, _latest_bq_table, fetch_api_key
from export_onnx_v7 import _collate_raw_infer_batch, _softmax
from export_onnx_v8 import BUNDLE_V8_DIR, OnnxBundleEvaluatorV8
from raw_chunker import MAX_WINDOW_TOKENS_V7, MAX_WINDOWS_V7, pack_raw_jobs_batch
from train_mac import BACKBONE, CKPT_DIR

PROJECT = 'x-data-510511'


def upload_bundle_v8_to_gcs(store: Cloud, prefix: str = 'cleaning/models/xdata-unified-v8'):
    files = ('model_manifest.json', 'xdata_unified_v8_int8.onnx', 'span_heads.npz', 'tokenizer.json')
    bucket = store.bucket
    for fname in files:
        local_p = BUNDLE_V8_DIR / fname
        if not local_p.exists():
            raise FileNotFoundError(f'Missing V8 bundle artifact: {local_p}')
        blob = bucket.blob(f'{prefix}/{fname}')
        blob.upload_from_filename(str(local_p))
        print(f'  [GCS Upload] {local_p.name} ({local_p.stat().st_size / (1024*1024):.2f} MB) -> gs://{bucket.name}/{prefix}/{fname}', flush=True)


def _flush_gcs_writes(store: Cloud, pending: list[tuple[str, dict]], workers: int = 32) -> int:
    if not pending:
        return 0
    written = 0
    lock = threading.Lock()

    def _put_one(item):
        path, payload = item
        try:
            store.put(path, payload)
            return 1
        except PreconditionFailed:
            return 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_put_one, pending):
            with lock:
                written += res
    return written


def main():
    parser = argparse.ArgumentParser(description='Cost-guarded V8 full active-jobs role backfill to GCS')
    parser.add_argument('--max-total-usd', type=float, default=9.50, help='Hard cumulative USD cap across all V8 Gemini stages (default: 9.50)')
    parser.add_argument('--max-yellow-usd', type=float, default=3.50, help='Hard USD cap for Stage 3 Yellow Decisions backfill (default: 3.50)')
    parser.add_argument('--max-yellow-scopes', type=int, default=35000, help='Max Yellow scopes sent to Gemini Decisions')
    parser.add_argument('--onnx-threads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--skip-upload', action='store_true')
    parser.add_argument('--dry-run-limit', type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    store = Cloud(storage.Client(project=PROJECT))
    role_classification.taxonomy.cache_clear()
    v4_idx = role_classification.taxonomy()
    revision = role_classification.planning_revision()
    bundle_manifest = json.loads((BUNDLE_V8_DIR / 'model_manifest.json').read_text())
    if bundle_manifest.get('taxonomy_fingerprint') != v4_idx.fingerprint:
        raise ValueError('V8 bundle requires its matching taxonomy checkout')
    print(f'[BackfillV8] Active taxonomy: {v4_idx.version} (L2={len(v4_idx.families)}, fp={v4_idx.fingerprint[:12]}, rev={revision[:12]})', flush=True)

    if not args.skip_upload and args.dry_run_limit == 0:
        print('[BackfillV8 Stage 0] Uploading onnx_bundle_v8 to GCS...', flush=True)
        upload_bundle_v8_to_gcs(store)

    # New v4 taxonomy_fingerprint + v8 model has zero overlap with old v3 lookups;
    # store.put(..., generation=0) handles resume idempotency natively without listing 100k+ old GCS blobs.
    existing_scopes: set[str] = set()
    existing_paths: set[str] = set()
    local_done_log = (ROOT / 'data/backfill_v8_raw_role_v1_done_scopes.txt')
    if local_done_log.exists():
        existing_scopes = set(local_done_log.read_text(encoding='utf-8').splitlines())
        print(f'[BackfillV8 Stage 1] Resuming: {len(existing_scopes)} already-processed v4 scopes from local log', flush=True)

    # Query ALL active full_description jobs grouped by unique (title, body_hash) scope from BQ
    client = bigquery.Client(project=PROJECT)
    t_jobs = _latest_bq_table(client, 'x_core_jobs_dev', 'jobs_current__')
    sql = f"""
    SELECT
      ANY_VALUE(LOWER(job_id)) AS job_id,
      ANY_VALUE(title) AS title,
      ANY_VALUE(body) AS body,
      TO_HEX(SHA256(body)) AS body_hash,
      COUNT(*) AS frequency,
      MAX(CAST(as_of_date AS STRING)) AS last_seen_iso
    FROM `{PROJECT}.x_core_jobs_dev.{t_jobs}`
    WHERE body_kind = 'full_description'
      AND LENGTH(TRIM(COALESCE(title, ''))) > 0
      AND LENGTH(TRIM(COALESCE(body, ''))) > 0
    GROUP BY LOWER(TRIM(title)), TO_HEX(SHA256(body))
    """
    if args.dry_run_limit > 0:
        sql += f'\nLIMIT {args.dry_run_limit}'

    print(f'[BackfillV8 Stage 1] Querying active full_description scopes from {t_jobs}...', flush=True)
    eligible: list[dict] = []
    skipped = Counter()
    for row in client.query(sql).result():
        title = row['title'] or ''
        body = row['body'] or ''
        tk = input_key('title', title)
        bh = input_key('body', body)
        scope = f'{tk}.{bh}'
        if scope in existing_scopes:
            skipped['already_v4'] += 1
            continue
        # Fast exact/stem title_rule check (handled at $0 in dbt SQL)
        norm_t = normalize(title)
        if norm_t in v4_idx.titles:
            skipped['exact_title_rule'] += 1
            continue
        stem_t = role_classification.plan_from_clauses(title, lambda: ()).title
        if stem_t and stem_t in v4_idx.titles:
            skipped['stem_title_rule'] += 1
            continue
        eligible.append({
            'job_id': row['job_id'],
            'title': title,
            'norm_title': norm_t,
            'body': body,
            'tk': tk,
            'bh': bh,
            'scope': scope,
            'frequency': int(row['frequency']),
            'last_seen_iso': str(row['last_seen_iso'] or ''),
        })
    # Sort by body length so ONNX batches have near-identical (K, L) -> ~3-4x faster CPU throughput!
    eligible.sort(key=lambda x: len(x['body']))
    print(
        f'  Active scopes ready for V8 ONNX: {len(eligible)} | skipped={dict(skipped)} '
        f'(total jobs represented={sum(x["frequency"] for x in eligible)})',
        flush=True,
    )

    # Stage 2: $0 Local V8 INT8 ONNX Multi-Window Inference + Risk-Coverage Routing
    manifest = json.loads((BUNDLE_V8_DIR / 'model_manifest.json').read_text(encoding='utf-8'))
    calib = manifest['calibration']
    rc_thr = calib['risk_coverage_thresholds']
    t2, t1, alpha = max(0.05, float(calib['t2'])), max(0.05, float(calib['t1'])), float(calib['alpha'])
    l2_labels = manifest['vocab']['l2_labels']
    parent_l1_idx = np.asarray(manifest['vocab']['parent_l1_idx'], dtype=np.int64)
    num_l2 = len(l2_labels)
    num_l1 = len(manifest['vocab']['l1_labels'])
    parent_ext = np.asarray(list(parent_l1_idx) + [num_l1], dtype=np.int64)

    green_l2_min = max(role_publication.MIN_LOCAL_CONFIDENCE, float(rc_thr['green_l2_min']))
    green_l1_min = float(rc_thr['green_l1_min'])
    green_l1_paired = max(role_publication.MIN_LOCAL_CONFIDENCE, float(rc_thr['green_l1_paired_l2_min']))
    green_margin_min = float(rc_thr['green_margin_min'])
    green_oot_max = float(rc_thr['green_oot_max'])
    red_oot_min = float(rc_thr['red_oot_min'])
    red_l2_max = float(rc_thr['red_l2_max'])

    tok_dir = CKPT_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else BACKBONE, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 1)
    evaluator = OnnxBundleEvaluatorV8(BUNDLE_V8_DIR, num_threads=args.onnx_threads)

    route_stats = Counter()
    pending_buf: list[tuple[str, dict]] = []
    pending_scopes: list[str] = []
    yellow_items: list[dict] = []
    written_cnt = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    t_onnx = time.time()
    pred_out_path = (ROOT / 'data/v8_backfill_predictions.jsonl')
    pred_fout = pred_out_path.open('a', encoding='utf-8') if args.dry_run_limit == 0 else None

    print(
        f'[BackfillV8 Stage 2] Running $0 V8 INT8 ONNX (green_l2>={green_l2_min}, green_oot<{green_oot_max}, red_oot>={red_oot_min})...',
        flush=True,
    )
    chunk_sz = 1024
    processed = 0
    for c_off in range(0, len(eligible), chunk_sz):
        c_rows = eligible[c_off: c_off + chunk_sz]
        packed_c = pack_raw_jobs_batch(c_rows, tokenizer, max_windows=MAX_WINDOWS_V7, max_window_tokens=MAX_WINDOW_TOKENS_V7)
        for off in range(0, len(c_rows), args.batch_size):
            b_rows = c_rows[off: off + args.batch_size]
            b_pack = packed_c[off: off + args.batch_size]
            ids, attn, is_t, is_b, cm, ht = _collate_raw_infer_batch(b_pack, pad_id=pad_id)
            l2_raw, l1_raw, _, _, _, _ = evaluator.run_batch(ids, attn, is_t, is_b, cm, ht)

            s2 = l2_raw / t2
            s1 = l1_raw / t1
            p2 = _softmax(s2)
            p1 = _softmax(s1)
            lp2 = s2 - np.log(np.exp(s2 - s2.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s2.max(axis=1, keepdims=True)
            lp1 = s1 - np.log(np.exp(s1 - s1.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) - s1.max(axis=1, keepdims=True)
            joint = lp2 + alpha * lp1[:, parent_ext]

            for bi, item in enumerate(b_rows):
                processed += 1
                best_overall = int(joint[bi].argmax())
                best_l2 = int(joint[bi, :num_l2].argmax())
                best_l1 = int(parent_l1_idx[best_l2])
                l2_conf = float(p2[bi, best_l2])
                margin = l2_conf - float(np.max(np.delete(p2[bi, :num_l2], best_l2), initial=0))
                l1_conf = float(p1[bi, best_l1])
                oot_prob = float(p2[bi, num_l2])
                pred_role = l2_labels[best_l2]

                route = 'fallback_gemini'
                if pred_role in v4_idx.families and best_overall != num_l2 and oot_prob < green_oot_max:
                    if l2_conf >= green_l2_min or (l1_conf >= green_l1_min and l2_conf >= green_l1_paired and margin >= green_margin_min):
                        route = 'local_accept'
                if route == 'fallback_gemini' and ((best_overall == num_l2 and oot_prob >= red_oot_min and l2_conf < red_l2_max) or oot_prob >= max(0.85, red_oot_min + 0.10)):
                    route = 'local_abstain_unknown'

                route_stats[route] += 1
                route_stats[f'{route}_jobs'] += item['frequency']

                if route == 'local_accept':
                    # Store high-precision local_model role lookup in GCS
                    clauses = role_classification.responsibility_clauses(item['body']) or (item['body'][:140].strip(),)
                    req_fp = digest(['xdata-unified-onnx-v8', item['tk'], item['bh'], v4_idx.fingerprint])
                    record_id = role_publication.lookup_record_id(
                        'xdata-unified-onnx-v8', item['job_id'], item['scope'], req_fp,
                        taxonomy_fingerprint=v4_idx.fingerprint, inference_revision=role_publication.ROLE_INFERENCE_REVISION,
                    )
                    lookup_path = role_publication.PREFIX + record_id + '.json'
                    if lookup_path not in existing_paths:
                        row_obj = {
                            'record_id': record_id,
                            'task': 'job_role',
                            'input_key': item['job_id'],
                            'scope': item['scope'],
                            'result_json': json.dumps(
                                {
                                    'role_id': pred_role,
                                    'confidence': round(l2_conf, 6),
                                    'taxonomy_fingerprint': v4_idx.fingerprint,
                                    'lookup_revision': 2,
                                    'inference_revision': role_publication.ROLE_INFERENCE_REVISION,
                                    'request_fingerprint': req_fp,
                                    'planning_revision': revision,
                                },
                                separators=(',', ':'),
                            ),
                            'review_status': 'machine_validated',
                            'reviewed_by': '',
                            'reviewed_at': '',
                            'model': 'xdata-unified-onnx-v8',
                            'prompt_version': v4_idx.version,
                        }
                        role_publication.validate_lookup(row_obj)
                        pending_buf.append((lookup_path, {
                            'row': row_obj,
                            'title': item['norm_title'],
                            'clauses': list(clauses),
                            'evidence_version': role_classification.EVIDENCE_VERSION,
                            'at': now_iso,
                        }))
                        pending_scopes.append(item['scope'])
                        if pred_fout is not None:
                            pred_fout.write(json.dumps({
                                'job_id': item['job_id'], 'scope': item['scope'], 'role_id': pred_role,
                                'role_family': v4_idx.families[pred_role], 'confidence': round(l2_conf, 6),
                                'model': 'xdata-unified-onnx-v8',
                            }, ensure_ascii=False) + '\n')
                        existing_paths.add(lookup_path)
                        existing_scopes.add(item['scope'])
                elif route == 'fallback_gemini':
                    yellow_items.append(item)

            if args.dry_run_limit == 0 and len(pending_buf) >= 1500:
                written_cnt += _flush_gcs_writes(store, pending_buf)
                with local_done_log.open('a', encoding='utf-8') as f_done:
                    f_done.write('\n'.join(pending_scopes) + '\n')
                if pred_fout is not None:
                    pred_fout.flush()
                pending_buf.clear()
                pending_scopes.clear()

        print(
            f'  [ONNX V8] {processed}/{len(eligible)} ({time.time() - t_onnx:.1f}s) | '
            f'green={route_stats["local_accept"]} (jobs={route_stats["local_accept_jobs"]}) | '
            f'red={route_stats["local_abstain_unknown"]} (jobs={route_stats["local_abstain_unknown_jobs"]}) | '
            f'yellow={route_stats["fallback_gemini"]} (jobs={route_stats["fallback_gemini_jobs"]}) | '
            f'gcs_written={written_cnt}',
            flush=True,
        )

    if args.dry_run_limit > 0:
        print(f'[BackfillV8] DRY RUN complete: route_stats={dict(route_stats)} pending_green={len(pending_buf)} yellow={len(yellow_items)}', flush=True)
        return

    if pending_buf:
        written_cnt += _flush_gcs_writes(store, pending_buf)
        with local_done_log.open('a', encoding='utf-8') as f_done:
            f_done.write('\n'.join(pending_scopes) + '\n')
        pending_buf.clear()
        pending_scopes.clear()
    if pred_fout is not None:
        pred_fout.close()
    del evaluator
    gc.collect()
    print(f'[BackfillV8 Stage 2 DONE] gcs_written={written_cnt} in {time.time() - t_onnx:.1f}s', flush=True)

    # Stage 3: Budget-Capped Gemini Decisions on highest-frequency Yellow scopes
    ledger = CostLedger()
    rem_global = max(0.0, args.max_total_usd - ledger.total_usd())
    stage3_cap = min(args.max_yellow_usd, rem_global)
    y_stats = Counter()

    if yellow_items and stage3_cap >= 0.05:
        yellow_items.sort(key=lambda x: (-x['frequency'], x['last_seen_iso'], x['job_id']))
        top_yellow = yellow_items[:args.max_yellow_scopes]
        print(
            f'[BackfillV8 Stage 3] Running up to {len(top_yellow)}/{len(yellow_items)} highest-freq Yellow scopes on {decisions.MODEL} '
            f'(stage_cap=${stage3_cap:.2f}, global_total_so_far=${ledger.total_usd():.2f}/${args.max_total_usd:.2f})...',
            flush=True,
        )
        api_key = fetch_api_key()
        decisions.request = _retrying_request
        stop_flag = threading.Event()
        y_lock = threading.Lock()
        t_y = time.time()

        def _run_y(item: dict):
            if stop_flag.is_set():
                return None
            plan = role_classification.plan(item['title'], item['body'])
            if plan.role is not None or not plan.evidence:
                return {'completed': 0, 'input_tokens': 0, 'role_rules': 0, 'role_abstained': 0}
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
            if rep.get('input_tokens', 0) > 0:
                ledger.record('stage4_bq_yellow_backfill', decisions.MODEL, rep['input_tokens'], 0)
                if ledger.stage_usd('stage4_bq_yellow_backfill') >= stage3_cap or ledger.total_usd() >= args.max_total_usd:
                    stop_flag.set()
            return rep

        with ThreadPoolExecutor(max_workers=24) as pool:
            futs = [pool.submit(_run_y, it) for it in top_yellow]
            for idx_y, fut in enumerate(as_completed(futs), 1):
                try:
                    rep = fut.result()
                except Exception as exc:
                    with y_lock:
                        y_stats['errors'] += 1
                    continue
                if rep is None:
                    continue
                with y_lock:
                    for k in ('completed', 'input_tokens', 'role_rules', 'role_abstained'):
                        y_stats[k] += rep.get(k, 0)
                    if idx_y % 500 == 0 or idx_y == len(top_yellow) or stop_flag.is_set():
                        print(
                            f'  [Yellow Decisions V8] {idx_y}/{len(top_yellow)} ({time.time() - t_y:.1f}s) | '
                            f'admitted={y_stats["role_rules"]} abstained={y_stats["role_abstained"]} '
                            f'stage_usd=${ledger.stage_usd("stage4_bq_yellow_backfill"):.4f} | total_usd=${ledger.total_usd():.4f}',
                            flush=True,
                        )
                if stop_flag.is_set():
                    break

    print('[BackfillV8 Stage 4] Publishing updated GCS cleaning snapshot (snapshots/current.json)...', flush=True)
    snap = review.publish_snapshot(store)
    print(f'[BackfillV8] Snapshot published: {json.dumps(snap, ensure_ascii=False)}', flush=True)
    print(
        f'[BackfillV8] COMPLETE in {time.time() - t0:.1f}s | route_stats={dict(route_stats)} | '
        f'gcs_written={written_cnt} | yellow={dict(y_stats)} | total_v8_gemini_usd=${ledger.total_usd():.4f}',
        flush=True,
    )


if __name__ == '__main__':
    main()
