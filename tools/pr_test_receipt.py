#!/usr/bin/env python3
"""Self-contained PR/main CI suite runner and unified schema_version=1 Test Receipt writer."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

DEFAULT_PR_SA = 'xdata-pr-ci@x-data-510511.iam.gserviceaccount.com'
SHA_RE = re.compile(r'^[0-9a-f]{40}\Z')


class _JUnitResult(unittest.TextTestResult):
    def __init__(self, stream, descriptions, verbosity):
        super().__init__(stream, descriptions, verbosity)
        self.records: list[dict] = []
        self._starts: dict[str, float] = {}

    def startTest(self, test):
        self._starts[test.id()] = time.monotonic()
        super().startTest(test)

    def _elapsed_ms(self, test) -> int:
        started = self._starts.pop(test.id(), None)
        return 0 if started is None else max(0, int(round((time.monotonic() - started) * 1000)))

    def addSuccess(self, test):
        super().addSuccess(test)
        self.records.append({'id': test.id(), 'status': 'pass', 'duration_ms': self._elapsed_ms(test), 'detail': ''})

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.records.append(
            {'id': test.id(), 'status': 'fail', 'duration_ms': self._elapsed_ms(test), 'detail': self._exc_info_to_string(err, test)}
        )

    def addError(self, test, err):
        super().addError(test, err)
        self.records.append(
            {'id': test.id(), 'status': 'error', 'duration_ms': self._elapsed_ms(test), 'detail': self._exc_info_to_string(err, test)}
        )

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.records.append({'id': test.id(), 'status': 'skip', 'duration_ms': self._elapsed_ms(test), 'detail': str(reason)})


def write_junit_xml(suite_name: str, records: list[dict], elapsed: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed = sum(1 for r in records if r['status'] == 'fail')
    errors = sum(1 for r in records if r['status'] == 'error')
    skipped = sum(1 for r in records if r['status'] == 'skip')
    ts = ET.Element(
        'testsuite',
        {
            'name': suite_name,
            'tests': str(len(records)),
            'failures': str(failed),
            'errors': str(errors),
            'skipped': str(skipped),
            'time': f'{elapsed:.3f}',
        },
    )
    for rec in records:
        cls, name = rec['id'].rsplit('.', 1) if '.' in rec['id'] else (suite_name, rec['id'])
        tc = ET.SubElement(ts, 'testcase', {'classname': cls, 'name': name, 'time': f"{rec['duration_ms'] / 1000.0:.3f}"})
        if rec['status'] == 'fail':
            ET.SubElement(tc, 'failure', {'message': 'Assertion failed'}).text = rec['detail'][-2000:]
        elif rec['status'] == 'error':
            ET.SubElement(tc, 'error', {'message': 'Test error'}).text = rec['detail'][-2000:]
        elif rec['status'] == 'skip':
            ET.SubElement(tc, 'skipped', {'message': rec['detail'][:200]})
    ET.ElementTree(ts).write(out_path, encoding='utf-8', xml_declaration=True)


def parse_junit_xml(xml_path: Path, *, suite_name: str, runner_name: str) -> tuple[dict, list[dict]]:
    root = ET.parse(xml_path).getroot()
    if root.tag not in ('testsuite', 'testsuites'):
        raise ValueError(f'Unsupported JUnit XML root element: {root.tag}')
    cases: list[dict] = []
    total = passed = failed = errors = skipped = 0
    testcase_seconds = 0.0
    for tc in root.findall('.//testcase'):
        cls = (tc.attrib.get('classname') or '').strip()
        name = (tc.attrib.get('name') or 'unnamed').strip()
        full_name = f'{cls}.{name}' if cls else name
        try:
            tc_sec = max(0.0, float(tc.attrib.get('time', '0') or 0))
        except ValueError:
            tc_sec = 0.0
        testcase_seconds += tc_sec
        dur_ms = int(round(tc_sec * 1000))
        if tc.find('failure') is not None:
            st = 'fail'
            failed += 1
        elif tc.find('error') is not None:
            st = 'error'
            errors += 1
        elif tc.find('skipped') is not None:
            st = 'skip'
            skipped += 1
        else:
            st = 'pass'
            passed += 1
        total += 1
        cases.append({'suite': suite_name, 'name': full_name, 'status': st, 'duration_ms': dur_ms})

    suites_el = [root] if root.tag == 'testsuite' else list(root.findall('.//testsuite'))
    suite_time = 0.0
    for suite_el in suites_el:
        try:
            suite_time += max(0.0, float(suite_el.attrib.get('time', '0') or 0))
        except ValueError:
            pass
    total_time = suite_time if suite_time > 0.0 else testcase_seconds
    return (
        {
            'name': suite_name,
            'runner': runner_name,
            'total': total,
            'passed': passed,
            'failed': failed,
            'errors': errors,
            'skipped': skipped,
            'duration_seconds': round(total_time, 3),
            'exit_code': 1 if (failed or errors) else 0,
        },
        cases,
    )


def run_cmd_suite(suite_name: str, runner_name: str, cmd: list[str], out_json: Path) -> int:
    started = time.monotonic()
    proc = subprocess.run(cmd)
    elapsed = round(time.monotonic() - started, 3)
    ok = proc.returncode == 0
    suite = {
        'name': suite_name,
        'runner': runner_name,
        'total': 1,
        'passed': 1 if ok else 0,
        'failed': 0 if ok else 1,
        'errors': 0,
        'skipped': 0,
        'duration_seconds': elapsed,
        'exit_code': proc.returncode,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(suite, indent=2) + '\n', encoding='utf-8')
    return proc.returncode


def build_receipt(
    *,
    repo: str,
    commit_sha: str,
    trigger_type: str,
    build_id: str,
    builder_sa: str,
    suites: list[dict],
    cases: list[dict],
    contract_paths: list[Path] | None = None,
) -> dict:
    if not SHA_RE.fullmatch(commit_sha):
        raise ValueError(f'commit_sha must be 40-char hex, got {commit_sha!r}')
    contract_hashes: dict[str, str] = {}
    for path in contract_paths or ():
        if path.is_file():
            contract_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    all_ok = all(s['failed'] == 0 and s['errors'] == 0 and s['exit_code'] == 0 for s in suites)
    return {
        'schema_version': 1,
        'repo': repo,
        'commit_sha': commit_sha,
        'trigger_type': trigger_type,
        'build_id': build_id,
        'builder_sa': builder_sa,
        'status': 'pass' if all_ok else 'fail',
        'duration_seconds': round(sum(float(s['duration_seconds']) for s in suites), 3),
        'recorded_at': datetime.now(timezone.utc).isoformat(),
        'suites': suites,
        'cases': cases,
        'junit_uri': None,
        'contract_hashes': contract_hashes,
    }


def upload_receipt(receipt: dict, *, bucket: str, project: str = 'x-data-510511') -> str:
    uri = f'gs://{bucket}/test-receipts/{receipt["repo"]}/{receipt["commit_sha"]}/{receipt["build_id"]}.json'
    serialized = (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode('utf-8')
    fd, tmp_name = tempfile.mkstemp(prefix='pr-receipt-', suffix='.json')
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(serialized)
        subprocess.run(
            ['gcloud', '--quiet', f'--project={project}', 'storage', 'cp', '--if-generation-match=0', str(tmp_path), uri],
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    return uri


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)

    p_ut = sub.add_parser('run-unittest')
    p_ut.add_argument('--suite', required=True)
    p_ut.add_argument('--junit-out', required=True, type=Path)
    p_ut.add_argument('--start-dir', default='tests')
    p_ut.add_argument('--pattern', default='test_*.py')

    p_cmd = sub.add_parser('run-cmd')
    p_cmd.add_argument('--suite', required=True)
    p_cmd.add_argument('--runner', required=True)
    p_cmd.add_argument('--out-json', required=True, type=Path)
    p_cmd.add_argument('cmd', nargs=argparse.REMAINDER)

    p_rec = sub.add_parser('record')
    p_rec.add_argument('--repo', required=True)
    p_rec.add_argument('--commit', required=True)
    p_rec.add_argument('--trigger-type', default='pr')
    p_rec.add_argument('--build-id', required=True)
    p_rec.add_argument('--builder-sa', default=DEFAULT_PR_SA)
    p_rec.add_argument('--junit', action='append')
    p_rec.add_argument('--suite-json', action='append')
    p_rec.add_argument('--contract-file', action='append', type=Path)
    p_rec.add_argument('--out', type=Path)
    p_rec.add_argument('--bucket', default='')
    p_rec.add_argument('--project', default='x-data-510511')

    args = parser.parse_args(argv)
    if args.action == 'run-unittest':
        suite = unittest.TestLoader().discover(start_dir=args.start_dir, pattern=args.pattern)
        started = time.monotonic()
        res = unittest.TextTestRunner(resultclass=_JUnitResult, verbosity=2).run(suite)
        write_junit_xml(args.suite, getattr(res, 'records', []), time.monotonic() - started, args.junit_out)
        return 0 if res.wasSuccessful() else 1

    if args.action == 'run-cmd':
        cmd = list(args.cmd)
        if cmd and cmd[0] == '--':
            cmd = cmd[1:]
        return run_cmd_suite(args.suite, args.runner, cmd, args.out_json)

    suites: list[dict] = []
    cases: list[dict] = []
    for spec in args.junit or ():
        s_name, r_name, xml_s = spec.split(':', 2)
        s_obj, s_cases = parse_junit_xml(Path(xml_s), suite_name=s_name, runner_name=r_name)
        suites.append(s_obj)
        cases.extend(s_cases)
    for js in args.suite_json or ():
        suites.append(json.loads(Path(js).read_text(encoding='utf-8')))

    rec = build_receipt(
        repo=args.repo,
        commit_sha=args.commit,
        trigger_type=args.trigger_type,
        build_id=args.build_id,
        builder_sa=args.builder_sa,
        suites=suites,
        cases=cases,
        contract_paths=args.contract_file,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    uri = upload_receipt(rec, bucket=args.bucket, project=args.project) if args.bucket else None
    print(json.dumps({'uri': uri, 'status': rec['status'], 'suites': len(rec['suites']), 'cases': len(rec['cases'])}, indent=2))
    return 0 if rec['status'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
