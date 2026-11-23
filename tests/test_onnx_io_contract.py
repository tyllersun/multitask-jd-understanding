"""Contract and Cloud Build PR CI tests for xdata-model-training."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import pr_test_receipt  # noqa: E402


class OnnxContractAndPrCiTests(unittest.TestCase):
    def test_onnx_io_contract_matches_v97_exporter(self):
        contract = json.loads((ROOT / 'config/onnx_io_contract.json').read_text(encoding='utf-8'))
        self.assertEqual(contract['schema_version'], 1)
        self.assertEqual(len(contract['v97_output_names_fallback']), 16)
        exporter = (ROOT / 'export_onnx_v97.py').read_text(encoding='utf-8')
        for tensor_name in contract['v97_output_names_fallback']:
            self.assertIn(tensor_name, exporter, f'Missing V9.7 ONNX output tensor {tensor_name} in export_onnx_v97.py')

    def test_cloudbuild_pr_yaml_invariants(self):
        raw = (ROOT / 'cloudbuild-pr.yaml').read_text(encoding='utf-8')
        self.assertRegex(
            raw,
            r"^serviceAccount:\s*'projects/\$PROJECT_ID/serviceAccounts/xdata-pr-ci@\$PROJECT_ID\.iam\.gserviceaccount\.com'",
        )
        self.assertIn('logging: CLOUD_LOGGING_ONLY', raw)
        self.assertNotIn('availableSecrets', raw)
        self.assertNotIn('secretEnv', raw)

        declared = {'_COMMIT', '_TRIGGER_TYPE', '_RESULTS_BUCKET', '_RUNNER_IMAGE'}
        unescaped = re.findall(r'(?<!\$)\$\{([A-Za-z0-9_]+)\}', raw)
        self.assertTrue(set(unescaped) <= declared)
        if shutil.which('bash'):
            script = raw.split('      - |\n', 1)[1].replace('        ', '').replace('$$', '$')
            proc = subprocess.run(['bash', '-n'], input=script, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_pr_test_receipt_builds_valid_schema(self):
        with tempfile.TemporaryDirectory() as td:
            xml = Path(td) / 'junit.xml'
            pr_test_receipt.write_junit_xml(
                'unittest',
                [{'id': 'tests.test_onnx_io_contract.OnnxContractAndPrCiTests.test_onnx_io_contract_matches_v97_exporter', 'status': 'pass', 'duration_ms': 3, 'detail': ''}],
                0.01,
                xml,
            )
            suite, cases = pr_test_receipt.parse_junit_xml(xml, suite_name='unittest', runner_name='unittest')
            rec = pr_test_receipt.build_receipt(
                repo='xdata-model-training',
                commit_sha='f' * 40,
                trigger_type='pr',
                build_id='b-ml-1',
                builder_sa=pr_test_receipt.DEFAULT_PR_SA,
                suites=[suite],
                cases=cases,
                contract_paths=[ROOT / 'config/onnx_io_contract.json'],
            )
            self.assertEqual(rec['schema_version'], 1)
            self.assertEqual(rec['status'], 'pass')
            self.assertIn('onnx_io_contract.json', rec['contract_hashes'])


if __name__ == '__main__':
    unittest.main()
