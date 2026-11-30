"""CI-safe unit tests for calibration, margin math, export manifests, and static checks."""
import ast
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (str(ROOT / 'src'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from role_calibration import fit_role_temperatures


class TestV8Fixes(unittest.TestCase):
    def test_margin_formula_handles_best_l2_not_argmax(self):
        p2_in = np.array([0.55, 0.35, 0.10], dtype=np.float64)
        best_l2 = 1  # Hierarchy picks non-argmax L2
        top2 = np.argpartition(p2_in, -2)[-2:]
        runner_up = float(
            p2_in[top2[0]] if top2[1] == best_l2
            else p2_in[top2[1]] if top2[0] == best_l2
            else max(p2_in[top2[0]], p2_in[top2[1]])
        )
        self.assertAlmostEqual(float(p2_in[best_l2]) - runner_up, -0.20, places=6)

        best_l2_top = 0
        runner_up_top = float(
            p2_in[top2[0]] if top2[1] == best_l2_top
            else p2_in[top2[1]] if top2[0] == best_l2_top
            else max(p2_in[top2[0]], p2_in[top2[1]])
        )
        self.assertAlmostEqual(float(p2_in[best_l2_top]) - runner_up_top, 0.20, places=6)

    def test_fit_role_temperatures_handles_empty_and_non_oot(self):
        vocab = {'l2_labels': ['a', 'b'], 'l1_labels': ['f'], 'parent_l1_idx': [0, 0]}
        bounds = [(0.5, 4.0), (0.5, 4.0), (0.0, 1.0)]
        self.assertEqual(
            fit_role_temperatures(np.zeros((0, 2)), np.zeros((0, 1)), np.zeros((0,), dtype=np.int64), vocab, bounds=bounds),
            (1.0, 1.0, 0.45),
        )
        l2 = np.array([[6.0, 0.0], [0.0, 6.0], [0.2, 0.0], [0.0, 0.2]], dtype=np.float32)
        l1 = np.zeros((4, 1), dtype=np.float32)
        y2 = np.array([0, 1, 1, 0], dtype=np.int64)
        t2, t1, alpha = fit_role_temperatures(l2, l1, y2, vocab, bounds=bounds)
        self.assertGreater(t2, 1.05)

    def test_export_scripts_and_hygiene(self):
        v8_src = (ROOT / 'legacy/export_onnx_v8.py').read_text(encoding='utf-8')
        tree = ast.parse(v8_src)
        imported = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        self.assertIn('MAX_SPAN_WIDTH_V7', imported)
        for rel_name in ('src/export_onnx.py', 'legacy/export_onnx_v6.py', 'legacy/export_onnx_v7.py', 'legacy/export_onnx_v8.py'):
            src = (ROOT / rel_name).read_text(encoding='utf-8')
            self.assertIn("'skill_categories'", src, f'Missing skill_categories in {rel_name}')
        for py in ROOT.rglob('*.py'):
            if (
                py.resolve() == pathlib.Path(__file__).resolve()
                or '.git' in py.parts
                or '__pycache__' in py.parts
                or '.venv' in py.parts
                or 'venv' in py.parts
            ):
                continue
            self.assertNotIn('/Users/', py.read_text(encoding='utf-8'), f'Hardcoded /Users/ in {py}')


if __name__ == '__main__':
    unittest.main()
