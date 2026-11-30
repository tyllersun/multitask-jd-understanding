from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / 'src'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from role_calibration import fit_role_temperatures


class RoleCalibrationTest(unittest.TestCase):
    def test_float32_input_moves_the_optimizer_and_uses_oot_targets(self):
        vocab = {'l2_labels': ['a', 'b'], 'l1_labels': ['a', 'b'], 'parent_l1_idx': [0, 1]}
        logits = np.asarray([[4, 0, -2], [0, 4, -2], [3, 0, 2], [0, 3, 2]], dtype=np.float32)
        bounds = [(0.25, 3.0), (0.25, 3.0), (0.0, 1.5)]
        with_oot = fit_role_temperatures(logits, logits, [0, 1, 2, 2], vocab, bounds=bounds)
        in_taxonomy = fit_role_temperatures(logits, logits, [0, 1, -1, -1], vocab, bounds=bounds)
        self.assertNotEqual(with_oot, (1.0, 1.0, 0.45))
        self.assertGreater(with_oot[0], in_taxonomy[0])


if __name__ == '__main__':
    unittest.main()
