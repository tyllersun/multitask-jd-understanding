"""Kaggle T4 Runner B: Data-Eng Ablation (V8 pre-exp), Component Ablations (-PCGrad, K=1), and XData V9 (SP-DyChunk)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

WORK_ROOT = Path('/tmp/xdata_work')
OUT_DIR = Path('/kaggle/working/ablation_outputs')


def _find_dataset_root() -> Path:
    for c in (
        Path('/kaggle/input/xdata-v81-training-bundle'),
        Path('/kaggle/input/datasets/sunlitung/xdata-v81-training-bundle'),
    ):
        if (c / 'code').is_dir() and (c / 'data').is_dir():
            return c
    for p in Path('/kaggle/input').rglob('run_kaggle_ablation_suite.py'):
        for par in p.parents:
            if (par / 'code').is_dir() and (par / 'data').is_dir():
                return par
    raise FileNotFoundError('Could not locate dataset root under /kaggle/input')


def main():
    ds_root = _find_dataset_root()
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    distill_dir = WORK_ROOT / 'xdata-local-distill'
    pipelines_dir = WORK_ROOT / 'xdata-pipelines'
    shutil.copytree(ds_root / 'code' / 'xdata-local-distill', distill_dir, dirs_exist_ok=True)
    shutil.copytree(ds_root / 'code' / 'xdata-pipelines', pipelines_dir, dirs_exist_ok=True)
    shutil.copytree(ds_root / 'data' / 'xdata-local-distill', distill_dir, dirs_exist_ok=True)

    env = dict(os.environ)
    env['PYTHONPATH'] = (
        f'{pipelines_dir}:{distill_dir / "src"}:{distill_dir / "legacy"}:'
        f'{distill_dir / "experiments"}:{distill_dir}:{env.get("PYTHONPATH", "")}'
    )
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = '0'
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite_script = (
        'experiments/benchmark_study/run_kaggle_ablation_suite.py'
        if (distill_dir / 'experiments/benchmark_study/run_kaggle_ablation_suite.py').is_file()
        else 'benchmark_study/run_kaggle_ablation_suite.py'
    )
    subprocess.run(
        [
            sys.executable, '-u', suite_script,
            '--models', 'ablation_single_window', 'xdata_v9_sp_dychunk',
            '--steps', '3000',
            '--out-dir', str(OUT_DIR),
        ],
        cwd=str(distill_dir),
        env=env,
        check=True,
    )


if __name__ == '__main__':
    main()
