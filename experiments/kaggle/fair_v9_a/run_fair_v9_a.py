"""Kaggle T4 Runner Fair V9 Ablation A: Arms 1 (V8 Control), 2 (+SP-DyChunk), 3 (+2L No-RoPE)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

WORK_ROOT = Path('/tmp/xdata_work')
OUT_DIR = Path('/kaggle/working/fair_v9_outputs')


def _find_dataset_root() -> Path:
    for c in (
        Path('/kaggle/input/xdata-v81-training-bundle'),
        Path('/kaggle/input/datasets/sunlitung/xdata-v81-training-bundle'),
    ):
        if (c / 'code').is_dir() and (c / 'data').is_dir():
            return c
    for p in Path('/kaggle/input').rglob('run_fair_v9_ablation.py'):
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
    ablation_script = (
        'experiments/benchmark_study/run_fair_v9_ablation.py'
        if (distill_dir / 'experiments/benchmark_study/run_fair_v9_ablation.py').is_file()
        else 'benchmark_study/run_fair_v9_ablation.py'
    )
    subprocess.run(
        [
            sys.executable, '-u', ablation_script,
            '--arms', 'arm1_v8_control', 'arm2_v9_packer_only', 'arm3_v9_2l_norope',
            '--steps', '3500',
            '--seed', '2028',
            '--out-dir', str(OUT_DIR),
        ],
        cwd=str(distill_dir),
        env=env,
        check=True,
    )


if __name__ == '__main__':
    main()
