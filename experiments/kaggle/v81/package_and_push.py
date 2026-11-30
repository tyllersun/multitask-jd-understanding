"""Package V8.1 code + expanded datasets into a PRIVATE Kaggle Dataset and push the T4 training kernel."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
PIPELINES_ROOT = ROOT.parent / 'xdata-pipelines'
KAGGLE_DIR = Path(__file__).resolve().parent
DATASET_SLUG = 'sunlitung/xdata-v81-training-bundle'

LOCAL_PY_FILES = [
    'src/condenser.py',
    'src/domain_rules.py',
    'src/export_onnx.py',
    'legacy/export_onnx_v7.py',
    'legacy/export_onnx_v8.py',
    'src/infer.py',
    'src/model.py',
    'src/model_v7.py',
    'src/model_v8.py',
    'src/model_v9.py',
    'src/paths.py',
    'src/qat_quantize.py',
    'src/raw_chunker.py',
    'src/raw_chunker_v9.py',
    'src/role_calibration.py',
    'src/train_mac.py',
    'src/train_v6.py',
    'src/train_v7.py',
    'src/train_v8.py',
    'src/v8_taxonomy_v4.py',
    'experiments/benchmark_study/run_kaggle_ablation_suite.py',
    'experiments/benchmark_study/run_fair_v9_ablation.py',
]

DATA_FILES = [
    'roles_v8.jsonl',
    'bodies_v8.jsonl',
    'approved_skill_lexicon_v8.json',
    'approved_skill_lexicon.json',
    'job-role-taxonomy-v4.json',
    'job_role_taxonomy_v4.csv',
    'job_role_taxonomy_v3.csv',
    'v8_skill_canonical_map.json',
    'decisions_backfill_test_holdout.jsonl',
]


def _build_bundles(stage_dir: Path):
    code_tar = stage_dir / 'code.tar.gz'
    with tarfile.open(code_tar, 'w:gz') as tf:
        for fname in LOCAL_PY_FILES:
            p = ROOT / fname
            assert p.is_file(), f'Missing {p}'
            tf.add(p, arcname=f'xdata-local-distill/{fname}')
        # Full lightweight xdata_pipeline package + config/seeds needed by train_v8 & export_onnx_v8
        for rel in (
            'config/job-role-taxonomy.json',
            'dbt/seeds/skill_aliases.csv',
        ):
            p = PIPELINES_ROOT / rel
            if p.is_file():
                tf.add(p, arcname=f'xdata-pipelines/{rel}')
        pkg_dir = PIPELINES_ROOT / 'xdata_pipeline'
        for p in sorted(pkg_dir.rglob('*')):
            if not p.is_file():
                continue
            if '__pycache__' in p.parts or p.suffix in ('.pyc', '.pyo'):
                continue
            if p.suffix in ('.py', '.json', '.csv', '.txt', '.yaml', '.yml'):
                rel = p.relative_to(PIPELINES_ROOT)
                tf.add(p, arcname=f'xdata-pipelines/{rel.as_posix()}')

    data_tar = stage_dir / 'data.tar.gz'
    with tarfile.open(data_tar, 'w:gz') as tf:
        for fname in DATA_FILES:
            p = ROOT / 'data' / fname
            if p.is_file():
                tf.add(p, arcname=f'xdata-local-distill/data/{fname}')
            else:
                print(f'  [WARN] Optional data file absent: {p}', flush=True)
        tok_dir = ROOT / 'checkpoints' / 'tokenizer'
        if tok_dir.is_dir():
            for p in sorted(tok_dir.iterdir()):
                if p.is_file():
                    tf.add(p, arcname=f'xdata-local-distill/checkpoints/tokenizer/{p.name}')

    meta = {
        'title': 'XData V8.1 Training Bundle',
        'id': DATASET_SLUG,
        'licenses': [{'name': 'CC0-1.0'}],
    }
    (stage_dir / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(
        f'[PackageKaggle] Built private dataset bundles: '
        f'code={code_tar.stat().st_size / 1024:.1f} KB, '
        f'data={data_tar.stat().st_size / (1024 * 1024):.1f} MB',
        flush=True,
    )


def _upload_private_dataset(stage_dir: Path):
    check = subprocess.run(['kaggle', 'datasets', 'status', DATASET_SLUG], capture_output=True, text=True)
    if check.returncode == 0 and 'ready' in (check.stdout + check.stderr).lower():
        print(f'[PackageKaggle] Updating existing private dataset {DATASET_SLUG}...', flush=True)
        subprocess.run(
            ['kaggle', 'datasets', 'version', '-p', str(stage_dir), '-m', 'Update V8.1 expanded dataset and code', '--dir-mode', 'skip'],
            check=True,
        )
    else:
        print(f'[PackageKaggle] Creating new PRIVATE dataset {DATASET_SLUG}...', flush=True)
        # No --public flag => strictly private on Kaggle!
        subprocess.run(
            ['kaggle', 'datasets', 'create', '-p', str(stage_dir), '--dir-mode', 'skip'],
            check=True,
        )

    for attempt in range(30):
        st = subprocess.run(['kaggle', 'datasets', 'status', DATASET_SLUG], capture_output=True, text=True)
        msg = (st.stdout + st.stderr).strip()
        print(f'  [Dataset status {attempt + 1}] {msg}', flush=True)
        if st.returncode == 0 and 'ready' in msg.lower():
            time.sleep(15)  # allow Kaggle backend to publish the new dataset version snapshot
            return
        time.sleep(5)
    raise RuntimeError(f'Dataset {DATASET_SLUG} did not become ready in time')


def main():
    import sys
    dataset_only = '--dataset-only' in sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix='xdata-v81-kaggle-') as tmp:
        stage_dir = Path(tmp)
        _build_bundles(stage_dir)
        _upload_private_dataset(stage_dir)

    if dataset_only:
        print('[PackageKaggle] --dataset-only set; skipping kernel push.', flush=True)
        return
    print('[PackageKaggle] Pushing private Kaggle T4 kernel...', flush=True)
    subprocess.run(['kaggle', 'kernels', 'push', '-p', str(KAGGLE_DIR)], check=True)
    print('[PackageKaggle] Kernel pushed! Monitor with: kaggle kernels status sunlitung/xdata-v8-1-train-and-export', flush=True)


if __name__ == '__main__':
    main()
