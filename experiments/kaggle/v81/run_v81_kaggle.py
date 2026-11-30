"""Kaggle Tesla T4 runner: trains XData V8.1 + exports INT8 ONNX + full holdout report."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

WORK_ROOT = Path('/tmp/xdata_work')
OUT_DIR = Path('/kaggle/working/v81_outputs')


def _find_dataset_root() -> Path:
    candidates = [
        Path('/kaggle/input/xdata-v81-training-bundle'),
        Path('/kaggle/input/datasets/sunlitung/xdata-v81-training-bundle'),
    ]
    for c in candidates:
        if (c / 'code').is_dir() and (c / 'data').is_dir():
            return c
    for p in Path('/kaggle/input').rglob('train_v8.py'):
        # .../code/xdata-local-distill/train_v8.py -> parents[2] is dataset root
        if len(p.parents) >= 3 and (p.parents[2] / 'data').is_dir():
            return p.parents[2]
    raise FileNotFoundError(f'Could not locate dataset root under /kaggle/input: {list(Path("/kaggle/input").glob("*/*"))}')


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None):
    print(f'[KaggleV8.1] $ {" ".join(cmd)}', flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def main():
    t0 = time.time()
    import torch
    print(
        f'[KaggleV8.1] Python={sys.version.split()[0]} Torch={torch.__version__} '
        f'CUDA={torch.cuda.is_available()} GPUs={torch.cuda.device_count()} '
        f'Device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}',
        flush=True,
    )

    # Ensure onnx + onnxruntime are available for export_onnx_v8.py
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        _run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime'])

    ds_root = _find_dataset_root()
    print(f'[KaggleV8.1] Found dataset root: {ds_root}', flush=True)

    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    distill_dir = WORK_ROOT / 'xdata-local-distill'
    pipelines_dir = WORK_ROOT / 'xdata-pipelines'

    shutil.copytree(ds_root / 'code' / 'xdata-local-distill', distill_dir, dirs_exist_ok=True)
    shutil.copytree(ds_root / 'code' / 'xdata-pipelines', pipelines_dir, dirs_exist_ok=True)
    shutil.copytree(ds_root / 'data' / 'xdata-local-distill', distill_dir, dirs_exist_ok=True)
    assert (pipelines_dir / 'xdata_pipeline' / '_vendor' / 'xdata_agent' / 'call_harness.py').is_file(), 'Dataset v2 _vendor missing'
    print(
        f'[KaggleV8.1] Staged workspace: data_files={len(list((distill_dir / "data").glob("*")))}',
        flush=True,
    )

    env = dict(os.environ)
    env['PYTHONPATH'] = (
        f'{pipelines_dir}:{distill_dir / "src"}:{distill_dir / "legacy"}:'
        f'{distill_dir / "experiments"}:{distill_dir}:{env.get("PYTHONPATH", "")}'
    )
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = '0'
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    # 1. Train V8.1 on Tesla T4 (5000 steps, max 12 windows/microbatch keeps peak VRAM ~2.5GB on 16GB T4)
    train_script = 'src/train_v8.py' if (distill_dir / 'src/train_v8.py').is_file() else 'train_v8.py'
    _run(
        [sys.executable, '-u', train_script, '--steps', '5000', '--eval-every', '1000', '--mps-max-windows', '12'],
        cwd=distill_dir,
        env=env,
    )

    # Save trained PyTorch checkpoints to /kaggle/working immediately before export so weights are never lost
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = distill_dir / 'checkpoints'
    for fname in ('xdata_unified_fp32_v8.pt', 'xdata_unified_v8_trainable.pt'):
        src = ckpt_dir / fname
        if src.exists():
            shutil.copy2(src, OUT_DIR / fname)
            print(f'[KaggleV8.1] Preserved checkpoint -> {OUT_DIR / fname}', flush=True)

    # 2. Export ONNX FP32 -> Parity check -> INT8 quantize -> float64 calibration -> full eval report
    export_script = 'legacy/export_onnx_v8.py' if (distill_dir / 'legacy/export_onnx_v8.py').is_file() else 'export_onnx_v8.py'
    _run(
        [sys.executable, '-u', export_script],
        cwd=distill_dir,
        env=env,
    )

    # 3. Stage final export artifacts under /kaggle/working/v81_outputs/
    for fname in (
        'calibration_v8.json',
        'metrics_report_v8_onnx.json',
    ):
        src = ckpt_dir / fname
        if src.exists():
            shutil.copy2(src, OUT_DIR / fname)

    bundle_src = distill_dir / 'onnx_bundle_v8'
    bundle_dst = OUT_DIR / 'onnx_bundle_v8'
    bundle_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        'xdata_unified_v8_int8.onnx',
        'span_heads.npz',
        'tokenizer.json',
        'model_manifest.json',
    ):
        src = bundle_src / fname
        if src.exists():
            shutil.copy2(src, bundle_dst / fname)

    report_path = OUT_DIR / 'metrics_report_v8_onnx.json'
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding='utf-8'))
        summary = {
            'elapsed_total_min': round((time.time() - t0) / 60.0, 2),
            'onnx_int8_mb': rep.get('onnx_int8_mb'),
            'calibration': {k: rep.get('calibration', {}).get(k) for k in ('t1', 't2', 'alpha', 'span_threshold')},
            'role_overall': rep.get('unseen_company_role_holdout_v8', {}).get('overall'),
            'role_oot': rep.get('unseen_company_role_holdout_v8', {}).get('oot'),
            'skills_pure': rep.get('unseen_company_body_skills_v8', {}).get('pure_neural'),
            'skills_hybrid': rep.get('unseen_company_body_skills_v8', {}).get('hybrid_neural_lexicon'),
            'cjk_vs_ascii': rep.get('unseen_company_body_skills_v8', {}).get('bias_audit_pure_neural', {}).get('by_script'),
        }
        (OUT_DIR / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print('\n[KaggleV8.1] SUMMARY:\n' + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    print(f'[KaggleV8.1] DONE in {(time.time() - t0) / 60.0:.1f} min -> {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
