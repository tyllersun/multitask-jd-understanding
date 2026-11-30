"""Submit local xdata-local-distill training & ONNX export to a Free-Tier Google Colab GPU via official `colab` CLI (no SSH needed).

Features:
- Zero local training compute: runs both PyTorch CUDA FP16 training and INT8 ONNX export + 3-benchmark evaluation on Colab Tesla T4.
- Chunked upload/download (12 MB parts) so Jupyter Contents API never hits HTTP 413 reverse-proxy limits.
- Slim warm-start checkpoint transfer (excludes frozen 384MB word_embeddings.weight, reconstructing full .pt locally if needed).
- Guaranteed VM cleanup (`colab stop`) in `finally:`.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

DISTILL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = DISTILL_ROOT.parent
PIPELINES_ROOT = WORKSPACE_ROOT / 'xdata-pipelines'
COLAB_BIN = Path(os.environ.get('COLAB_BIN', os.path.expanduser('~/.local/bin/colab')))
CHUNK_BYTES = 12 * 1024 * 1024  # 12 MB per Contents API PUT/GET


def run_colab(cfg_path: Path, *args: str, input_text: str | None = None, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = [str(COLAB_BIN), '--auth=adc', f'--config={cfg_path}', *args]
    env = {
        **os.environ,
        'COLAB_CLI_REQUEST_TIMEOUT': '90',
        'COLAB_CLI_ASSIGN_RETRIES': '0',
        'COLAB_CLI_RETRY_BACKOFF': '10',
    }
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        check=check,
        env=env,
        capture_output=capture,
    )


def chunked_upload(cfg_path: Path, session: str, local_file: Path, remote_file: str) -> None:
    size = local_file.stat().st_size
    if size <= CHUNK_BYTES:
        run_colab(cfg_path, 'upload', '-s', session, str(local_file), remote_file)
        return

    n_chunks = math.ceil(size / CHUNK_BYTES)
    print(f'[ColabSubmit] Uploading {local_file.name} ({size / 1e6:.1f} MB) in {n_chunks} chunks...', flush=True)
    with tempfile.TemporaryDirectory(prefix='colab-up-') as cdir:
        cdir_p = Path(cdir)
        with local_file.open('rb') as fin:
            for idx in range(n_chunks):
                data = fin.read(CHUNK_BYTES)
                part_local = cdir_p / f'part_{idx:03d}.bin'
                part_local.write_bytes(data)
                part_remote = f'{remote_file}.part_{idx:03d}'
                run_colab(cfg_path, 'upload', '-s', session, str(part_local), part_remote)
                part_local.unlink()
                print(f'  uploaded chunk {idx + 1}/{n_chunks}', flush=True)

    assemble_py = f"""
import glob, os
parts = sorted(glob.glob({remote_file!r} + '.part_*'))
assert len(parts) == {n_chunks}, f'Expected {n_chunks} parts, got {{len(parts)}}'
with open({remote_file!r}, 'wb') as fout:
    for p in parts:
        with open(p, 'rb') as fin:
            fout.write(fin.read())
        os.remove(p)
print('Assembled remote file:', {remote_file!r}, os.path.getsize({remote_file!r}))
"""
    run_colab(cfg_path, 'exec', '-s', session, input_text=assemble_py)


def chunked_download(cfg_path: Path, session: str, remote_file: str, local_file: Path) -> None:
    split_py = f"""
import math, os
rf = {remote_file!r}
sz = os.path.getsize(rf)
csz = {CHUNK_BYTES}
n = max(1, math.ceil(sz / csz))
with open(rf, 'rb') as fin:
    for i in range(n):
        with open(f'{{rf}}.dl_{{i:03d}}', 'wb') as fout:
            fout.write(fin.read(csz))
with open('/content/_dl_meta.txt', 'w') as mf:
    mf.write(f'{{sz}},{{n}}')
print(f'Split remote output ({{sz/1e6:.1f}} MB) into {{n}} chunks', flush=True)
"""
    run_colab(cfg_path, 'exec', '-s', session, input_text=split_py)
    with tempfile.TemporaryDirectory(prefix='colab-dl-') as cdir:
        cdir_p = Path(cdir)
        meta_local = cdir_p / 'meta.txt'
        run_colab(cfg_path, 'download', '-s', session, '/content/_dl_meta.txt', str(meta_local))
        sz_str, n_str = meta_local.read_text().strip().split(',')
        n_chunks = int(n_str)
        with local_file.open('wb') as fout:
            for idx in range(n_chunks):
                part_local = cdir_p / f'dl_{idx:03d}.bin'
                run_colab(cfg_path, 'download', '-s', session, f'{remote_file}.dl_{idx:03d}', str(part_local))
                fout.write(part_local.read_bytes())
                part_local.unlink()
                print(f'  downloaded chunk {idx + 1}/{n_chunks}', flush=True)
        assert local_file.stat().st_size == int(sz_str), f'Size mismatch: {local_file.stat().st_size} != {sz_str}'


def _warm_start_slim_name(version: str) -> str:
    return {
        'v6': 'xdata_unified_v5_trainable.pt',
        'v7': 'xdata_unified_v6_trainable.pt',
        'v8': 'xdata_unified_v7_trainable.pt',
    }.get(version, 'xdata_unified_v5_trainable.pt')


def build_bundle(tar_path: Path, *, version: str = 'v6', smoke_only: bool = False) -> None:
    t0 = time.time()
    with tarfile.open(tar_path, 'w:gz', compresslevel=3) as tf:
        for py in sorted(DISTILL_ROOT.glob('*.py')):
            tf.add(py, arcname=f'xhange/xdata-local-distill/{py.name}')

        tok_dir = DISTILL_ROOT / 'checkpoints' / 'tokenizer'
        if tok_dir.exists():
            tf.add(tok_dir, arcname='xhange/xdata-local-distill/checkpoints/tokenizer')

        if not smoke_only:
            slim_name = _warm_start_slim_name(version)
            slim_ckpt = DISTILL_ROOT / 'checkpoints' / slim_name
            if not slim_ckpt.exists() and version == 'v8':
                slim_ckpt = DISTILL_ROOT / 'checkpoints' / 'xdata_unified_v6_trainable.pt'
            if not slim_ckpt.exists():
                raise FileNotFoundError(f'Missing slim warm-start checkpoint: {slim_ckpt}')
            tf.add(slim_ckpt, arcname=f'xhange/xdata-local-distill/checkpoints/{slim_ckpt.name}')

        data_files = (
            ['approved_skill_lexicon.json']
            if smoke_only
            else [
                'approved_skill_lexicon.json',
                'bodies_stratified.jsonl',
                'roles_stratified.jsonl',
                'roles_stratified_v6.jsonl',
                'decisions_yellow_all_v6.jsonl',
                'decisions_backfill_test_holdout.jsonl',
                'decisions_yellow_hard_test_v6.jsonl',
            ]
        )
        for fname in data_files:
            fpath = DISTILL_ROOT / 'data' / fname
            if fpath.exists():
                tf.add(fpath, arcname=f'xhange/xdata-local-distill/data/{fname}')

        for rel in ('xdata_pipeline', 'config', 'dbt/seeds'):
            src = PIPELINES_ROOT / rel
            if src.exists():
                tf.add(
                    src,
                    arcname=f'xhange/xdata-pipelines/{rel}',
                    filter=lambda ti: None if ('__pycache__' in ti.name or ti.name.endswith('.pyc')) else ti,
                )

    mb = tar_path.stat().st_size / (1024 * 1024)
    print(f'[ColabSubmit] Built payload {tar_path.name} ({mb:.2f} MB) in {time.time() - t0:.1f}s', flush=True)


def reconstruct_full_ckpt(version: str = 'v6') -> None:
    import torch

    slim_path = DISTILL_ROOT / 'checkpoints' / f'xdata_unified_{version}_trainable.pt'
    emb_donor = next(
        (
            DISTILL_ROOT / 'checkpoints' / fn
            for fn in ('xdata_unified_fp32_v6.pt', 'xdata_unified_fp32_v5.pt')
            if (DISTILL_ROOT / 'checkpoints' / fn).exists()
        ),
        None,
    )
    full_out = DISTILL_ROOT / 'checkpoints' / f'xdata_unified_fp32_{version}.pt'
    if slim_path.exists() and emb_donor is not None:
        sd_donor = torch.load(emb_donor, map_location='cpu', weights_only=True)
        sd_new = torch.load(slim_path, map_location='cpu', weights_only=True)
        sd_new['encoder.embeddings.word_embeddings.weight'] = sd_donor['encoder.embeddings.word_embeddings.weight']
        torch.save(sd_new, full_out)
        print(f'[ColabSubmit] Reconstructed full {full_out.name} ({full_out.stat().st_size / 1e6:.1f} MB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Run xdata-local-distill training on Free-Tier Colab GPU without SSH')
    parser.add_argument('--gpu', default='T4', help='Colab GPU type (default: T4 for Free Tier)')
    parser.add_argument('--session', default='xdata-v6-gpu', help='Colab session name')
    parser.add_argument('--script', default='train_v6.py', help='Training script in xdata-local-distill to run')
    parser.add_argument('--export-script', default='export_onnx_v6.py', help='Optional ONNX export script (empty to skip)')
    parser.add_argument('--version', default='', help='Target model version (e.g. v6, v7, v8); auto-inferred from script if omitted')
    parser.add_argument('--smoke-test', action='store_true', help='Run a fast 3-step CUDA verification on T4 and exit')
    args = parser.parse_args()

    version = args.version.strip().lower()
    if not version:
        version = 'v8' if 'v8' in args.script else ('v7' if 'v7' in args.script else 'v6')

    if not COLAB_BIN.exists():
        raise SystemExit(f'Missing colab CLI at {COLAB_BIN}')

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix='xdata-colab-') as tmpdir:
        tmp = Path(tmpdir)
        cfg_path = tmp / 'sessions.json'
        tar_path = tmp / 'xhange_colab_bundle.tar.gz'

        build_bundle(tar_path, version=version, smoke_only=args.smoke_test)

        session = args.session
        try:
            gpu_req = args.gpu.upper()
            if gpu_req == 'T4':
                provision_plan = [
                    ('GPU T4', ['new', '-s', session, '--gpu', 'T4'], 5),
                    ('TPU v5e-1 (--tpu v5e1)', ['new', '-s', session, '--tpu', 'v5e1'], 0),
                ]
            elif gpu_req != 'NONE':
                provision_plan = [(f'GPU {args.gpu}', ['new', '-s', session, '--gpu', args.gpu], 0)]
            else:
                provision_plan = [('CPU runtime', ['new', '-s', session], 0)]

            idx = 0
            provisioned = False
            while idx < len(provision_plan):
                label, new_args, pause_s = provision_plan[idx]
                print(
                    f'[ColabSubmit] Provisioning Colab Free-Tier session {session!r} ({label}, version={version})...',
                    flush=True,
                )
                try:
                    res = run_colab(cfg_path, *new_args, check=True, capture=True)
                    if res.stdout:
                        print(res.stdout, end='', flush=True)
                    if res.stderr:
                        print(res.stderr, end='', flush=True)
                    provisioned = True
                    break
                except subprocess.CalledProcessError as exc:
                    if exc.stdout:
                        print(exc.stdout, end='', flush=True)
                    if exc.stderr:
                        print(exc.stderr, end='', flush=True)
                    err_txt = f'{exc.stdout or ""}\n{exc.stderr or ""}'
                    is_412 = 'Allocation refused (precondition failed)' in err_txt
                    run_colab(cfg_path, 'stop', '-s', session, check=False)
                    if is_412 and 'GPU T4' in label and idx + 1 < len(provision_plan):
                        # Skip duplicate T4 attempt on 412 and jump straight to TPU fallback
                        idx = len(provision_plan) - 1
                        cfg_path = tmp / f'sessions_retry_{idx}.json'
                        print('[ColabSubmit] T4 GPU unavailable; falling back to Free-Tier Cloud TPU v5e-1 (--tpu v5e1)...', flush=True)
                        continue
                    if idx + 1 >= len(provision_plan):
                        raise
                    idx += 1
                    cfg_path = tmp / f'sessions_retry_{idx}.json'
                    if 'TPU v5e-1' in provision_plan[idx][0]:
                        print('[ColabSubmit] T4 GPU unavailable; falling back to Free-Tier Cloud TPU v5e-1 (--tpu v5e1)...', flush=True)
                    elif pause_s > 0:
                        print(f'[ColabSubmit] Transient provisioning failure; cooling down {pause_s}s before retry...', flush=True)
                        time.sleep(pause_s)
            assert provisioned

            chunked_upload(cfg_path, session, tar_path, '/content/xhange_colab_bundle.tar.gz')

            print('[ColabSubmit] Installing onnx + onnxruntime + tokenizers on Colab VM...', flush=True)
            run_colab(cfg_path, 'install', '-s', session, 'onnx>=1.17.0', 'onnxruntime', 'tokenizers', 'onnxscript')

            runner_py = (
                f'SCRIPT = {args.script!r}\n'
                f'EXPORT_SCRIPT = {args.export_script!r}\n'
                f'VERSION = {version!r}\n'
                + """
import os, subprocess, sys, tarfile, threading, time

with tarfile.open('/content/xhange_colab_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall('/content')

env = {
    **os.environ,
    'PYTHONPATH': '/content/xhange/xdata-local-distill:/content/xhange/xdata-pipelines',
    'TOKENIZERS_PARALLELISM': 'false',
    'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1',
    'PYTHONUNBUFFERED': '1',
}
cwd = '/content/xhange/xdata-local-distill'

def run_streaming(cmd):
    last_emit = [time.monotonic()]
    done = threading.Event()
    def heartbeat():
        while not done.wait(30.0):
            idle = time.monotonic() - last_emit[0]
            if idle >= 28.0:
                print(f'[Colab Heartbeat] subprocess active (idle {idle:.0f}s): {cmd[-1]}', flush=True)
                last_emit[0] = time.monotonic()
    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            last_emit[0] = time.monotonic()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
    finally:
        done.set()
        hb.join(timeout=2.0)

try:
    import torch
    if not torch.cuda.is_available():
        try:
            import torch_xla  # noqa: F401
        except ImportError:
            print('[Colab VM] Installing torch_xla[tpu] for Cloud TPU runtime...', flush=True)
            subprocess.run(
                [sys.executable, '-m', 'pip', 'install', '-q', 'torch_xla[tpu]', '-f', 'https://storage.googleapis.com/libtpu-releases/index.html'],
                check=False,
            )
except Exception as exc:
    print(f'[Colab VM] Accelerator precheck note: {exc}', flush=True)

print(f'[Colab VM] Starting {SCRIPT} on Colab accelerator...', flush=True)
run_streaming([sys.executable, '-u', SCRIPT])
if EXPORT_SCRIPT:
    print(f'[Colab VM] Starting {EXPORT_SCRIPT}...', flush=True)
    run_streaming([sys.executable, '-u', EXPORT_SCRIPT])

with tarfile.open('/content/xhange_colab_outputs.tar.gz', 'w:gz', compresslevel=3) as out_tf:
    for rel in (
        f'checkpoints/xdata_unified_{VERSION}_trainable.pt',
        f'checkpoints/calibration_{VERSION}.json',
        f'checkpoints/metrics_report_{VERSION}_onnx.json',
        f'onnx_bundle_{VERSION}',
    ):
        p = os.path.join(cwd, rel)
        if os.path.exists(p):
            out_tf.add(p, arcname=rel)
print('COLAB_REMOTE_PIPELINE_COMPLETE', flush=True)
"""
            )
            print(f'[ColabSubmit] Executing {args.script} + {args.export_script} remotely on Colab {args.gpu}...', flush=True)
            run_colab(cfg_path, 'exec', '-s', session, '--timeout', '600', input_text=runner_py)

            out_tar = tmp / 'xhange_colab_outputs.tar.gz'
            print('[ColabSubmit] Downloading trained artifacts archive from Colab...', flush=True)
            chunked_download(cfg_path, session, '/content/xhange_colab_outputs.tar.gz', out_tar)
            with tarfile.open(out_tar, 'r:gz') as tf:
                tf.extractall(DISTILL_ROOT)
            reconstruct_full_ckpt(version)
            print(f'[ColabSubmit] ALL DONE in {time.time() - t0:.1f}s -> artifacts saved to {DISTILL_ROOT}', flush=True)
        finally:
            print(f'[ColabSubmit] Releasing Colab session {session!r}...', flush=True)
            run_colab(cfg_path, 'stop', '-s', session, check=False)


if __name__ == '__main__':
    main()
