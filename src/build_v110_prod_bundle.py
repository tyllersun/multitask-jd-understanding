#!/usr/bin/env python3
"""Package, export span_heads.npz, calibrate acl_calibration.npz, and verify the V11 Arm 3 INT8 ONNX bundle."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from build_v97_acl_calibration import fit_acl_calibration  # noqa: E402
from export_onnx_v97 import _export_span_heads_v97_npz, _numpy_span_details_v97  # noqa: E402
from model_v11_fast import V11ModelConfig, XDataUnifiedModelV11Fast  # noqa: E402
from raw_chunker_v11 import collate_active_windows_v11, pack_raw_jobs_batch_v11  # noqa: E402


def _encode_raw_meta(
    texts: list[str], tok: Tokenizer, vocab_size: int, max_length: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    encs = [tok.encode(t) for t in texts]
    ml = max(4, min(max_length, max((len(e.ids) for e in encs), default=4)))
    ids = np.ones((len(texts), ml), dtype=np.int64)
    att = np.zeros((len(texts), ml), dtype=np.int64)
    for bi, enc in enumerate(encs):
        sl = min(ml, len(enc.ids))
        if sl > 0:
            arr = np.clip(np.asarray(enc.ids[:sl], dtype=np.int64), 0, vocab_size - 1)
            ids[bi, :sl] = arr
            att[bi, :sl] = (arr != 1).astype(np.int64)
    return ids, att


def build_v110_prod_bundle(
    *,
    arm3_dir: Path,
    v100_manifest: Path,
    dev_jsonl: Path,
    out_dir: Path,
    threads: int = 4,
    batch_size: int = 8,
    thr_ascii: float = 0.25,
    thr_cjk: float = 0.50,
    min_dev_l2_acc: float = 0.80,
) -> dict:
    """Assemble a production-ready V11 INT8 ONNX bundle with calibrated Stage-2 and ACL artifacts."""
    t0 = time.time()
    src_onnx_dir = arm3_dir / 'onnx_bundle'
    src_ckpt = arm3_dir / 'arm3_6l_ffn2048_qat.pt'
    out_dir.mkdir(parents=True, exist_ok=True)

    for fn in ('xdata_v11_main_int8.onnx', 'xdata_v11_meta_encoder_int8.onnx', 'tokenizer.json'):
        shutil.copy2(src_onnx_dir / fn, out_dir / fn)

    ckpt = torch.load(str(src_ckpt), map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    zero_emb = int((sd['encoder.embeddings.word_embeddings.weight'].float().norm(dim=1) < 1e-6).sum().item())
    if zero_emb > 100:
        raise RuntimeError(f'Corrupted checkpoint: {zero_emb} zero embedding rows!')

    tok = Tokenizer.from_file(str(out_dir / 'tokenizer.json'))
    vocab_size = int(tok.get_vocab_size())
    cfg_d = ckpt.get('config') or {}
    cfg = V11ModelConfig(
        backbone_from_config=True,
        vocab_size=vocab_size,
        num_layers=int(cfg_d.get('num_layers', 6)),
        hidden_size=int(cfg_d.get('hidden_size', 768)),
        intermediate_size=int(cfg_d.get('intermediate_size', 2048)),
        num_attention_heads=int(cfg_d.get('num_attention_heads', 12)),
        split_layer=int(cfg_d.get('split_layer', 2)),
        enable_early_gate=bool(cfg_d.get('enable_early_gate', False)),
        enable_ffn_qat=False,
        num_l2=int(cfg_d.get('num_l2', 93)),
        num_l1=int(cfg_d.get('num_l1', 16)),
        span_refiner_mode=str(cfg_d.get('span_refiner_mode', 'hybrid_conv_attn')),
        span_refiner_dim=int(cfg_d.get('span_refiner_dim', 256)),
    )
    model = XDataUnifiedModelV11Fast(cfg)
    model.load_state_dict(sd, strict=True)
    model.eval()

    w_l2 = sd['role_head.w_l2'].detach().float().numpy()
    w_oot = sd['role_head.w_oot'].detach().float().numpy()

    span_npz_path = out_dir / 'span_heads.npz'
    _export_span_heads_v97_npz(model, span_npz_path)

    # Stage-2 NumPy vs PyTorch numerical parity check
    rng = np.random.default_rng(42)
    h_np = rng.normal(0.0, 0.5, size=(16, cfg.hidden_size)).astype(np.float32)
    z_np = rng.normal(0.0, 1.0, size=(16, 5)).astype(np.float32)
    s_np = np.array([1, 2, 4, 7, 10], dtype=np.int64)
    e_np = np.array([1, 4, 6, 9, 13], dtype=np.int64)
    with np.load(span_npz_path) as sp_npz:
        sp_w = {k: sp_npz[k] for k in sp_npz.files}
    cat_np, asrt_np = _numpy_span_details_v97(h_np, z_np, s_np, e_np, sp_w)
    with torch.no_grad():
        h_t = torch.from_numpy(h_np).unsqueeze(0)
        z_t = torch.from_numpy(z_np).unsqueeze(0)
        b_t = torch.zeros(len(s_np), dtype=torch.long)
        cat_t, asrt_t = model.span_head.forward_span_details(
            h_t, z_t, b_t, torch.from_numpy(s_np), torch.from_numpy(e_np)
        )
    cat_diff = float(np.max(np.abs(cat_np - cat_t.numpy())))
    asrt_diff = float(np.max(np.abs(asrt_np - asrt_t.numpy())))
    if cat_diff >= 1e-4 or asrt_diff >= 1e-4:
        raise AssertionError(f'Stage-2 span parity failed: cat={cat_diff}, assert={asrt_diff}')
    del model, sd, ckpt

    manifest = json.loads(v100_manifest.read_text(encoding='utf-8'))
    manifest['model_name'] = 'xdata-unified-onnx-v97'
    manifest['version'] = 'v110'
    manifest['arch_variant'] = 'xdata_v11_fast'
    manifest['chunker_version'] = 'v11_sentence_aligned'
    manifest['onnx_filename'] = 'xdata_v11_main_int8.onnx'
    manifest['meta_onnx_filename'] = 'xdata_v11_meta_encoder_int8.onnx'
    manifest['meta_max_tokens'] = 24
    manifest['window_overlap_chars'] = 0

    calib = dict(manifest.get('calibration') or {})
    calib['backbone'] = 'intfloat/multilingual-e5-base (V11 6L FFN2048 Outlier-QAT 50K pruned)'
    calib['max_windows'] = 6
    calib['max_window_tokens'] = 384
    calib['overlap_chars'] = 0
    calib['t2'] = 1.0
    calib['t1'] = 1.0
    calib['alpha'] = 0.0
    calib['thr_ascii'] = float(thr_ascii)
    calib['thr_cjk'] = float(thr_cjk)
    calib['span_thresholds'] = {
        'ascii_settle_min_prob': round(1.0 / (1.0 + math.exp(-float(thr_ascii))), 4),
        'cjk_settle_min_prob': round(1.0 / (1.0 + math.exp(-float(thr_cjk))), 4),
    }
    manifest['calibration'] = calib

    dev_rows = []
    with dev_jsonl.open(encoding='utf-8') as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get('split') == 'dev':
                dev_rows.append(r)
    if not dev_rows:
        raise ValueError(f'No split="dev" rows found in {dev_jsonl}')

    l2_labels = list(manifest['vocab']['l2_labels'])
    l1_labels = list(manifest['vocab']['l1_labels'])
    parent_l1_idx = list(manifest['vocab']['parent_l1_idx'])
    ind_labels = list(manifest['tier1_vocab']['industry_labels'])
    num_l2 = len(l2_labels)
    l2_to_idx = {k: i for i, k in enumerate(l2_labels)}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False

    meta_sess = ort.InferenceSession(
        str(out_dir / 'xdata_v11_meta_encoder_int8.onnx'),
        sess_options=opts,
        providers=['CPUExecutionProvider'],
    )
    main_sess = ort.InferenceSession(
        str(out_dir / 'xdata_v11_main_int8.onnx'),
        sess_options=opts,
        providers=['CPUExecutionProvider'],
    )
    role_fetches = ['role_l2_logits', 'role_l1_logits', 'industry_logits', 'z_doc']
    ro = ort.RunOptions()
    ro.only_execute_path_to_fetches = True

    tok.enable_truncation(max_length=384)
    tok.no_padding()

    def _tok_call(texts, *, truncation: bool = True, max_length: int = 384, return_offsets_mapping: bool = True):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if truncation:
            tok.enable_truncation(max_length=max_length)
        encs = tok.encode_batch(items)
        ids = [list(e.ids) for e in encs]
        offs = [list(e.offsets) for e in encs]
        if single:
            return {'input_ids': ids[0], 'offset_mapping': offs[0]} if return_offsets_mapping else {'input_ids': ids[0]}
        return {'input_ids': ids, 'offset_mapping': offs} if return_offsets_mapping else {'input_ids': ids}

    packed_all = pack_raw_jobs_batch_v11(dev_rows, _tok_call, max_windows=6, max_window_tokens=384)
    order = sorted(
        range(len(dev_rows)),
        key=lambda i: (len(packed_all[i]['windows']), max(w['length'] for w in packed_all[i]['windows'])),
    )

    n_rows = len(dev_rows)
    l2_logits = np.zeros((n_rows, num_l2 + 1), dtype=np.float32)
    l1_logits = np.zeros((n_rows, len(l1_labels) + 1), dtype=np.float32)
    z_doc = np.zeros((n_rows, int(w_l2.shape[1])), dtype=np.float32)
    ind_logits = np.zeros((n_rows, len(ind_labels)), dtype=np.float32)

    bs = max(1, int(batch_size))
    for b_idx in range((n_rows + bs - 1) // bs):
        idxs = order[b_idx * bs : (b_idx + 1) * bs]
        sub_rows = [dev_rows[i] for i in idxs]
        sub_packed = [packed_all[i] for i in idxs]
        col = collate_active_windows_v11(sub_packed, pad_id=1)

        co_texts = [str(r.get('company_name') or '').strip()[:80] for r in sub_rows]
        ind_texts = [
            '' if str(r.get('source') or '').strip().lower() == 'taiwanjobs' else str(r.get('industry_raw') or '').strip()[:80]
            for r in sub_rows
        ]
        co_ids, co_att = _encode_raw_meta(co_texts, tok, vocab_size, max_length=24)
        ind_ids, ind_att = _encode_raw_meta(ind_texts, tok, vocab_size, max_length=24)
        hco = np.asarray([1.0 if s else 0.0 for s in co_texts], dtype=np.float32)
        hind = np.asarray([1.0 if s else 0.0 for s in ind_texts], dtype=np.float32)

        v_co = meta_sess.run(None, {'input_ids': co_ids, 'attention_mask': co_att})[0].astype(np.float32) * hco[:, None]
        v_ind = meta_sess.run(None, {'input_ids': ind_ids, 'attention_mask': ind_att})[0].astype(np.float32) * hind[:, None]

        feed = {
            'input_ids': np.clip(col['input_ids'].numpy(), 0, vocab_size - 1).astype(np.int64),
            'attention_mask': col['attention_mask'].numpy().astype(np.int64),
            'is_title_mask': col['is_title_mask'].numpy().astype(np.int64),
            'is_body_mask': col['is_body_mask'].numpy().astype(np.int64),
            'doc_ids': col['doc_ids'].numpy().astype(np.int64),
            'win_pos_ids': col['win_pos_ids'].numpy().astype(np.int64),
            'has_title': col['has_title'].numpy().astype(np.float32),
            'v_co': v_co,
            'v_ind_raw': v_ind,
            'has_co': hco,
            'has_ind_raw': hind,
        }
        outs = dict(zip(role_fetches, main_sess.run(role_fetches, feed, ro), strict=True))
        for bi, orig_i in enumerate(idxs):
            l2_logits[orig_i] = outs['role_l2_logits'][bi]
            l1_logits[orig_i] = outs['role_l1_logits'][bi]
            ind_logits[orig_i] = outs['industry_logits'][bi]
            z_doc[orig_i] = outs['z_doc'][bi]

    y_l2 = np.asarray(
        [
            num_l2 if bool(r.get('is_oot')) else l2_to_idx.get(str(r.get('role_id') or '').strip(), num_l2)
            for r in dev_rows
        ],
        dtype=np.int64,
    )
    in_mask = y_l2 < num_l2
    dev_l2_acc = float(np.mean(np.argmax(l2_logits[in_mask, :num_l2], axis=1) == y_l2[in_mask]))
    if dev_l2_acc < min_dev_l2_acc:
        raise RuntimeError(f'Dev L2 accuracy {dev_l2_acc:.4f} dropped below {min_dev_l2_acc:.2f}!')

    arrays, meta = fit_acl_calibration(
        l2_logits,
        l1_logits,
        z_doc,
        ind_logits,
        y_l2,
        w_l2=w_l2,
        w_oot=w_oot,
        parent_l1_idx=parent_l1_idx,
        num_ind=len(ind_labels),
        cal_t1=1.0,
        cal_t2=1.0,
        cal_alpha=0.0,
    )
    np.savez(out_dir / meta['acl_calibration_file'], **arrays)

    manifest['acl_calibration_file'] = meta['acl_calibration_file']
    manifest['conformal'] = meta['conformal']
    manifest['osr_calibration'] = meta['osr_calibration']
    manifest['multiview_calibration'] = meta['multiview_calibration']
    calib['conformal'] = meta['conformal']
    calib['osr_calibration'] = meta['osr_calibration']
    calib['multiview_calibration'] = meta['multiview_calibration']
    manifest['calibration'] = calib
    (out_dir / 'model_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')

    total_mb = round(
        sum(
            (out_dir / fn).stat().st_size
            for fn in (
                'model_manifest.json',
                'xdata_v11_main_int8.onnx',
                'xdata_v11_meta_encoder_int8.onnx',
                'span_heads.npz',
                'tokenizer.json',
                meta['acl_calibration_file'],
            )
        )
        / (1024 * 1024),
        2,
    )
    summary = {
        'bundle_dir': out_dir.name,
        'version': 'v110',
        'arch_variant': 'xdata_v11_fast',
        'n_dev_rows': n_rows,
        'n_dev_in_tax': int(in_mask.sum()),
        'n_dev_oot': int((~in_mask).sum()),
        'dev_l2_acc': round(dev_l2_acc, 4),
        'span_parity_cat_max_abs_diff': round(cat_diff, 7),
        'span_parity_assert_max_abs_diff': round(asrt_diff, 7),
        'total_bundle_mb': total_mb,
        'elapsed_sec': round(time.time() - t0, 2),
        **meta,
    }
    (out_dir / 'acl_calibration_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Build and calibrate the V11 INT8 ONNX production bundle')
    parser.add_argument('--arm3-dir', type=Path, required=True, help='Dir containing arm3_6l_ffn2048_qat.pt and onnx_bundle/')
    parser.add_argument('--v100-manifest', type=Path, required=True, help='Template model_manifest.json preserving taxonomy/lexicon')
    parser.add_argument('--dev-jsonl', type=Path, required=True, help='Full splits JSONL containing held-out split="dev" rows')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output directory for the assembled V110 bundle')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--thr-ascii', type=float, default=0.25)
    parser.add_argument('--thr-cjk', type=float, default=0.50)
    args = parser.parse_args()

    summary = build_v110_prod_bundle(
        arm3_dir=args.arm3_dir,
        v100_manifest=args.v100_manifest,
        dev_jsonl=args.dev_jsonl,
        out_dir=args.out_dir,
        threads=args.threads,
        batch_size=args.batch_size,
        thr_ascii=args.thr_ascii,
        thr_cjk=args.thr_cjk,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
