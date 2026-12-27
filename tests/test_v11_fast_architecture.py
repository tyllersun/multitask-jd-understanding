"""Unit and integration tests for XData V11 Fast Architecture & Exp 15 Pareto Suite."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPELINES_ROOT = (
    Path(os.environ['XDATA_PIPELINES_ROOT']).resolve()
    if os.environ.get('XDATA_PIPELINES_ROOT')
    else next(
        (d / 'xdata-pipelines' for d in (ROOT, *ROOT.parents) if (d / 'xdata-pipelines').is_dir()),
        ROOT.parent / 'xdata-pipelines',
    )
)
for p in (str(PIPELINES_ROOT), str(ROOT / 'src'), str(ROOT / 'experiments'), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import onnx  # noqa: F401
    import onnxruntime as ort  # noqa: F401
    from tokenizers import Tokenizer
    from tokenizers.models import Unigram, WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    import torch
    import torch.nn as nn

    from benchmark_study.run_exp15_v11_pareto import (
        _SimpleHFWrapperTokenizer,
        _asymmetric_pu_loss_per_win,
        _build_banded_span_and_bio_targets_v11,
        run_smoke_mode,
        run_train_mode,
    )
    from export_onnx_v11 import (
        V11OnnxRuntimeRunner,
        export_v11_onnx_bundle,
    )
    from model_v11_fast import (
        LightweightMetaEncoder,
        MetaEmbeddingCache,
        OutlierClippedQATLinear,
        PerTaskMultiQueryAttnPool,
        RotaryCrossChunkFusionV11,
        SharedMultiQueryAttnPool,
        V11ModelConfig,
        XDataUnifiedModelV11Fast,
        _ClippedLinearExport,
        attach_v11_ffn_qat,
        compact_kept_tokens,
        compute_speculative_gate_loss,
        compute_v11_distillation_loss,
        init_v11_student_from_teacher,
    )
    from raw_chunker_v11 import (
        build_sentence_keep_targets_v11,
        collate_active_windows_v11,
        pack_raw_job_windows_v11,
        pack_raw_jobs_batch_v11,
        split_body_sentences_v11,
    )
    from vocab_pruner_v11 import (
        prune_embedding_weight,
        prune_tokenizer_json,
        verify_pruned_tokenizer_roundtrip,
    )

    HAS_V11_DEPS = True
except ImportError:
    HAS_V11_DEPS = False


def _make_word_tok_file(path: Path, vocab_size: int = 256) -> tuple[Path, object]:
    vocab = {'<s>': 0, '<pad>': 1, '</s>': 2, '<unk>': 3, 'query:': 4, '[title]': 5, '[body]': 6}
    words = [
        'Senior', 'Backend', 'Engineer', 'Python', 'FastAPI', 'PostgreSQL', 'Docker', 'Kubernetes',
        'Requirements:', 'Responsibilities:', 'About', 'Us:', 'Great', 'benefits', 'free', 'snacks.',
        'Build', 'APIs.', 'Must', 'have', 'SQL', 'Linux.', 'Company', 'mission', 'team', 'events.',
    ]
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    while len(vocab) < vocab_size:
        vocab[f'w{len(vocab)}'] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))

    class _HFShim:
        def __init__(self, t):
            self.t = t

        def __call__(self, texts, *, truncation=True, max_length=384, return_offsets_mapping=True):
            single = isinstance(texts, str)
            items = [texts] if single else list(texts)
            if truncation:
                self.t.enable_truncation(max_length=max_length)
            encs = self.t.encode_batch(items)
            ids = [list(e.ids) for e in encs]
            offs = [list(e.offsets) for e in encs]
            if single:
                return {'input_ids': ids[0], 'offset_mapping': offs[0]}
            return {'input_ids': ids, 'offset_mapping': offs}

    return path, _HFShim(tok)


@unittest.skipUnless(HAS_V11_DEPS, 'requires torch, transformers, tokenizers, onnx, onnxruntime')
class TestV11FastArchitecture(unittest.TestCase):
    def test_1_sentence_aligned_chunker_and_exact_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, tok = _make_word_tok_file(Path(tmp) / 'tok.json')
            body = 'About Us: Great benefits free snacks.\nRequirements: Python FastAPI PostgreSQL.\nResponsibilities: Build APIs.'
            sents = split_body_sentences_v11(body)
            self.assertGreaterEqual(len(sents), 3)
            # Strict zero overlap between consecutive sentences
            for (_, prev_e), (nxt_s, _) in zip(sents[:-1], sents[1:]):
                self.assertGreaterEqual(nxt_s, prev_e)

            packed = pack_raw_job_windows_v11('Senior Backend Engineer', body, tok, max_windows=6, max_window_tokens=128)
            self.assertEqual(packed['has_title'], 1)
            win = packed['windows'][0]
            self.assertEqual(len(win['ids']), len(win['sentence_ids']))
            # Every body token maps to 1..len(sentence_char_spans) and matches raw substring
            for tid, ib, (rs, re_i), sid in zip(win['ids'], win['is_body'], win['raw_offsets'], win['sentence_ids']):
                if ib == 1:
                    self.assertGreaterEqual(sid, 1)
                    self.assertLessEqual(sid, len(win['sentence_char_spans']))
                    self.assertTrue(len(body[rs:re_i]) > 0)
                else:
                    self.assertEqual(sid, 0)

            py_pos = body.find('Python')
            tgts, val = build_sentence_keep_targets_v11(
                [win['sentence_char_spans']],
                [0],
                [[(py_pos, py_pos + len('Python'))]],
            )
            self.assertEqual(float(tgts[0].sum().item()), 1.0)
            self.assertEqual(float(val[0, :len(win['sentence_char_spans'])].sum().item()), float(len(win['sentence_char_spans'])))

    def test_2_active_window_2d_collation_and_cross_chunk_doc_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, tok = _make_word_tok_file(Path(tmp) / 'tok.json')
            rows = [
                {'title': 'Backend Engineer', 'body': ''},  # K=1
                {
                    'title': 'Senior Backend Engineer',
                    'body': '\n'.join(['About Us: Great benefits free snacks.'] * 12 + ['Requirements: Python FastAPI.']),
                },  # K >= 2
            ]
            packed = pack_raw_jobs_batch_v11(rows, tok, max_windows=6, max_window_tokens=48)
            self.assertEqual(len(packed[0]['windows']), 1)
            self.assertGreaterEqual(len(packed[1]['windows']), 2)
            col = collate_active_windows_v11(packed, pad_id=1)
            self.assertEqual(col['num_docs'], 2)
            self.assertEqual(col['active_windows'], len(packed[0]['windows']) + len(packed[1]['windows']))
            self.assertGreater(col['padding_saved_frac'], 0.0)

            # Verify doc 0 output in RotaryCrossChunkFusionV11 is invariant to perturbations in doc 1
            cc = RotaryCrossChunkFusionV11(hidden_size=64, num_layers=2, bottleneck_dim=32).eval()
            N_w = col['active_windows']
            L = col['input_ids'].shape[1]
            h_in = torch.randn((N_w, L, 64))
            h_mut = h_in.clone()
            h_mut[col['doc_ids'] == 1] *= 10.0
            out_a = cc(h_in, col['attention_mask'], col['doc_ids'], col['win_pos_ids'])
            out_b = cc(h_mut, col['attention_mask'], col['doc_ids'], col['win_pos_ids'])
            max_diff_doc0 = (out_a[col['doc_ids'] == 0] - out_b[col['doc_ids'] == 0]).abs().max().item()
            self.assertLess(max_diff_doc0, 1e-6)

    def test_3_early_zone_gate_e2e_gradients_bypass_and_compaction(self):
        cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=256,
            num_layers=4,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            split_layer=2,
            enable_early_gate=True,
            meta_hidden_size=32,
            meta_intermediate_size=64,
            meta_num_heads=2,
            num_l2=12,
            num_l1=4,
            role_dim=32,
        )
        model = XDataUnifiedModelV11Fast(cfg).train()
        with tempfile.TemporaryDirectory() as tmp:
            _, tok = _make_word_tok_file(Path(tmp) / 'tok.json')
            rows = [
                {'title': 'Backend Engineer', 'body': 'About Us: Great benefits.\nRequirements: Python FastAPI SQL.'},
                {'title': 'Data Scientist', 'body': 'Company mission free snacks.\nRequirements: Docker Kubernetes Linux.'},
            ]
            col = collate_active_windows_v11(pack_raw_jobs_batch_v11(rows, tok, max_windows=4, max_window_tokens=64))
            co_ids = torch.full((2, 6), 7, dtype=torch.long)
            co_att = torch.ones((2, 6), dtype=torch.long)
            out = model(
                col['input_ids'], col['attention_mask'], col['is_title_mask'], col['is_body_mask'],
                col['sentence_ids'], col['doc_ids'], col['win_pos_ids'], col['has_title'],
                co_input_ids=co_ids, co_attention_mask=co_att,
                ind_input_ids=co_ids, ind_attention_mask=co_att,
                has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                prune_mode='soft',
            )
            # Test 6x asymmetric gate loss + downstream Industry & QF loss reach gate & bypass params
            s_tgt = torch.zeros_like(out['sent_gate_logits'])
            s_tgt[:, 1] = 1.0
            g_loss = compute_speculative_gate_loss(
                out['sent_gate_logits'], s_tgt, out['sent_valid_mask'], pos_weight=6.0, target_keep_rate=0.45,
            )
            loss = g_loss['loss'] + out['industry_logits'].sum() * 0.01 + out['quality_flag_logits'].sum() * 0.01
            loss.backward()
            self.assertIsNotNone(model.early_zone_gate.gate_head.weight.grad)
            self.assertGreater(model.early_zone_gate.gate_head.weight.grad.abs().sum().item(), 0.0)
            self.assertIsNotNone(model.pruned_ind_bypass.weight.grad)
            self.assertIsNotNone(model.qf_early_skip.weight.grad)

            # Verify hard compaction shrinks sequence length and records kept_indices
            model.eval()
            with torch.no_grad():
                out_h = model(
                    col['input_ids'], col['attention_mask'], col['is_title_mask'], col['is_body_mask'],
                    col['sentence_ids'], col['doc_ids'], col['win_pos_ids'], col['has_title'],
                    co_input_ids=co_ids, co_attention_mask=co_att,
                    ind_input_ids=co_ids, ind_attention_mask=co_att,
                    has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                    prune_mode='hard_compact', threshold=0.99, min_keep_ratio=0.25,
                )
            self.assertLess(out_h['h_out'].shape[1], col['input_ids'].shape[1])
            self.assertEqual(out_h['kept_indices'].shape[:2], out_h['h_out'].shape[:2])

            # Check compact_kept_tokens floor invariant
            h_e = torch.randn((1, 20, 16))
            att = torch.ones((1, 20), dtype=torch.long)
            it = torch.zeros((1, 20), dtype=torch.long); it[0, :4] = 1
            ib = torch.zeros((1, 20), dtype=torch.long); ib[0, 4:20] = 1
            kp = torch.zeros((1, 20), dtype=torch.float32)
            comp = compact_kept_tokens(h_e, att, it, ib, kp, threshold=0.9, min_keep_ratio=0.25)
            # 4 title/non-body + ceil(16 * 0.25) = 4 body = 8 kept tokens
            self.assertEqual(comp['h_kept'].shape[1], 8)

    def test_4_distill_init_ffn_pruning_and_outlier_qat(self):
        t_cfg = V11ModelConfig(
            backbone_from_config=True, vocab_size=256, num_layers=6, hidden_size=64,
            intermediate_size=192, num_attention_heads=4, meta_hidden_size=32,
            meta_intermediate_size=64, meta_num_heads=2, num_l2=10, num_l1=4, role_dim=32,
        )
        s_cfg = V11ModelConfig(
            backbone_from_config=True, vocab_size=128, num_layers=3, hidden_size=64,
            intermediate_size=128, num_attention_heads=4, meta_hidden_size=32,
            meta_intermediate_size=64, meta_num_heads=2, num_l2=10, num_l1=4, role_dim=32,
        )
        teacher = XDataUnifiedModelV11Fast(t_cfg).eval()
        student = XDataUnifiedModelV11Fast(s_cfg)
        info = init_v11_student_from_teacher(student, teacher, new_to_old_vocab=list(range(128)))
        self.assertEqual(len(info['mapped_layers']), 3)
        self.assertEqual(info['pruned_ffn_layers'], 3)
        self.assertEqual(info['vocab_gathered'], 128)

        replaced = attach_v11_ffn_qat(student, clip_val=6.0, qat_enabled=True)
        self.assertEqual(replaced, 3)
        for layer in student.encoder.encoder.layer:
            self.assertIsInstance(layer.output.dense, OutlierClippedQATLinear)

        # Verify outlier clamping + distillation backward
        lin = OutlierClippedQATLinear(nn.Linear(8, 4), clip_val=6.0, qat_enabled=True)
        y = lin(torch.tensor([[100.0] + [0.0] * 7]))
        self.assertTrue(torch.isfinite(y).all())
        d_res = compute_v11_distillation_loss(
            {'l2_logits': torch.randn((2, 11), requires_grad=True), 'z_doc': torch.randn((2, 32), requires_grad=True)},
            {'l2_logits': torch.randn((2, 11)), 'z_doc': torch.randn((2, 32))},
        )
        d_res['loss'].backward()

    def test_5_meta_encoder_lru_cache_and_shared_mq_pool(self):
        meta = LightweightMetaEncoder(vocab_size=128, hidden_size=32, num_layers=2, num_attention_heads=4, intermediate_size=64).eval()
        v = meta(torch.ones((2, 6), dtype=torch.long), torch.ones((2, 6), dtype=torch.long))
        self.assertEqual(v.shape, (2, 32))

        cache = MetaEmbeddingCache(max_size=2)
        self.assertIsNone(cache.get('TSMC'))
        cache.put('TSMC', np.ones((32,), dtype=np.float32))
        self.assertIsNotNone(cache.get('  tsmc '))  # case & space normalized hit
        self.assertEqual(cache.stats()['hits'], 1)
        self.assertEqual(cache.stats()['misses'], 1)

        pool = SharedMultiQueryAttnPool(dim=64, hidden=32, out_dim=48, n_queries_per_task=2)
        h = torch.randn((3, 10, 64))
        att = torch.ones((3, 10), dtype=torch.long)
        doc_oh = torch.tensor([[1, 0], [1, 0], [0, 1]], dtype=torch.float32)
        outs = pool(h, att, doc_oh, (None, torch.ones((3, 10)), None, torch.zeros((3, 10)), None))
        self.assertEqual(set(outs.keys()), {'ind', 'sen', 'mgr', 'ai', 'sec'})
        for t in outs.values():
            self.assertEqual(t.shape, (2, 48))

    def test_6_vocab_pruner_unigram_and_embedding_gather(self):
        # Build a valid small Unigram tokenizer.json in temp dir
        pieces = [
            ['<s>', 0.0], ['<pad>', 0.0], ['</s>', 0.0], ['<unk>', 0.0],
            ['\u2581', -1.8], ['▁Python', -2.0], ['▁FastAPI', -2.5], ['▁資料', -3.0], ['工程', -3.5],
            ['▁unused_ru', -8.0], ['▁unused_ar', -9.0], ['<mask>', 0.0],
        ]
        # Fill to 64 pieces with fallback ASCII chars + extra unused
        for ch in list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.:')[:40]:
            pieces.insert(-1, [ch, -5.0])
        while len(pieces) < 64:
            pieces.insert(-1, [f'extra_{len(pieces)}', -10.0])
        mask_id = len(pieces) - 1
        tok_obj = {
            'version': '1.0',
            'truncation': None,
            'padding': None,
            'added_tokens': [
                {'id': 0, 'content': '<s>', 'single_word': False, 'lstrip': False, 'rstrip': False, 'normalized': False, 'special': True},
                {'id': 1, 'content': '<pad>', 'single_word': False, 'lstrip': False, 'rstrip': False, 'normalized': False, 'special': True},
                {'id': 2, 'content': '</s>', 'single_word': False, 'lstrip': False, 'rstrip': False, 'normalized': False, 'special': True},
                {'id': 3, 'content': '<unk>', 'single_word': False, 'lstrip': False, 'rstrip': False, 'normalized': False, 'special': True},
                {'id': mask_id, 'content': '<mask>', 'single_word': False, 'lstrip': True, 'rstrip': False, 'normalized': False, 'special': True},
            ],
            'normalizer': None,
            'pre_tokenizer': {'type': 'Metaspace', 'replacement': '\u2581', 'prepend_scheme': 'always'},
            'post_processor': {
                'type': 'TemplateProcessing',
                'single': [{'SpecialToken': {'id': '<s>', 'type_id': 0}}, {'Sequence': {'id': 'A', 'type_id': 0}}, {'SpecialToken': {'id': '</s>', 'type_id': 0}}],
                'pair': [{'SpecialToken': {'id': '<s>', 'type_id': 0}}, {'Sequence': {'id': 'A', 'type_id': 0}}, {'SpecialToken': {'id': '</s>', 'type_id': 0}}, {'Sequence': {'id': 'B', 'type_id': 0}}, {'SpecialToken': {'id': '</s>', 'type_id': 0}}],
                'special_tokens': {'<s>': {'id': '<s>', 'ids': [0], 'tokens': ['<s>']}, '</s>': {'id': '</s>', 'ids': [2], 'tokens': ['</s>']}},
            },
            'decoder': {'type': 'Metaspace', 'replacement': '\u2581', 'prepend_scheme': 'always'},
            'model': {'type': 'Unigram', 'unk_id': 3, 'vocab': pieces},
        }
        with tempfile.TemporaryDirectory() as tmp:
            orig_p = Path(tmp) / 'orig_tok.json'
            pruned_p = Path(tmp) / 'pruned_tok.json'
            remap_p = Path(tmp) / 'remap.json'
            orig_p.write_text(json.dumps(tok_obj, ensure_ascii=False), encoding='utf-8')

            sample_texts = ['Python FastAPI 資料工程'] * 10
            res = prune_tokenizer_json(
                orig_p, sample_texts, pruned_p, target_vocab_size=32, remap_out_path=remap_p,
            )
            self.assertEqual(res['new_vocab_size'], 32)
            rt = verify_pruned_tokenizer_roundtrip(pruned_p, sample_texts)
            self.assertEqual(rt['vocab_size'], 32)
            self.assertLess(rt['unk_rate'], 0.05)

            orig_w = torch.randn((len(pieces), 16))
            pruned_w = prune_embedding_weight(orig_w, res['new_to_old_id'])
            self.assertEqual(pruned_w.shape, (32, 16))
            for new_i, old_i in enumerate(res['new_to_old_id']):
                self.assertTrue(torch.equal(pruned_w[new_i], orig_w[old_i]))

    def test_7_split_onnx_export_parity_and_no_duplicate_encoders(self):
        for enable_eg in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                tok_p, _ = _make_word_tok_file(Path(tmp) / 'tok.json', vocab_size=256)
                cfg = V11ModelConfig(
                    backbone_from_config=True,
                    vocab_size=256,
                    num_layers=4,
                    hidden_size=64,
                    intermediate_size=128,
                    num_attention_heads=4,
                    split_layer=2,
                    enable_early_gate=enable_eg,
                    meta_hidden_size=32,
                    meta_intermediate_size=64,
                    meta_num_heads=2,
                    num_l2=12,
                    num_l1=4,
                    role_dim=32,
                )
                model = XDataUnifiedModelV11Fast(cfg).eval()
                if enable_eg:
                    # Keep ~100% of valid tokens under threshold for clean FP32 parity check
                    with torch.no_grad():
                        model.early_zone_gate.gate_head.bias.fill_(10.0)

                out_dir = Path(tmp) / f'bundle_{int(enable_eg)}'
                manifest = export_v11_onnx_bundle(
                    model,
                    tok_p,
                    out_dir,
                    quantize_int8=True,
                    quantize_ffn_output=True,
                    quantize_word_embeddings=False,
                    keep_fp32=True,
                )
                expected_mode = 'split_meta_early_deep' if enable_eg else 'split_meta_main'
                self.assertEqual(manifest['export_mode'], expected_mode)
                for stem, info in manifest['artifacts'].items():
                    self.assertEqual(info['fp32_stats']['duplicate_encoder_copies'], 0, f'Duplicate encoder in {stem}')
                    self.assertEqual(info['int8_stats']['duplicate_encoder_copies'], 0, f'Duplicate encoder in {stem}')
                    self.assertEqual(info['int8_stats']['fp32_encoder_linear_matmuls'], 0, f'FP32 leakage in {stem}')

                # Numerical parity FP32 PyTorch vs FP32 ONNX (dynamic B=2, N_win=3 -> B!=N_win)
                ids = torch.full((3, 14), 5, dtype=torch.long)
                att = torch.ones((3, 14), dtype=torch.long)
                att[1, 10:] = 0
                it = torch.zeros((3, 14), dtype=torch.long); it[:, 1:4] = 1
                ib = torch.zeros((3, 14), dtype=torch.long); ib[:, 5:12] = 1
                ib = ib * att
                sids = torch.zeros((3, 14), dtype=torch.long); sids[:, 5:9] = 1; sids[:, 9:12] = 2; sids = sids * ib
                doc_ids = torch.tensor([0, 0, 1], dtype=torch.long)
                wpos = torch.tensor([0, 1, 0], dtype=torch.long)
                ht = torch.tensor([1.0, 0.0], dtype=torch.float32)
                co_ids = torch.full((2, 6), 8, dtype=torch.long)
                co_att = torch.ones((2, 6), dtype=torch.long)

                with torch.no_grad():
                    pt_out = model(
                        ids, att, it, ib, sids, doc_ids, wpos, ht,
                        co_input_ids=co_ids, co_attention_mask=co_att,
                        ind_input_ids=co_ids, ind_attention_mask=co_att,
                        has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                        prune_mode='hard_compact' if enable_eg else 'none',
                    )

                runner_fp32 = V11OnnxRuntimeRunner(
                    out_dir, use_int8=False, intra_op_num_threads=1, graph_optimization='basic',
                )
                vco_fp32 = runner_fp32.meta_sess.run(None, {'input_ids': co_ids.numpy(), 'attention_mask': co_att.numpy()})[0]
                ort_fp32 = runner_fp32.run_batch(
                    {
                        'input_ids': ids, 'attention_mask': att, 'is_title_mask': it, 'is_body_mask': ib,
                        'sentence_ids': sids, 'doc_ids': doc_ids, 'win_pos_ids': wpos, 'has_title': ht,
                    },
                    v_co=vco_fp32, v_ind_raw=vco_fp32, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
                )
                for pt_k, ort_k in (
                    ('l2_logits', 'role_l2_logits'),
                    ('industry_logits', 'industry_logits'),
                    ('quality_flag_logits', 'quality_flag_logits'),
                    ('banded_span_scores', 'banded_span_scores'),
                ):
                    diff = np.abs(pt_out[pt_k].numpy() - ort_fp32[ort_k]).max()
                    self.assertLess(diff, 1e-3, f'Parity mismatch for {pt_k} ({expected_mode}): {diff}')

                # INT8 runner dynamic shape execution
                runner_int8 = V11OnnxRuntimeRunner(out_dir, use_int8=True, intra_op_num_threads=1)
                ort_int8 = runner_int8.run_batch(
                    {
                        'input_ids': ids, 'attention_mask': att, 'is_title_mask': it, 'is_body_mask': ib,
                        'sentence_ids': sids, 'doc_ids': doc_ids, 'win_pos_ids': wpos, 'has_title': ht,
                    },
                    v_co=vco_fp32, v_ind_raw=vco_fp32, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
                )
                self.assertTrue(np.isfinite(ort_int8['role_l2_logits']).all())

    def test_8_exp15_smoke_runner_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_smoke_mode(
                Path(tmp),
                ['arm1_6l_distill', 'arm3_6l_ffn2048_qat', 'arm4_6l_earlygate_r45'],
            )
            self.assertEqual(summary['mode'], 'smoke')
            self.assertIn('arm1_6l_distill', summary['arms'])
            self.assertIn('arm3_6l_ffn2048_qat', summary['arms'])
            self.assertIn('arm4_6l_earlygate_r45', summary['arms'])
            self.assertEqual(summary['arms']['arm4_6l_earlygate_r45']['export_mode'], 'split_meta_early_deep')

    def test_9_v11_optimizations_meta_svd_bucket_and_subclauses(self):
        # 1. Sub-clause splitting (max_sent_chars=120) preserves strict zero-overlap contiguous spans
        long_para = 'Backend engineer Python FastAPI PostgreSQL Docker Kubernetes Redis Kafka microservices deployment automation' * 3
        sub_spans = split_body_sentences_v11(long_para)
        self.assertGreaterEqual(len(sub_spans), 3)
        for idx, (s, e) in enumerate(sub_spans):
            self.assertLessEqual(e - s, 120)
            if idx > 0:
                self.assertEqual(s, sub_spans[idx - 1][1])

        # 2. MetaEncoder SVD init + Meta Vector Distillation
        t_cfg = V11ModelConfig(
            backbone_from_config=True, vocab_size=256, num_layers=2, hidden_size=64, intermediate_size=128,
            num_attention_heads=4, split_layer=1, enable_early_gate=False, meta_hidden_size=32,
            meta_intermediate_size=64, meta_num_heads=2, num_l2=8, num_l1=3, role_dim=32,
        )
        teacher = XDataUnifiedModelV11Fast(t_cfg).eval()
        s_cfg = V11ModelConfig(
            backbone_from_config=True, vocab_size=128, num_layers=2, hidden_size=64, intermediate_size=96,
            num_attention_heads=4, split_layer=1, enable_early_gate=False, meta_hidden_size=32,
            meta_intermediate_size=64, meta_num_heads=2, num_l2=8, num_l1=3, role_dim=32,
        )
        student = XDataUnifiedModelV11Fast(s_cfg)
        init_info = init_v11_student_from_teacher(student, teacher, new_to_old_vocab=list(range(128)))
        self.assertTrue(init_info['meta_svd_init'])

        s_vec = torch.randn((2, 32), requires_grad=True)
        t_vec = torch.randn((2, 64))
        d_loss = compute_v11_distillation_loss(
            {'l2_logits': torch.randn((2, 9)), 'v_co': s_vec},
            {'l2_logits': torch.randn((2, 9)), 'v_co': t_vec},
            meta_distill_proj=student.meta_distill_proj,
            has_co=torch.tensor([1.0, 0.0]),
        )
        self.assertGreater(float(d_loss['meta_loss'].item()), 0.0)

        # 3. Length-Bucketed ONNX Micro-Batching exact parity (bucket_docs=2 vs bucket_docs=0)
        for enable_eg in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                tok_p, _ = _make_word_tok_file(Path(tmp) / 'tok.json', vocab_size=256)
                m_cfg = V11ModelConfig(
                    backbone_from_config=True, vocab_size=256, num_layers=4, hidden_size=64, intermediate_size=128,
                    num_attention_heads=4, split_layer=2, enable_early_gate=enable_eg, meta_hidden_size=32,
                    meta_intermediate_size=64, meta_num_heads=2, num_l2=8, num_l1=3, role_dim=32,
                )
                model = XDataUnifiedModelV11Fast(m_cfg).eval()
                if enable_eg:
                    with torch.no_grad():
                        model.early_zone_gate.gate_head.bias.fill_(2.0)
                bdir = Path(tmp) / f'bundle_b_{int(enable_eg)}'
                export_v11_onnx_bundle(
                    model, tok_p, bdir, quantize_int8=False, quantize_word_embeddings=False, keep_fp32=True,
                )
                runner = V11OnnxRuntimeRunner(bdir, use_int8=False, intra_op_num_threads=1, graph_optimization='basic')
                # 4 variable-length docs across 5 windows
                ids = torch.full((5, 20), 1, dtype=torch.long)
                att = torch.zeros((5, 20), dtype=torch.long)
                lens = [8, 18, 12, 7, 19]
                for wi, ln in enumerate(lens):
                    ids[wi, :ln] = 6 + wi
                    att[wi, :ln] = 1
                it = torch.zeros((5, 20), dtype=torch.long); it[:, 1:3] = 1
                ib = torch.zeros((5, 20), dtype=torch.long); ib[:, 4:] = 1; ib = ib * att
                sids = torch.zeros((5, 20), dtype=torch.long); sids[:, 4:9] = 1; sids[:, 9:] = 2; sids = sids * ib
                batch = {
                    'input_ids': ids, 'attention_mask': att, 'is_title_mask': it, 'is_body_mask': ib,
                    'sentence_ids': sids, 'doc_ids': torch.tensor([0, 1, 2, 2, 3]), 'win_pos_ids': torch.tensor([0, 0, 0, 1, 0]),
                    'has_title': torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                }
                vco = np.random.RandomState(3).randn(4, 32).astype(np.float32)
                flat = runner.run_batch(batch, v_co=vco, v_ind_raw=vco, has_co=np.ones(4, np.float32), has_ind_raw=np.ones(4, np.float32), bucket_docs=0)
                buck = runner.run_batch(batch, v_co=vco, v_ind_raw=vco, has_co=np.ones(4, np.float32), has_ind_raw=np.ones(4, np.float32), bucket_docs=2)
                for k in ('role_l2_logits', 'industry_logits', 'quality_flag_logits'):
                    diff = np.abs(flat[k] - buck[k]).max()
                    self.assertLess(diff, 1e-3, f'Bucket parity mismatch for {k} (eg={enable_eg}): {diff}')

        # 4. Production run_train_mode end-to-end smoke (flagged + span details + gate_sweep + top-level golden)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tok_p, _ = _make_word_tok_file(tmp_p / 'tok.json', vocab_size=256)
            data_p = tmp_p / 'mini_splits.jsonl'
            gold_p = tmp_p / 'mini_golden.jsonl'
            rows = []
            for i in range(18):
                sp = 'train' if i < 10 else ('flagged_train' if i < 12 else ('tier1_test' if i < 15 else ('flagged_test' if i < 17 else 'v5_new12_test')))
                qf = 'title_body_mismatch' if 'flagged' in sp else 'clean'
                rows.append({
                    'split': sp,
                    'title': 'Senior Python Backend Engineer',
                    'body': 'Must know Python FastAPI PostgreSQL Docker. Benefits: annual leave.',
                    'company_name': 'XData Corp' if i % 2 == 0 else '',
                    'industry_raw': 'Software' if i % 3 == 0 else '',
                    'role_id': 'backend_engineer',
                    'secondary_l2_role': 'devops_engineer' if i % 2 == 0 else None,
                    'industry_vertical': 'software_internet_ai',
                    'seniority_level': 'senior',
                    'is_people_manager': 'false',
                    'ai_adoption_level': 'none',
                    'quality_flag': qf,
                    'is_oot': False,
                    'skills': [{'term': 'Python', 'skill_category': 'programming_language', 'assertion': 'required'}],
                    'dataset_origin': 'wave6_v101' if i % 2 == 0 else 'wave2_50k_al',
                })
            data_p.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            gold_p.write_text('\n'.join([
                json.dumps({'title': 'Backend', 'body': 'Python PostgreSQL', 'role_id': 'backend_engineer', 'is_oot': False}),
                json.dumps({'title': 'Chef', 'body': 'Cooking restaurant', 'role_id': 'unknown', 'is_oot': True}),
            ]), encoding='utf-8')
            rep = run_train_mode(
                tmp_p / 'train_out',
                ['arm4_6l_earlygate_r45'],
                data_jsonl=data_p,
                golden_jsonl=gold_p,
                teacher_ckpt=None,
                tokenizer_json=tok_p,
                epochs=1,
                batch_size=4,
                max_steps=2,
                use_amp=False,
            )
            a4 = rep['arms']['arm4_6l_earlygate_r45']
            self.assertIn('qf_eval', a4)
            self.assertIn('thr_0.45', a4['gate_sweep'])
            self.assertIn('golden_l2_acc', a4['golden_eval'])

    def test_10_v11_positive_weighted_span_distill_pu_loss_and_resume(self) -> None:
        torch.manual_seed(7)
        # 1. Verify valid_band exposure + higher gradient on positive teacher span cells than negatives
        cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=128,
            num_layers=2,
            hidden_size=64,
            intermediate_size=96,
            num_attention_heads=4,
            split_layer=1,
            enable_early_gate=False,
            meta_hidden_size=32,
            meta_intermediate_size=64,
            meta_num_heads=2,
            num_l2=8,
            num_l1=3,
            role_dim=32,
        )
        m = XDataUnifiedModelV11Fast(cfg)
        bs_s = torch.full((2, 10, 16), -6.0)
        bs_s[0, 2, 1] = -2.0
        bs_s[0, 4, 2] = 0.5  # hard false-positive (student > -1.5 while teacher = -6.0)
        bs_s = bs_s.clone().requires_grad_(True)
        bs_t = torch.full((2, 10, 16), -6.0)
        bs_t[0, 2, 1] = 2.0  # positive teacher peak
        valid_b = torch.ones((2, 10, 16), dtype=torch.bool)
        d = compute_v11_distillation_loss(
            {'l2_logits': torch.zeros((2, 9)), 'banded_span_scores': bs_s},
            {'l2_logits': torch.zeros((2, 9)), 'banded_span_scores': bs_t},
            span_weight=1.5,
            valid_span_mask=valid_b,
        )
        d['loss'].backward()
        pos_grad = float(bs_s.grad[0, 2, 1].abs().item())
        hfp_grad = float(bs_s.grad[0, 4, 2].abs().item())
        neg_grad = float(bs_s.grad[1, 5, 3].abs().item())
        self.assertGreater(pos_grad, 0.0)
        self.assertGreater(hfp_grad, neg_grad * 5.0)

        # 2. Verify forward returns valid_band and PU-Banded Span + BIO GT targets work cleanly
        rows = [
            {
                'split': 'train',
                'title': 'Senior Backend Engineer',
                'body': 'Must know Python and Docker. Also Python experience is great. Not PHP.',
                'skills': [{'term': 'Python', 'skill_category': 'programming_language', 'assertion': 'required'}],
                'negated_skills': [{'term': 'PHP'}],
            },
            {
                'split': 'flagged_train',
                'title': 'Spam',
                'body': 'Python Docker',
                'skills': [{'term': 'Python'}],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tok_p, _ = _make_word_tok_file(tmp_p / 'tok.json', vocab_size=256)
            tok = _SimpleHFWrapperTokenizer(tok_p)
            pk = pack_raw_jobs_batch_v11(rows, tok, max_windows=2, max_window_tokens=64)
            col = collate_active_windows_v11(pk, pad_id=1)
            out = m(
                col['input_ids'].clamp(max=127),
                col['attention_mask'],
                col['is_title_mask'],
                col['is_body_mask'],
                col['sentence_ids'],
                col['doc_ids'],
                col['win_pos_ids'],
                col['has_title'],
                prune_mode='none',
            )
            self.assertIn('valid_band', out)
            y_sp, pu_ign, noise_neg, y_bio, sk_m = _build_banded_span_and_bio_targets_v11(
                col['raw_offsets_list'],
                col['doc_ids'].tolist(),
                rows,
                int(out['banded_span_scores'].shape[1]),
                max_width=int(m.span_head.max_width),
            )
            # Multiple occurrences of 'Python' in doc 0 -> >=2 positives
            self.assertGreaterEqual(int((y_sp[0] > 0.5).sum().item()), 2)
            self.assertGreaterEqual(int((y_bio[0] == 1).sum().item()), 2)
            # Negated 'PHP' in doc 0
            self.assertGreaterEqual(int(noise_neg[0].sum().item()), 1)
            # Sharp PU boundaries: no partial-overlap ignoring on clean doc 0
            self.assertFalse(bool(pu_ign[0].any().item()))
            # Flagged doc 1 masked out from PU & BIO
            self.assertTrue(bool(pu_ign[1].all().item()))
            self.assertEqual(float(sk_m[1].item()), 0.0)
            pu_v = _asymmetric_pu_loss_per_win(y_sp, out['banded_span_scores'], out['valid_band'], pu_ign, noise_neg)
            self.assertTrue(torch.isfinite(pu_v).all())

            # 3. Verify warm-start QAT resume & Skill Span F1 reporting in run_train_mode
            data_p = tmp_p / 'splits.jsonl'
            gold_p = tmp_p / 'gold.jsonl'
            t_rows = []
            for i in range(12):
                sp = 'train' if i < 6 else ('flagged_train' if i < 8 else ('tier1_test' if i < 10 else 'flagged_test'))
                t_rows.append({
                    'split': sp,
                    'title': 'Senior Python Engineer',
                    'body': 'Must know Python Docker PostgreSQL.',
                    'company_name': 'XData',
                    'industry_raw': 'Software',
                    'role_id': 'backend_engineer',
                    'industry_vertical': 'software_internet_ai',
                    'seniority_level': 'senior',
                    'is_people_manager': 'false',
                    'ai_adoption_level': 'none',
                    'quality_flag': 'clean' if 'flagged' not in sp else 'title_body_mismatch',
                    'is_oot': False,
                    'skills': [{'term': 'Python', 'skill_category': 'programming_language', 'assertion': 'required'}],
                })
            data_p.write_text('\n'.join(json.dumps(r) for r in t_rows), encoding='utf-8')
            gold_p.write_text('\n'.join([
                json.dumps({
                    'title': 'Backend',
                    'body': 'Must know Python Docker.',
                    'gold_l2': 'backend_engineer',
                    'is_oot': False,
                    'skills': [{'term': 'Python', 'skill_category': 'programming_language', 'assertion': 'required'}],
                }),
                json.dumps({'title': 'Chef', 'body': 'Cooking restaurant', 'gold_l2': 'unknown', 'is_oot': True}),
            ]), encoding='utf-8')

            out1 = tmp_p / 'run1'
            rep1 = run_train_mode(
                out1,
                ['arm3_6l_ffn2048_qat'],
                data_jsonl=data_p,
                golden_jsonl=gold_p,
                teacher_ckpt=None,
                tokenizer_json=tok_p,
                epochs=1,
                batch_size=4,
                max_steps=1,
                use_amp=False,
            )
            a3_1 = rep1['arms']['arm3_6l_ffn2048_qat']
            self.assertIn('skill_f1', a3_1['tier1_eval'])
            self.assertIn('golden_l2_acc', a3_1['golden_eval'])
            self.assertIn('skill_f1', a3_1['golden_eval'])

            arm1_dir = out1 / 'arm3_6l_ffn2048_qat'
            rep2 = run_train_mode(
                tmp_p / 'run2',
                ['arm3_6l_ffn2048_qat'],
                data_jsonl=data_p,
                golden_jsonl=gold_p,
                teacher_ckpt=None,
                tokenizer_json=tok_p,
                epochs=1,
                batch_size=4,
                max_steps=2,
                use_amp=False,
                resume_student_ckpt=arm1_dir / 'arm3_6l_ffn2048_qat.pt',
                resume_tokenizer_json=arm1_dir / 'tokenizer_pruned.json',
                resume_vocab_remap=arm1_dir / 'vocab_remap.json',
                span_warmup_steps=1,
            )
            self.assertEqual(rep2['arms']['arm3_6l_ffn2048_qat']['opt_steps'], 2)
            self.assertIn('skill_f1', rep2['arms']['arm3_6l_ffn2048_qat']['tier1_eval'])

    def test_11_v11_frozen_backbone_hybrid_span_refiner_zero_regression(self) -> None:
        torch.manual_seed(11)
        cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=128,
            num_layers=2,
            hidden_size=64,
            intermediate_size=96,
            num_attention_heads=4,
            split_layer=1,
            enable_early_gate=False,
            meta_hidden_size=32,
            meta_intermediate_size=64,
            meta_num_heads=2,
            num_l2=8,
            num_l1=3,
            role_dim=32,
            span_refiner_mode='hybrid_conv_attn',
            span_refiner_dim=64,
        )
        m = XDataUnifiedModelV11Fast(cfg)
        m.span_zone_head.load_state_dict(m.zone_head.state_dict())
        frozen_span_prefixes = ('span_refiner.', 'span_zone_head.', 'span_ctx_refine.', 'span_ctx_gate', 'span_head.')
        for pn, p in m.named_parameters():
            p.requires_grad_(any(pn.startswith(pfx) for pfx in frozen_span_prefixes))
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tok_p, _ = _make_word_tok_file(tmp_p / 'tok.json', vocab_size=128)
            tok = _SimpleHFWrapperTokenizer(tok_p)
            rows = [
                {
                    'split': 'train',
                    'title': 'Backend Engineer',
                    'body': 'Must know Python Docker PostgreSQL and Kubernetes.',
                    'skills': [{'term': 'Python'}, {'term': 'Docker'}],
                },
                {
                    'split': 'train',
                    'title': 'Data Scientist',
                    'body': 'Experience with PyTorch ONNX and SQL.',
                    'skills': [{'term': 'PyTorch'}, {'term': 'SQL'}],
                },
            ]
            pk = pack_raw_jobs_batch_v11(rows, tok, max_windows=2, max_window_tokens=64)
            col = collate_active_windows_v11(pk, pad_id=1)
            ids = col['input_ids'].clamp(max=127)
            co_ids = torch.full((2, 6), 5, dtype=torch.long)
            co_att = torch.ones((2, 6), dtype=torch.long)

            m.eval()
            with torch.no_grad():
                snap = m(
                    ids, col['attention_mask'], col['is_title_mask'], col['is_body_mask'],
                    col['sentence_ids'], col['doc_ids'], col['win_pos_ids'], col['has_title'],
                    co_input_ids=co_ids, co_attention_mask=co_att,
                    ind_input_ids=co_ids, ind_attention_mask=co_att,
                    has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                    prune_mode='none', freeze_backbone_no_grad=True,
                )
            t_out = {
                'l2_logits': torch.zeros_like(snap['l2_logits']),
                'banded_span_scores': torch.full_like(snap['banded_span_scores'], -4.0),
                'zone_logits': snap['zone_logits'].detach().clone(),
                'bio_logits': snap['bio_logits'].detach().clone(),
            }
            t_out['banded_span_scores'][0, 2, 1] = 2.0
            y_sp, pu_ign, noise_neg, y_bio, _ = _build_banded_span_and_bio_targets_v11(
                col['raw_offsets_list'], col['doc_ids'].tolist(), rows,
                int(snap['banded_span_scores'].shape[1]), max_width=int(m.span_head.max_width),
            )

            m.train()
            for _ in range(2):
                opt.zero_grad()
                out = m(
                    ids, col['attention_mask'], col['is_title_mask'], col['is_body_mask'],
                    col['sentence_ids'], col['doc_ids'], col['win_pos_ids'], col['has_title'],
                    co_input_ids=co_ids, co_attention_mask=co_att,
                    ind_input_ids=co_ids, ind_attention_mask=co_att,
                    has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                    prune_mode='none', freeze_backbone_no_grad=True,
                )
                d_res = compute_v11_distillation_loss(
                    out, t_out, logit_weight=0.0, hidden_weight=0.0, span_weight=2.0, meta_weight=0.0,
                    valid_span_mask=out['valid_band'], valid_token_mask=col['attention_mask'],
                )
                pu_v = _asymmetric_pu_loss_per_win(y_sp, out['banded_span_scores'], out['valid_band'], pu_ign, noise_neg)
                loss = d_res['loss'] + 0.35 * pu_v.mean()
                loss.backward()
                opt.step()

            m.eval()
            with torch.no_grad():
                after = m(
                    ids, col['attention_mask'], col['is_title_mask'], col['is_body_mask'],
                    col['sentence_ids'], col['doc_ids'], col['win_pos_ids'], col['has_title'],
                    co_input_ids=co_ids, co_attention_mask=co_att,
                    ind_input_ids=co_ids, ind_attention_mask=co_att,
                    has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                    prune_mode='none', freeze_backbone_no_grad=True,
                )

            for k in ('l2_logits', 'industry_logits', 'quality_flag_logits', 'z_doc'):
                diff = float((snap[k] - after[k]).abs().max().item())
                self.assertEqual(diff, 0.0, f'Frozen backbone regression on {k}: diff={diff}')
            span_diff = float((snap['banded_span_scores'] - after['banded_span_scores']).abs().max().item())
            self.assertGreater(span_diff, 1e-4)

            # ONNX export & INT8 runtime verification
            bdir = tmp_p / 'hybrid_bundle'
            manifest = export_v11_onnx_bundle(
                m, tok_p, bdir, quantize_int8=True, quantize_ffn_output=True,
                quantize_word_embeddings=False, keep_fp32=True,
            )
            for stem, info in manifest['artifacts'].items():
                self.assertEqual(info['fp32_stats']['duplicate_encoder_copies'], 0, f'Dup enc in {stem}')
                self.assertEqual(info['int8_stats']['duplicate_encoder_copies'], 0, f'Dup enc in {stem}')
            r_fp32 = V11OnnxRuntimeRunner(bdir, use_int8=False, intra_op_num_threads=1, graph_optimization='basic')
            r_int8 = V11OnnxRuntimeRunner(bdir, use_int8=True, intra_op_num_threads=1)
            vco = r_fp32.meta_sess.run(None, {'input_ids': co_ids.numpy(), 'attention_mask': co_att.numpy()})[0]
            o_fp32 = r_fp32.run_batch(
                {'input_ids': ids, 'attention_mask': col['attention_mask'], 'is_title_mask': col['is_title_mask'],
                 'is_body_mask': col['is_body_mask'], 'sentence_ids': col['sentence_ids'],
                 'doc_ids': col['doc_ids'], 'win_pos_ids': col['win_pos_ids'], 'has_title': col['has_title']},
                v_co=vco, v_ind_raw=vco, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
            )
            o_int8 = r_int8.run_batch(
                {'input_ids': ids, 'attention_mask': col['attention_mask'], 'is_title_mask': col['is_title_mask'],
                 'is_body_mask': col['is_body_mask'], 'sentence_ids': col['sentence_ids'],
                 'doc_ids': col['doc_ids'], 'win_pos_ids': col['win_pos_ids'], 'has_title': col['has_title']},
                v_co=vco, v_ind_raw=vco, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
            )
            for k in ('role_l2_logits', 'banded_span_scores', 'zone_logits'):
                self.assertEqual(o_fp32[k].shape, o_int8[k].shape)
                self.assertTrue(np.isfinite(o_fp32[k]).all())
                self.assertTrue(np.isfinite(o_int8[k]).all())

    def test_12_planb_8l_features_export_and_parity(self):
        from vocab_pruner_v11 import _is_essential_fallback_piece
        self.assertTrue(_is_essential_fallback_piece('ก'))
        self.assertTrue(_is_essential_fallback_piece('▁ง'))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tok_p, _ = _make_word_tok_file(tmp_p / 'tok.json', vocab_size=256)
            cfg = V11ModelConfig(
                backbone_from_config=True,
                vocab_size=256,
                num_layers=4,
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                split_layer=1,
                enable_early_gate=False,
                meta_num_layers=3,
                meta_hidden_size=48,
                meta_intermediate_size=96,
                meta_num_heads=4,
                tier1_pool_mode='per_task',
                tier1_pool_queries=3,
                enable_ffn_qat=True,
                ffn_keep_clip_on_export=True,
                fp32_last_n_ffn_output=2,
                span_refiner_mode='hybrid_conv_attn',
                span_refiner_dim=64,
                span_refiner_rope=True,
                span_skip_layer=2,
                qf_duty_cos_features=True,
                num_l2=12,
                num_l1=4,
                role_dim=32,
            )
            m = XDataUnifiedModelV11Fast(cfg).eval()
            self.assertIsInstance(m.shared_mq_pool, PerTaskMultiQueryAttnPool)
            self.assertEqual(m.shared_mq_pool.n_q, 3)
            self.assertIsInstance(m.encoder.encoder.layer[0].output.dense, OutlierClippedQATLinear)
            self.assertIsInstance(m.encoder.encoder.layer[1].output.dense, OutlierClippedQATLinear)
            self.assertIsInstance(m.encoder.encoder.layer[2].output.dense, nn.Linear)
            self.assertIsInstance(m.encoder.encoder.layer[3].output.dense, nn.Linear)
            self.assertEqual(m.qf_scalar_skip.in_features, 8)
            self.assertTrue(m.span_refiner.use_rope)
            self.assertIsNotNone(m.span_refiner.mid_skip_proj)

            # Check folded _ClippedLinearExport keeps clip op on layers 0..1
            self.assertIsInstance(m.encoder.encoder.layer[0].output.dense.to_export_linear(), _ClippedLinearExport)

            # Check excluded_non_skills hard-neg mask (non-overlapping + ASCII word-boundary only)
            raw_offs = [[(0, 6), (7, 11), (12, 16), (17, 24)]]  # "Python less team PyTorch"
            y_sp, pu_ign, noise_neg, _, _ = _build_banded_span_and_bio_targets_v11(
                raw_offs,
                [0],
                [{'body': 'Python less team PyTorch', 'skills': [{'term': 'Python'}]}],
                seq_len=4,
                max_width=4,
                excluded_non_skills=['less', 'Python', 'am'],
            )
            self.assertEqual(float(y_sp[0, 0, 0].item()), 1.0)
            self.assertFalse(bool(noise_neg[0, 0, 0].item()))  # protected positive!
            self.assertTrue(bool(noise_neg[0, 1, 0].item()))   # hard-neg 'less'
            self.assertFalse(bool(noise_neg[0, 2, 0].item()))  # 'am' must NOT match inside 'team'!

            # Forward + distill loss with h_fused/h_span & l2_logit_boost
            ids = torch.full((3, 14), 5, dtype=torch.long)
            att = torch.ones((3, 14), dtype=torch.long)
            att[1, 10:] = 0
            it = torch.zeros((3, 14), dtype=torch.long); it[:, 1:4] = 1
            ib = torch.zeros((3, 14), dtype=torch.long); ib[:, 5:12] = 1; ib = ib * att
            sids = torch.zeros((3, 14), dtype=torch.long); sids[:, 5:9] = 1; sids[:, 9:12] = 2; sids = sids * ib
            doc_ids = torch.tensor([0, 0, 1], dtype=torch.long)
            wpos = torch.tensor([0, 1, 0], dtype=torch.long)
            ht = torch.tensor([1.0, 0.0], dtype=torch.float32)
            co_ids = torch.full((2, 6), 8, dtype=torch.long)
            co_att = torch.ones((2, 6), dtype=torch.long)

            from model_v11_fast import set_v11_qat_mode
            set_v11_qat_mode(m, False)
            with torch.no_grad():
                pt_out = m(
                    ids, att, it, ib, sids, doc_ids, wpos, ht,
                    co_input_ids=co_ids, co_attention_mask=co_att,
                    ind_input_ids=co_ids, ind_attention_mask=co_att,
                    has_co=torch.ones(2), has_ind_raw=torch.ones(2),
                    prune_mode='none',
                )
            self.assertIn('h_fused', pt_out)
            t_fake = dict(pt_out)
            t_fake['h_span'] = pt_out['h_out'].detach()
            d_res = compute_v11_distillation_loss(
                pt_out, t_fake, l2_logit_boost=3.0, token_hidden_weight=1.0, span_hidden_weight=0.5,
                valid_token_mask=att,
            )
            self.assertTrue(torch.isfinite(d_res['loss']))

            # Export ONNX & verify Clip + FP32 last 2 FFN output.dense + parity
            bdir = tmp_p / 'planb_bundle'
            manifest = export_v11_onnx_bundle(
                m, tok_p, bdir, quantize_int8=True, quantize_ffn_output=True,
                quantize_word_embeddings=False, keep_fp32=True,
            )
            main_info = manifest['artifacts']['xdata_v11_main']
            self.assertEqual(main_info['fp32_stats']['duplicate_encoder_copies'], 0)
            self.assertEqual(main_info['int8_stats']['duplicate_encoder_copies'], 0)
            self.assertEqual(main_info['quant_summary']['fp32_last_ffn_nodes'], 2)
            self.assertEqual(main_info['int8_stats']['fp32_encoder_linear_matmuls'], 2)
            self.assertGreater(main_info['int8_stats']['int8_encoder_linear_matmuls'], 0)

            fp32_proto = onnx.load(main_info['fp32_path'], load_external_data=False)
            clip_nodes = [n for n in fp32_proto.graph.node if n.op_type == 'Clip']
            self.assertGreaterEqual(len(clip_nodes), 2)

            r_fp32 = V11OnnxRuntimeRunner(bdir, use_int8=False, intra_op_num_threads=1, graph_optimization='basic')
            vco = r_fp32.meta_sess.run(None, {'input_ids': co_ids.numpy(), 'attention_mask': co_att.numpy()})[0]
            o_fp32 = r_fp32.run_batch(
                {'input_ids': ids, 'attention_mask': att, 'is_title_mask': it, 'is_body_mask': ib,
                 'sentence_ids': sids, 'doc_ids': doc_ids, 'win_pos_ids': wpos, 'has_title': ht},
                v_co=vco, v_ind_raw=vco, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
            )
            for pt_k, ort_k in (
                ('l2_logits', 'role_l2_logits'),
                ('industry_logits', 'industry_logits'),
                ('quality_flag_logits', 'quality_flag_logits'),
                ('banded_span_scores', 'banded_span_scores'),
            ):
                diff = float(np.abs(pt_out[pt_k].numpy() - o_fp32[ort_k]).max())
                self.assertLess(diff, 1e-3, f'PlanB parity mismatch {pt_k}: {diff}')

            r_int8 = V11OnnxRuntimeRunner(bdir, use_int8=True, intra_op_num_threads=1)
            o_int8 = r_int8.run_batch(
                {'input_ids': ids, 'attention_mask': att, 'is_title_mask': it, 'is_body_mask': ib,
                 'sentence_ids': sids, 'doc_ids': doc_ids, 'win_pos_ids': wpos, 'has_title': ht},
                v_co=vco, v_ind_raw=vco, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
            )
            for k in ('role_l2_logits', 'industry_logits', 'quality_flag_logits', 'banded_span_scores'):
                self.assertTrue(np.isfinite(o_int8[k]).all())

    def test_wsp_surgery_v113_optimizations(self):
        from benchmark_study.run_exp15_v11_pareto import EXP15_ARMS
        from model_v11_fast import fold_v11_qat_for_export, set_v11_qat_mode

        # 1. Verify EXP15_ARMS definitions (keeping arm6 intact!)
        self.assertIn('arm6_v111_8l_ffn2048_planb', EXP15_ARMS)
        self.assertIn('arm7_v113_8l_wsp_opt', EXP15_ARMS)
        self.assertIn('arm8_v113_7l_wsp_fast', EXP15_ARMS)
        a7 = EXP15_ARMS['arm7_v113_8l_wsp_opt']
        self.assertEqual(a7.span_skip_layer, 3)
        self.assertEqual(a7.meta_num_layers, 2)
        self.assertEqual(a7.meta_hidden_size, 256)
        self.assertEqual(a7.meta_intermediate_size, 768)
        self.assertEqual(a7.fp32_ffn_output_layers, (4, 5, 7))
        self.assertEqual(a7.fp32_attn_output_layers, (4, 5))
        self.assertTrue(a7.wrap_attn_output_qat)
        self.assertEqual(a7.layer_align_pairs[-1], (7, 11))
        self.assertGreater(a7.query_ortho_weight, 0.0)

        a8 = EXP15_ARMS['arm8_v113_7l_wsp_fast']
        self.assertEqual(a8.num_layers, 7)
        self.assertEqual(a8.fp32_ffn_output_layers, (4, 6))
        self.assertEqual(a8.fp32_attn_output_layers, (4,))

        # 2. Config JSON round-trip preserves tuple[int, ...]
        cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=256,
            num_layers=5,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            split_layer=2,
            enable_early_gate=False,
            meta_num_layers=2,
            meta_hidden_size=32,
            meta_intermediate_size=64,
            meta_num_heads=4,
            tier1_pool_mode='per_task',
            tier1_pool_queries=3,
            span_refiner_mode='hybrid_conv_attn',
            span_refiner_dim=48,
            span_refiner_rope=True,
            span_skip_layer=3,
            qf_duty_cos_features=True,
            enable_ffn_qat=True,
            ffn_keep_clip_on_export=True,
            fp32_ffn_output_layers=(1, 4),
            fp32_attn_output_layers=(1, 2),
            wrap_attn_output_qat=True,
            num_l2=12,
            num_l1=4,
            role_dim=32,
        )
        cfg_rt = V11ModelConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        self.assertEqual(cfg_rt.fp32_ffn_output_layers, (1, 4))
        self.assertEqual(cfg_rt.fp32_attn_output_layers, (1, 2))
        self.assertTrue(cfg_rt.wrap_attn_output_qat)

        # 3. Targeted QAT wrapping & skipping for both FFN output.dense and attention.output.dense
        m = XDataUnifiedModelV11Fast(cfg)
        layers = m.encoder.encoder.layer
        for li in range(5):
            if li in (1, 4):
                self.assertNotIsInstance(layers[li].output.dense, OutlierClippedQATLinear)
            else:
                self.assertIsInstance(layers[li].output.dense, OutlierClippedQATLinear)
            if li in (1, 2):
                self.assertNotIsInstance(layers[li].attention.output.dense, OutlierClippedQATLinear)
            else:
                self.assertIsInstance(layers[li].attention.output.dense, OutlierClippedQATLinear)

        # 4. Query orthogonality loss (PerTask & Shared): >0 when correlated, ~0 when orthogonal
        per_pool = PerTaskMultiQueryAttnPool(dim=16, hidden=8, out_dim=8, n_queries_per_task=3)
        with torch.no_grad():
            for t in per_pool.TASK_NAMES:
                per_pool.query_scores[t].weight.copy_(torch.ones((3, 8)))
        l_corr = per_pool.query_orthogonality_loss()
        self.assertAlmostEqual(float(l_corr.item()), 1.0, places=4)
        l_corr.backward()
        self.assertIsNotNone(per_pool.query_scores['ind'].weight.grad)
        with torch.no_grad():
            for t in per_pool.TASK_NAMES:
                per_pool.query_scores[t].weight.zero_()
                per_pool.query_scores[t].weight[:3, :3].copy_(torch.eye(3))
        self.assertLess(float(per_pool.query_orthogonality_loss().item()), 1e-6)

        sh_pool = SharedMultiQueryAttnPool(dim=16, hidden=8, out_dim=8, n_queries_per_task=2)
        with torch.no_grad():
            sh_pool.query_scores.weight.copy_(torch.ones((10, 8)))
        self.assertAlmostEqual(float(sh_pool.query_orthogonality_loss().item()), 1.0, places=4)

        # 5. Multi-layer hidden collection + layer_align_loss + l7_var_reg_loss gradient check
        ids = torch.full((2, 12), 5, dtype=torch.long)
        att = torch.ones((2, 12), dtype=torch.long)
        it = torch.zeros((2, 12), dtype=torch.long); it[:, 1:3] = 1
        ib = torch.zeros((2, 12), dtype=torch.long); ib[:, 4:10] = 1
        sids = torch.zeros((2, 12), dtype=torch.long); sids[:, 4:10] = 1
        doc_ids = torch.tensor([0, 1], dtype=torch.long)
        wpos = torch.tensor([0, 0], dtype=torch.long)
        ht = torch.tensor([1.0, 1.0], dtype=torch.float32)
        co_ids = torch.full((2, 5), 7, dtype=torch.long)
        co_att = torch.ones((2, 5), dtype=torch.long)

        m.train()
        set_v11_qat_mode(m, False)
        out = m(
            ids, att, it, ib, sids, doc_ids, wpos, ht,
            co_input_ids=co_ids, co_attention_mask=co_att,
            ind_input_ids=co_ids, ind_attention_mask=co_att,
            has_co=torch.ones(2), has_ind_raw=torch.ones(2),
            prune_mode='none',
            collect_layer_indices=(1, 3, 4),
        )
        self.assertEqual(set(out['layer_hidden_states'].keys()), {1, 3, 4})
        t_out = {
            'l2_logits': out['l2_logits'].detach(),
            'z_doc': out['z_doc'].detach(),
            'layer_hidden_states': {
                k: (v.detach() + 0.5 * torch.randn_like(v))
                for k, v in out['layer_hidden_states'].items()
            },
        }
        d_res = compute_v11_distillation_loss(
            out, t_out,
            layer_align_pairs=((1, 1), (3, 3), (4, 4)),
            layer_align_weight=0.45,
            l7_var_reg_weight=0.05,
            l7_var_target_std=0.5,
            valid_token_mask=att,
        )
        self.assertGreater(float(d_res['layer_align_loss'].item()), 0.0)
        self.assertGreater(float(d_res['l7_var_reg_loss'].item()), 0.0)
        (d_res['loss'] + 0.015 * m.shared_mq_pool.query_orthogonality_loss()).backward()
        self.assertIsNotNone(layers[1].output.dense.weight.grad)
        self.assertIsNotNone(layers[4].output.dense.weight.grad)

        # 6. Targeted FP32 ONNX export (2 FFN out + 2 attn out = 4 FP32, 30 - 4 = 26 INT8)
        m.eval()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tok_p, _ = _make_word_tok_file(tmp_p / 'tok.json')
            bdir = tmp_p / 'v113_bundle'
            manifest = export_v11_onnx_bundle(
                m, tok_p, bdir,
                quantize_int8=True,
                quantize_ffn_output=True,
                quantize_word_embeddings=False,
                keep_fp32=True,
            )
            self.assertEqual(manifest['fp32_ffn_output_layers'], [1, 4])
            self.assertEqual(manifest['fp32_attn_output_layers'], [1, 2])
            self.assertEqual(manifest['folded_qat_layers'], 6)  # 3 FFN + 3 attn o_proj
            main_info = manifest['artifacts']['xdata_v11_main']
            self.assertEqual(main_info['quant_summary']['fp32_last_ffn_nodes'], 2)
            self.assertEqual(main_info['quant_summary']['fp32_attn_out_nodes'], 2)
            self.assertEqual(main_info['int8_stats']['fp32_encoder_linear_matmuls'], 4)
            self.assertEqual(main_info['int8_stats']['int8_encoder_linear_matmuls'], 5 * 6 - 4)

            r_int8 = V11OnnxRuntimeRunner(bdir, use_int8=True, intra_op_num_threads=1)
            vco = r_int8.meta_sess.run(None, {'input_ids': co_ids.numpy(), 'attention_mask': co_att.numpy()})[0]
            o_int8 = r_int8.run_batch(
                {'input_ids': ids, 'attention_mask': att, 'is_title_mask': it, 'is_body_mask': ib,
                 'sentence_ids': sids, 'doc_ids': doc_ids, 'win_pos_ids': wpos, 'has_title': ht},
                v_co=vco, v_ind_raw=vco, has_co=np.ones(2, np.float32), has_ind_raw=np.ones(2, np.float32),
            )
            for k in ('role_l2_logits', 'industry_logits', 'quality_flag_logits', 'banded_span_scores'):
                self.assertTrue(np.isfinite(o_int8[k]).all())

        # Ensure fold helper works cleanly on a fresh copy too
        m_fold = XDataUnifiedModelV11Fast(cfg)
        self.assertEqual(fold_v11_qat_for_export(m_fold), 6)


if __name__ == '__main__':
    unittest.main()
