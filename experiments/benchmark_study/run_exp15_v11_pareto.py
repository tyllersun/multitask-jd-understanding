"""Exp 15 Speed-vs-Accuracy Pareto Ablation & Architecture Benchmark Suite for XData V11.

Ablation Arms:
  - arm0_v100_ref         : V10.0 12L e5-base (FFN 3072, 250K vocab, monolithic ONNX)
  - arm1_6l_distill       : 6L depth-distilled student (FFN 3072, Split Meta+Main INT8)
  - arm2_8l_distill       : 8L depth-distilled student (FFN 3072, Split Meta+Main INT8)
  - arm3_6l_ffn2048_qat   : 6L + FFN 2048 + Outlier-QAT + SharedPool + 50K Vocab + 2D Active Pack
  - arm4_6l_earlygate_r45 : Arm 3 + Scheme A EarlyZoneGate (Layer 2, r=0.45, 6x recall loss)
  - arm5_8l_earlygate_r45 : 8L + FFN 2048 + Outlier-QAT + Scheme A EarlyZoneGate (Layer 2, r=0.45)

Modes:
  --mode smoke      : Fast synthetic E2E test (<15s) verifying distill + gate loss + QAT + ONNX
  --mode arch-bench : Full-width (768d/12h) ONNX INT8 CPU latency & footprint benchmark (threads=2)
  --mode train      : Full E2E training/distillation/QAT on 145K V5 splits + Golden 300 eval
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = ROOT / 'src'
PIPELINES_ROOT = (
    Path(os.environ['XDATA_PIPELINES_ROOT']).resolve()
    if os.environ.get('XDATA_PIPELINES_ROOT')
    else next(
        (d / 'xdata-pipelines' for d in (ROOT, *ROOT.parents) if (d / 'xdata-pipelines').is_dir()),
        ROOT.parent / 'xdata-pipelines',
    )
)
for _p in (str(PIPELINES_ROOT), str(_SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_onnx_v11 import (  # noqa: E402
    V11OnnxRuntimeRunner,
    export_v11_onnx_bundle,
    inspect_onnx_encoder_stats,
)
from model import SKILL_ASSERTIONS, SKILL_ASSERT_TO_IDX  # noqa: E402
from model_v11_fast import (  # noqa: E402
    V11ModelConfig,
    XDataUnifiedModelV11Fast,
    attach_v11_ffn_qat,
    compute_speculative_gate_loss,
    compute_v11_distillation_loss,
    init_meta_embeddings_from_backbone_svd,
    init_v11_student_from_teacher,
    set_v11_qat_mode,
)
from model_v95_tier1 import (  # noqa: E402
    AI_ADOPTION_LABELS,
    INDUSTRY_LABELS,
    MANAGER_LABELS,
    QUALITY_FLAG_LABELS,
    SENIORITY_SPEC_LABELS,
)
from v8_taxonomy_v4 import SKILL_CATEGORIES_V8  # noqa: E402
from raw_chunker_v11 import (  # noqa: E402
    build_sentence_keep_targets_v11,
    collate_active_windows_v11,
    pack_raw_jobs_batch_v11,
)

try:
    from xdata_pipeline.cleaning.contracts import normalize as _normalize_skill_text  # type: ignore
except Exception:
    def _normalize_skill_text(s: str | None) -> str:
        return ' '.join((s or '').strip().lower().split())


def _is_cjk_text(s: str) -> bool:
    return any('\u4e00' <= ch <= '\u9fff' for ch in s)


_SPAN_LEAD_GLUE_FALLBACK = re.compile(
    r'^(?:與|和|或|及|以及|並|且|的|之|具備|熟悉|精通|擅長|使用|需|須|\band\b|\bor\b|\bwith\b|\bof\b|\bin\b|[\s、，,：:/|｜(（【\[])+|[.;:!?]+',
    re.I,
)
_SPAN_TAIL_GLUE_FALLBACK = re.compile(
    r'(?:與|和|或|及|以及|並|且|的|之|等|\band|\bor|\bwith|\bof|\bin|[\s、，,：:/|｜)）】\].;:!?])+$',
    re.I,
)


def _trim_raw_span_fallback(raw_body: str, rs: int, re_idx: int) -> tuple[int, int]:
    while rs < re_idx:
        sub = raw_body[rs:re_idx]
        m_lead = _SPAN_LEAD_GLUE_FALLBACK.match(sub)
        if m_lead and m_lead.end() > 0:
            rs += m_lead.end()
            continue
        m_tail = _SPAN_TAIL_GLUE_FALLBACK.search(sub)
        if m_tail and m_tail.start() < len(sub):
            re_idx = rs + m_tail.start()
            continue
        break
    return rs, re_idx


try:
    from infer import _trim_raw_span as _trim_raw_span_fn  # type: ignore
except Exception:
    _trim_raw_span_fn = _trim_raw_span_fallback

WORKSPACE_ROOT = ROOT.parent
DEFAULT_145K_JSONL = (
    WORKSPACE_ROOT
    / 'xdata-local-distill/models/jd_unified/golden_eval/data/unified_human_v2/v100_wave5_full_splits_enriched_local.jsonl'
)
DEFAULT_GOLDEN_JSONL = (
    WORKSPACE_ROOT
    / 'xdata-local-distill/models/jd_unified/golden_eval/data/golden_v1_blind_master.jsonl'
)
DEFAULT_V100_BUNDLE = WORKSPACE_ROOT / 'outputs/v100_onnx_bundle'
DEFAULT_V100_CKPT = (
    WORKSPACE_ROOT
    / 'outputs/v100_exp14_staging/exp14_outputs/v100_exp14_outputs/xdata_v95_m14_v100_e5base_145k_wave5_v5.pt'
)


@dataclass(frozen=True)
class Exp15ArmSpec:
    name: str
    num_layers: int
    intermediate_size: int
    vocab_size: int
    enable_early_gate: bool
    split_layer: int
    target_keep_rate: float
    gate_pos_weight: float
    enable_ffn_qat: bool
    quantize_ffn_output: bool
    description: str
    fp32_last_n_ffn_output: int = 0
    fp32_ffn_output_layers: tuple[int, ...] = ()
    fp32_attn_output_layers: tuple[int, ...] = ()
    wrap_attn_output_qat: bool = False
    ffn_keep_clip_on_export: bool = False
    meta_num_layers: int = 2
    meta_hidden_size: int = 256
    meta_intermediate_size: int = 512
    meta_num_heads: int = 4
    meta_pre_distill_steps: int = 150
    tier1_pool_mode: str = 'shared'
    tier1_pool_queries: int = 2
    query_ortho_weight: float = 0.0
    span_refiner_mode_override: str | None = None
    span_refiner_dim_override: int | None = None
    span_refiner_rope: bool = False
    span_skip_layer: int | None = None
    qf_duty_cos_features: bool = False
    l2_logit_boost: float = 1.0
    token_hidden_weight: float = 0.0
    span_hidden_weight: float = 0.0
    layer_align_pairs: tuple[tuple[int, int], ...] = ()
    layer_align_weight: float = 0.0
    l7_var_reg_weight: float = 0.0
    assertion_class_weights: tuple[float, ...] | None = None


EXP15_ARMS: dict[str, Exp15ArmSpec] = {
    'arm0_v100_ref': Exp15ArmSpec(
        name='arm0_v100_ref',
        num_layers=12,
        intermediate_size=3072,
        vocab_size=250002,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=False,
        quantize_ffn_output=False,
        description='V10.0 12L e5-base reference (FFN 3072, 250K vocab, FFN output FP32)',
    ),
    'arm1_6l_distill': Exp15ArmSpec(
        name='arm1_6l_distill',
        num_layers=6,
        intermediate_size=3072,
        vocab_size=250002,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=False,
        quantize_ffn_output=False,
        description='6L depth-distilled student + decoupled Meta ONNX',
    ),
    'arm2_8l_distill': Exp15ArmSpec(
        name='arm2_8l_distill',
        num_layers=8,
        intermediate_size=3072,
        vocab_size=250002,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=False,
        quantize_ffn_output=False,
        description='8L depth-distilled student + decoupled Meta ONNX',
    ),
    'arm3_6l_ffn2048_qat': Exp15ArmSpec(
        name='arm3_6l_ffn2048_qat',
        num_layers=6,
        intermediate_size=2048,
        vocab_size=50000,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=True,
        quantize_ffn_output=True,
        description='6L + FFN 2048 + Outlier-QAT (full INT8) + 2D Active Pack + 50K Vocab',
    ),
    'arm4_6l_earlygate_r45': Exp15ArmSpec(
        name='arm4_6l_earlygate_r45',
        num_layers=6,
        intermediate_size=2048,
        vocab_size=50000,
        enable_early_gate=True,
        split_layer=2,
        target_keep_rate=0.45,
        gate_pos_weight=2.8,
        enable_ffn_qat=True,
        quantize_ffn_output=True,
        description='Arm 3 + Scheme A EarlyZoneGate (Layer 2, r=0.45, calibrated pos_weight=2.8, v_pruned_noise bypass)',
    ),
    'arm5_8l_earlygate_r45': Exp15ArmSpec(
        name='arm5_8l_earlygate_r45',
        num_layers=8,
        intermediate_size=2048,
        vocab_size=50000,
        enable_early_gate=True,
        split_layer=2,
        target_keep_rate=0.45,
        gate_pos_weight=2.8,
        enable_ffn_qat=True,
        quantize_ffn_output=True,
        description='8L + FFN 2048 + Outlier-QAT + Scheme A EarlyZoneGate (Layer 2, r=0.45, calibrated pos_weight=2.8)',
    ),
    'arm6_v111_8l_ffn2048_planb': Exp15ArmSpec(
        name='arm6_v111_8l_ffn2048_planb',
        num_layers=8,
        intermediate_size=2048,
        vocab_size=60000,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=True,
        quantize_ffn_output=True,
        description='V11.1 Plan B: 8L + FFN 2048 + 60K Vocab (Thai) + PerTaskMQPool(3q) + Meta3L384 + Span320(RoPE+L4Skip) + ClippedExport + FP32Last2FFN + 8D QF',
        fp32_last_n_ffn_output=2,
        ffn_keep_clip_on_export=True,
        meta_num_layers=3,
        meta_hidden_size=384,
        meta_intermediate_size=1024,
        meta_num_heads=6,
        meta_pre_distill_steps=800,
        tier1_pool_mode='per_task',
        tier1_pool_queries=3,
        span_refiner_mode_override='hybrid_conv_attn',
        span_refiner_dim_override=320,
        span_refiner_rope=True,
        span_skip_layer=4,
        qf_duty_cos_features=True,
        l2_logit_boost=3.0,
        token_hidden_weight=1.0,
        span_hidden_weight=0.5,
        assertion_class_weights=(1.0, 1.8, 1.3),
    ),
    'arm7_v113_8l_wsp_opt': Exp15ArmSpec(
        name='arm7_v113_8l_wsp_opt',
        num_layers=8,
        intermediate_size=2048,
        vocab_size=60000,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=True,
        quantize_ffn_output=True,
        description='V11.3 WSP-Opt 8L: FFN2048 + 60K Vocab + FP32 FFN(4,5,7) + FP32 o_proj(4,5) + o_proj QAT + Meta2L256(FFN768) + SpanSkipL3 + MultiLayerAlign(L7->T11) + L7VarReg + QueryOrtho',
        fp32_last_n_ffn_output=0,
        fp32_ffn_output_layers=(4, 5, 7),
        fp32_attn_output_layers=(4, 5),
        wrap_attn_output_qat=True,
        ffn_keep_clip_on_export=True,
        meta_num_layers=2,
        meta_hidden_size=256,
        meta_intermediate_size=768,
        meta_num_heads=4,
        meta_pre_distill_steps=800,
        tier1_pool_mode='per_task',
        tier1_pool_queries=3,
        query_ortho_weight=0.015,
        span_refiner_mode_override='hybrid_conv_attn',
        span_refiner_dim_override=320,
        span_refiner_rope=True,
        span_skip_layer=3,
        qf_duty_cos_features=True,
        l2_logit_boost=3.0,
        token_hidden_weight=1.0,
        span_hidden_weight=0.5,
        layer_align_pairs=((2, 3), (4, 6), (5, 8), (6, 10), (7, 11)),
        layer_align_weight=0.45,
        l7_var_reg_weight=0.05,
        assertion_class_weights=(1.0, 1.8, 1.3),
    ),
    'arm8_v113_7l_wsp_fast': Exp15ArmSpec(
        name='arm8_v113_7l_wsp_fast',
        num_layers=7,
        intermediate_size=2048,
        vocab_size=60000,
        enable_early_gate=False,
        split_layer=2,
        target_keep_rate=1.0,
        gate_pos_weight=1.0,
        enable_ffn_qat=True,
        quantize_ffn_output=True,
        description='V11.3 WSP-Fast 7L: Drops redundant L6 + FP32 FFN(4,6) + FP32 o_proj(4) + o_proj QAT + Meta2L256(FFN768) + SpanSkipL3 + MultiLayerAlign(L6->T11) + L7VarReg + QueryOrtho',
        fp32_last_n_ffn_output=0,
        fp32_ffn_output_layers=(4, 6),
        fp32_attn_output_layers=(4,),
        wrap_attn_output_qat=True,
        ffn_keep_clip_on_export=True,
        meta_num_layers=2,
        meta_hidden_size=256,
        meta_intermediate_size=768,
        meta_num_heads=4,
        meta_pre_distill_steps=800,
        tier1_pool_mode='per_task',
        tier1_pool_queries=3,
        query_ortho_weight=0.015,
        span_refiner_mode_override='hybrid_conv_attn',
        span_refiner_dim_override=320,
        span_refiner_rope=True,
        span_skip_layer=3,
        qf_duty_cos_features=True,
        l2_logit_boost=3.0,
        token_hidden_weight=1.0,
        span_hidden_weight=0.5,
        layer_align_pairs=((1, 2), (3, 5), (4, 7), (5, 9), (6, 11)),
        layer_align_weight=0.45,
        l7_var_reg_weight=0.05,
        assertion_class_weights=(1.0, 1.8, 1.3),
    ),
}


def _tokenize_meta_batch(texts: list[str], tok_obj, cap: int, max_length: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize metadata strings with true non-pad attention masks (`pad_id=1` masked to 0)."""
    encs = tok_obj(texts, max_length=max_length, return_offsets_mapping=False)['input_ids']
    ml = max(4, max(len(x) for x in encs))
    ids = np.ones((len(texts), ml), dtype=np.int64)
    att = np.zeros((len(texts), ml), dtype=np.int64)
    for bi, seq in enumerate(encs):
        sl = min(ml, len(seq))
        arr = np.clip(np.asarray(seq[:sl], dtype=np.int64), 0, cap - 1)
        ids[bi, :sl] = arr
        att[bi, :sl] = (arr != 1).astype(np.int64)
    return ids, att


def _build_synthetic_word_tokenizer(path: Path, vocab_size: int = 256) -> Path:
    vocab = {'<s>': 0, '<pad>': 1, '</s>': 2, '<unk>': 3, 'query:': 4, '[title]': 5, '[body]': 6}
    words = [
        'Senior', 'Backend', 'Engineer', 'Python', 'FastAPI', 'PostgreSQL', 'Docker', 'Kubernetes',
        'Requirements:', 'Responsibilities:', 'About', 'Us:', 'Great', 'benefits', 'annual', 'leave.',
        'Build', 'scalable', 'microservices', 'and', 'APIs.', 'Must', 'have', 'SQL', 'Linux', 'Git.',
        'Company', 'mission', 'free', 'snacks', 'team', 'events', 'equal', 'opportunity', 'employer.',
        'Data', 'Scientist', 'PyTorch', 'ONNX', 'Machine', 'Learning', 'Frontend', 'React', 'TypeScript',
    ]
    for w in words:
        if w not in vocab and len(vocab) < vocab_size:
            vocab[w] = len(vocab)
    while len(vocab) < vocab_size:
        vocab[f'tok_{len(vocab)}'] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))
    return path


class _SimpleHFWrapperTokenizer:
    """Thin callable wrapper around `tokenizers.Tokenizer` matching HF fast tokenizer kwargs."""

    def __init__(self, tok_json_path: Path):
        self._tok = Tokenizer.from_file(str(tok_json_path))

    def __call__(self, texts, *, truncation: bool = True, max_length: int = 384, return_offsets_mapping: bool = True):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if truncation:
            self._tok.enable_truncation(max_length=max_length)
        encs = self._tok.encode_batch(items)
        ids = [list(e.ids) for e in encs]
        offs = [list(e.offsets) for e in encs]
        if single:
            return {'input_ids': ids[0], 'offset_mapping': offs[0]} if return_offsets_mapping else {'input_ids': ids[0]}
        return {'input_ids': ids, 'offset_mapping': offs} if return_offsets_mapping else {'input_ids': ids}


def _make_synthetic_jobs(n_jobs: int = 24, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    titles = [
        'Senior Backend Engineer',
        'Data Scientist',
        'Frontend Engineer',
        'DevOps Engineer',
    ]
    boilerplate = 'About Us: Great benefits annual leave free snacks team events equal opportunity employer. '
    skills_pool = [
        ('Python FastAPI PostgreSQL', ['Python', 'FastAPI', 'PostgreSQL']),
        ('Docker Kubernetes SQL Linux', ['Docker', 'Kubernetes', 'SQL', 'Linux']),
        ('PyTorch ONNX Machine Learning', ['PyTorch', 'ONNX', 'Machine Learning']),
        ('React TypeScript Git', ['React', 'TypeScript', 'Git']),
    ]
    rows: list[dict] = []
    for i in range(n_jobs):
        t = titles[i % len(titles)]
        bucket = i % 4
        if bucket == 0:
            body = ''
            gold_terms: list[str] = []
        elif bucket == 1:
            txt, terms = skills_pool[i % len(skills_pool)]
            body = f'Requirements: Must have {txt}.'
            gold_terms = list(terms)
        elif bucket == 2:
            txt, terms = skills_pool[i % len(skills_pool)]
            body = f'Responsibilities: Build scalable microservices and APIs.\nRequirements: {txt}.\n{boilerplate * 4}'
            gold_terms = list(terms)
        else:
            txt, terms = skills_pool[i % len(skills_pool)]
            body = f'{boilerplate * 6}\nRequirements: Must have {txt}.\n{boilerplate * 8}'
            gold_terms = list(terms)

        gold_spans: list[tuple[int, int]] = []
        for term in gold_terms:
            pos = body.find(term)
            if pos >= 0:
                gold_spans.append((pos, pos + len(term)))

        rows.append({
            'job_id': f'syn_{i}',
            'title': t,
            'body': body,
            'company_name': f'Co_{i % 5}',
            'industry_raw': 'Software',
            'l2_label': i % 12,
            'ind_label': i % len(INDUSTRY_LABELS),
            'sen_label': i % len(SENIORITY_SPEC_LABELS),
            'mgr_label': i % len(MANAGER_LABELS),
            'ai_label': i % len(AI_ADOPTION_LABELS),
            'qf_label': 2 if bucket == 0 else 0,
            'gold_skill_spans': gold_spans,
            'bucket': ('title_only', 'short', 'medium', 'long')[bucket],
            'split': 'dev' if rng.random() < 0.25 else 'train',
        })
    return rows


def run_smoke_mode(out_dir: Path, arms: list[str]) -> dict[str, Any]:
    """Fast synthetic E2E verification of Exp 15 arms (teacher->student, E2E loss, QAT, ONNX)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        tok_path = _build_synthetic_word_tokenizer(tmp_p / 'tokenizer.json', vocab_size=256)
        tok = _SimpleHFWrapperTokenizer(tok_path)
        jobs = _make_synthetic_jobs(n_jobs=16, seed=7)
        train_jobs = jobs[:12]
        eval_jobs = jobs[12:]

        # Build a small 4-layer "teacher" for smoke distillation test
        t_cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=256,
            num_layers=4,
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=4,
            max_position_embeddings=514,
            meta_hidden_size=64,
            meta_intermediate_size=128,
            meta_num_heads=4,
            enable_early_gate=False,
            num_l2=16,
            num_l1=6,
            role_dim=64,
        )
        teacher = XDataUnifiedModelV11Fast(t_cfg).eval()

        def _tok_meta(texts: list[str]):
            return _tokenize_meta_batch(texts, tok, 256, max_length=16)

        for arm_name in arms:
            spec = EXP15_ARMS[arm_name]
            t0 = time.time()
            s_layers = 1 if spec.num_layers == 6 else (2 if spec.num_layers == 8 else 3)
            s_inter = 160 if spec.intermediate_size == 2048 else 256
            s_total_layers = max(3 if spec.span_skip_layer is not None else 2, s_layers + (1 if spec.enable_early_gate else 0))
            s_skip = (2 if s_total_layers >= 3 else None) if spec.span_skip_layer is not None else None
            s_fp32_ffn = tuple(i for i in spec.fp32_ffn_output_layers if i < s_total_layers)
            s_fp32_attn = tuple(i for i in spec.fp32_attn_output_layers if i < s_total_layers)
            s_cfg = V11ModelConfig(
                backbone_from_config=True,
                vocab_size=256,
                num_layers=s_total_layers,
                hidden_size=128,
                intermediate_size=s_inter,
                num_attention_heads=4,
                max_position_embeddings=514,
                split_layer=1,
                enable_early_gate=spec.enable_early_gate,
                early_gate_threshold=0.35,
                early_gate_min_keep_ratio=0.25,
                meta_num_layers=spec.meta_num_layers,
                meta_hidden_size=64,
                meta_intermediate_size=128,
                meta_num_heads=4,
                tier1_pool_mode=spec.tier1_pool_mode,
                tier1_pool_queries=spec.tier1_pool_queries,
                enable_ffn_qat=spec.enable_ffn_qat,
                ffn_keep_clip_on_export=spec.ffn_keep_clip_on_export,
                fp32_last_n_ffn_output=min(spec.fp32_last_n_ffn_output, max(0, s_total_layers - 1)),
                fp32_ffn_output_layers=s_fp32_ffn,
                fp32_attn_output_layers=s_fp32_attn,
                wrap_attn_output_qat=spec.wrap_attn_output_qat,
                span_refiner_mode=(spec.span_refiner_mode_override or 'mlp'),
                span_refiner_dim=64 if spec.span_refiner_mode_override else 256,
                span_refiner_rope=spec.span_refiner_rope,
                span_skip_layer=s_skip,
                qf_duty_cos_features=spec.qf_duty_cos_features,
                num_l2=16,
                num_l1=6,
                role_dim=64,
            )
            student = XDataUnifiedModelV11Fast(s_cfg)
            init_info = init_v11_student_from_teacher(student, teacher)
            if spec.enable_ffn_qat:
                attach_v11_ffn_qat(
                    student,
                    clip_val=6.0,
                    qat_enabled=True,
                    keep_clip_on_export=spec.ffn_keep_clip_on_export,
                    skip_last_n_layers=s_cfg.fp32_last_n_ffn_output,
                    skip_ffn_layers=s_cfg.fp32_ffn_output_layers,
                    wrap_attn_output=s_cfg.wrap_attn_output_qat,
                    skip_attn_output_layers=s_cfg.fp32_attn_output_layers,
                )

            packed = pack_raw_jobs_batch_v11(train_jobs[:4], tok, max_windows=4, max_window_tokens=128)
            batch = collate_active_windows_v11(packed, pad_id=1)
            co_ids, co_att = _tok_meta([j['company_name'] for j in train_jobs[:4]])
            ind_ids, ind_att = _tok_meta([j['industry_raw'] for j in train_jobs[:4]])
            hco = torch.ones((4,), dtype=torch.float32)
            hind = torch.ones((4,), dtype=torch.float32)

            with torch.no_grad():
                t_out = teacher(
                    batch['input_ids'],
                    batch['attention_mask'],
                    batch['is_title_mask'],
                    batch['is_body_mask'],
                    batch['sentence_ids'],
                    batch['doc_ids'],
                    batch['win_pos_ids'],
                    batch['has_title'],
                    co_input_ids=torch.tensor(co_ids),
                    co_attention_mask=torch.tensor(co_att),
                    ind_input_ids=torch.tensor(ind_ids),
                    ind_attention_mask=torch.tensor(ind_att),
                    has_co=hco,
                    has_ind_raw=hind,
                    prune_mode='none',
                )

            opt = torch.optim.AdamW(student.parameters(), lr=5e-4)
            student.train()
            losses_seen: list[float] = []
            gate_stats = {}
            for step in range(2):
                opt.zero_grad()
                mode = 'soft' if (spec.enable_early_gate and step == 0) else ('ste' if spec.enable_early_gate else 'none')
                s_out = student(
                    batch['input_ids'],
                    batch['attention_mask'],
                    batch['is_title_mask'],
                    batch['is_body_mask'],
                    batch['sentence_ids'],
                    batch['doc_ids'],
                    batch['win_pos_ids'],
                    batch['has_title'],
                    co_input_ids=torch.tensor(co_ids),
                    co_attention_mask=torch.tensor(co_att),
                    ind_input_ids=torch.tensor(ind_ids),
                    ind_attention_mask=torch.tensor(ind_att),
                    has_co=hco,
                    has_ind_raw=hind,
                    prune_mode=mode,
                )
                d_loss = compute_v11_distillation_loss(s_out, t_out)
                ce_l2 = F.cross_entropy(s_out['l2_logits'], torch.tensor([j['l2_label'] for j in train_jobs[:4]], dtype=torch.long))
                total = d_loss['loss'] + 0.5 * ce_l2
                if spec.enable_early_gate:
                    s_tgt, s_val = build_sentence_keep_targets_v11(
                        batch['sentence_char_spans_list'],
                        batch['doc_ids'],
                        [j['gold_skill_spans'] for j in train_jobs[:4]],
                    )
                    g_res = compute_speculative_gate_loss(
                        s_out['sent_gate_logits'],
                        s_tgt,
                        s_val,
                        pos_weight=spec.gate_pos_weight,
                        target_keep_rate=spec.target_keep_rate,
                    )
                    total = total + g_res['loss']
                    gate_stats = {
                        'mean_keep_rate': g_res['mean_keep_rate'],
                        'pos_recall_at_035': g_res['pos_recall_at_035'],
                        'missed_skill_sent_rate': g_res['missed_skill_sent_rate'],
                    }
                total.backward()
                opt.step()
                losses_seen.append(float(total.detach().item()))

            student.eval()
            set_v11_qat_mode(student, False)
            bundle_dir = out_dir / arm_name
            manifest = export_v11_onnx_bundle(
                student,
                tok_path,
                bundle_dir,
                quantize_int8=True,
                quantize_ffn_output=spec.quantize_ffn_output,
                fp32_last_n_ffn_output=s_cfg.fp32_last_n_ffn_output,
                fp32_ffn_output_layers=s_cfg.fp32_ffn_output_layers,
                fp32_attn_output_layers=s_cfg.fp32_attn_output_layers,
                keep_fp32=True,
            )
            runner_int8 = V11OnnxRuntimeRunner(bundle_dir, use_int8=True, intra_op_num_threads=2)
            eval_packed = pack_raw_jobs_batch_v11(eval_jobs, tok, max_windows=4, max_window_tokens=128)
            eval_batch = collate_active_windows_v11(eval_packed, pad_id=1)
            vco, hco_ev = runner_int8.encode_meta_cached([j['company_name'] for j in eval_jobs], _tok_meta)
            vind, hind_ev = runner_int8.encode_meta_cached([j['industry_raw'] for j in eval_jobs], _tok_meta)
            ort_out = runner_int8.run_batch(eval_batch, v_co=vco, v_ind_raw=vind, has_co=hco_ev, has_ind_raw=hind_ev)

            results[arm_name] = {
                'arm': spec.name,
                'init_info': init_info,
                'losses': losses_seen,
                'gate_stats': gate_stats,
                'export_mode': manifest['export_mode'],
                'artifacts': manifest['artifacts'],
                'eval_l2_shape': list(ort_out['role_l2_logits'].shape),
                'token_keep_rate': float(ort_out['token_keep_rate']),
                'meta_cache': runner_int8.meta_cache.stats(),
                'elapsed_sec': round(time.time() - t0, 3),
            }

    summary = {'mode': 'smoke', 'arms': results}
    (out_dir / 'exp15_smoke_report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def _load_bench_jobs_by_bucket(data_jsonl: Path | None, per_bucket: int = 8) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = {'title_only': [], 'short': [], 'medium': [], 'long': []}
    if data_jsonl is not None and data_jsonl.is_file():
        with data_jsonl.open('r', encoding='utf-8') as f:
            for line in f:
                if all(len(v) >= per_bucket for v in buckets.values()):
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                body = (row.get('body') or '').strip()
                blen = len(body)
                if blen == 0:
                    b = 'title_only'
                elif blen < 300:
                    b = 'short'
                elif blen < 1200:
                    b = 'medium'
                else:
                    b = 'long'
                if len(buckets[b]) < per_bucket:
                    buckets[b].append({
                        'job_id': row.get('job_id', ''),
                        'title': row.get('title') or '',
                        'body': row.get('body') or '',
                        'company_name': row.get('company_name') or '',
                        'industry_raw': row.get('industry_raw') or '',
                    })
    # Fill any empty bucket cleanly
    syn = _make_synthetic_jobs(n_jobs=per_bucket * 4, seed=13)
    for row in syn:
        b = row['bucket']
        if len(buckets[b]) < per_bucket:
            buckets[b].append(row)
    return buckets


def _bench_v100_reference(bundle_dir: Path, buckets: dict[str, list[dict]], threads: int = 2) -> dict[str, Any] | None:
    onnx_p = bundle_dir / 'xdata_unified_v97_int8.onnx'
    tok_p = bundle_dir / 'tokenizer.json'
    if not onnx_p.is_file() or not tok_p.is_file():
        return None
    import onnxruntime as ort
    from raw_chunker_v9 import pack_raw_job_windows_v9

    tok = _SimpleHFWrapperTokenizer(tok_p)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=['CPUExecutionProvider'])
    stats = inspect_onnx_encoder_stats(onnx_p)

    bucket_ms: dict[str, float] = {}
    for bname, rows in buckets.items():
        feeds_list = []
        for r in rows:
            pk = pack_raw_job_windows_v9(r['title'], r['body'], tok, max_windows=6, max_window_tokens=384)
            wins = pk['windows']
            K = len(wins)
            L = max(len(w['ids']) for w in wins)
            ids = np.ones((1, K, L), dtype=np.int64)
            att = np.zeros((1, K, L), dtype=np.int64)
            it = np.zeros((1, K, L), dtype=np.int64)
            ib = np.zeros((1, K, L), dtype=np.int64)
            for wi, w in enumerate(wins):
                wl = len(w['ids'])
                ids[0, wi, :wl] = w['ids']
                att[0, wi, :wl] = 1
                it[0, wi, :wl] = w['is_title']
                ib[0, wi, :wl] = w['is_body']
            co_ids = tok(r.get('company_name') or ' ', max_length=24, return_offsets_mapping=False)['input_ids']
            ind_ids = tok(r.get('industry_raw') or ' ', max_length=24, return_offsets_mapping=False)['input_ids']
            lm = max(4, len(co_ids), len(ind_ids))
            ca = np.zeros((1, lm), dtype=np.int64); ci = np.ones((1, lm), dtype=np.int64)
            ia = np.zeros((1, lm), dtype=np.int64); ii = np.ones((1, lm), dtype=np.int64)
            ci[0, :len(co_ids)] = co_ids; ca[0, :len(co_ids)] = 1
            ii[0, :len(ind_ids)] = ind_ids; ia[0, :len(ind_ids)] = 1
            feeds_list.append({
                'input_ids': ids,
                'attention_mask': att,
                'is_title_mask': it,
                'is_body_mask': ib,
                'chunk_mask': np.ones((1, K), dtype=np.int64),
                'has_title': np.array([1.0 if r.get('title') else 0.0], dtype=np.float32),
                'co_input_ids': ci,
                'co_attention_mask': ca,
                'ind_input_ids': ii,
                'ind_attention_mask': ia,
                'has_co': np.array([1.0 if r.get('company_name') else 0.0], dtype=np.float32),
                'has_ind_raw': np.array([1.0 if r.get('industry_raw') else 0.0], dtype=np.float32),
            })
        sess.run(None, feeds_list[0])
        lat: list[float] = []
        for fd in feeds_list:
            t0 = time.perf_counter()
            sess.run(None, fd)
            lat.append((time.perf_counter() - t0) * 1000.0)
        bucket_ms[bname] = round(statistics.mean(lat), 2)

    return {
        'source': str(onnx_p),
        'onnx_stats': stats,
        'total_size_mb': stats['size_mb'],
        'latency_ms_per_doc': bucket_ms,
    }


def run_arch_bench_mode(
    out_dir: Path,
    arms: list[str],
    *,
    data_jsonl: Path | None,
    v100_bundle: Path,
    threads: int = 2,
    per_bucket: int = 6,
) -> dict[str, Any]:
    """Full-width (`768d, 12h`) CPU ONNX INT8 speed & footprint benchmark across Exp 15 arms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets = _load_bench_jobs_by_bucket(data_jsonl, per_bucket=per_bucket)

    real_tok_path = v100_bundle / 'tokenizer.json'
    if not real_tok_path.is_file():
        real_tok_path = _build_synthetic_word_tokenizer(out_dir / 'fallback_tok.json', vocab_size=512)
    real_tok = _SimpleHFWrapperTokenizer(real_tok_path)
    orig_vocab_size = Tokenizer.from_file(str(real_tok_path)).get_vocab_size()

    def _clamp_vocab_ids(batch_t: dict, target_vocab: int):
        batch_t['input_ids'] = batch_t['input_ids'].clamp(max=target_vocab - 1)
        return batch_t

    def _make_meta_tok_fn(target_vocab: int):
        return lambda texts: _tokenize_meta_batch(texts, real_tok, target_vocab, max_length=24)

    report_arms: dict[str, Any] = {}
    v100_real = _bench_v100_reference(v100_bundle, buckets, threads=threads)
    if v100_real is not None:
        report_arms['v100_deployed_int8'] = v100_real

    for arm_name in arms:
        spec = EXP15_ARMS[arm_name]
        vocab_v = min(spec.vocab_size, orig_vocab_size)
        cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=vocab_v,
            num_layers=spec.num_layers,
            hidden_size=768,
            intermediate_size=spec.intermediate_size,
            num_attention_heads=12,
            max_position_embeddings=514,
            split_layer=spec.split_layer,
            enable_early_gate=spec.enable_early_gate,
            early_gate_threshold=0.35,
            early_gate_min_keep_ratio=0.25,
            meta_num_layers=2,
            meta_hidden_size=256,
            meta_intermediate_size=512,
            meta_num_heads=4,
            enable_ffn_qat=False,
        )
        model = XDataUnifiedModelV11Fast(cfg).eval()
        if spec.enable_early_gate:
            # Set EarlyZoneGate bias during arch-bench so keep rate hits target `r_target` (untrained latency calibration)
            with torch.no_grad():
                logit_bias = math.log(spec.target_keep_rate / max(1e-4, 1.0 - spec.target_keep_rate))
                model.early_zone_gate.gate_head.weight.mul_(0.05)
                model.early_zone_gate.gate_head.bias.fill_(logit_bias)

        arm_dir = out_dir / arm_name
        manifest = export_v11_onnx_bundle(
            model,
            None,
            arm_dir,
            quantize_int8=True,
            quantize_ffn_output=spec.quantize_ffn_output,
            keep_fp32=False,
        )
        runner = V11OnnxRuntimeRunner(arm_dir, use_int8=True, intra_op_num_threads=threads)
        tok_meta_fn = _make_meta_tok_fn(vocab_v)

        total_mb = round(sum(
            Path(info['int8_path']).stat().st_size / (1024 * 1024)
            for info in manifest['artifacts'].values()
            if 'int8_path' in info
        ), 2)

        bucket_ms: dict[str, float] = {}
        bucket_keep: dict[str, float] = {}
        for bname, rows in buckets.items():
            batches = []
            for r in rows:
                pk = pack_raw_jobs_batch_v11([r], real_tok, max_windows=6, max_window_tokens=384)
                col = _clamp_vocab_ids(collate_active_windows_v11(pk, pad_id=1), vocab_v)
                batches.append((r, col))

            # Warmup once
            r0, c0 = batches[0]
            vco0, hco0 = runner.encode_meta_cached([r0.get('company_name')], tok_meta_fn)
            vind0, hind0 = runner.encode_meta_cached([r0.get('industry_raw')], tok_meta_fn)
            runner.run_batch(c0, v_co=vco0, v_ind_raw=vind0, has_co=hco0, has_ind_raw=hind0, min_keep_ratio=0.20)

            lat: list[float] = []
            keeps: list[float] = []
            for r, col in batches:
                t0 = time.perf_counter()
                vco, hco = runner.encode_meta_cached([r.get('company_name')], tok_meta_fn)
                vind, hind = runner.encode_meta_cached([r.get('industry_raw')], tok_meta_fn)
                out = runner.run_batch(
                    col,
                    v_co=vco,
                    v_ind_raw=vind,
                    has_co=hco,
                    has_ind_raw=hind,
                    threshold=0.50 if spec.enable_early_gate else None,
                    min_keep_ratio=0.25 if spec.enable_early_gate else None,
                )
                lat.append((time.perf_counter() - t0) * 1000.0)
                keeps.append(float(out['token_keep_rate']))
            bucket_ms[bname] = round(statistics.mean(lat), 2)
            bucket_keep[bname] = round(statistics.mean(keeps), 3)

        # Also measure 2D active-window padding savings vs rectangular on mixed batch
        mixed_rows = [buckets[b][0] for b in ('title_only', 'short', 'medium', 'long')]
        mixed_col = collate_active_windows_v11(
            pack_raw_jobs_batch_v11(mixed_rows, real_tok, max_windows=6, max_window_tokens=384),
            pad_id=1,
        )

        report_arms[arm_name] = {
            'description': spec.description,
            'untrained_arch_latency': True,
            'total_size_mb': total_mb,
            'artifacts': {k: v.get('int8_stats', {}) for k, v in manifest['artifacts'].items()},
            'latency_ms_per_doc': bucket_ms,
            'token_keep_rate': bucket_keep,
            'mixed_batch_padding_saved_frac': round(mixed_col['padding_saved_frac'], 3),
            'meta_cache': runner.meta_cache.stats(),
        }

    # Build speedups vs deployed V10.0 or arm0
    ref_key = 'v100_deployed_int8' if 'v100_deployed_int8' in report_arms else 'arm0_v100_ref'
    ref_lat = report_arms[ref_key]['latency_ms_per_doc']
    for k, v in report_arms.items():
        if k == ref_key:
            continue
        v['speedup_vs_' + ref_key] = {
            b: round(ref_lat[b] / max(0.01, ms), 2) for b, ms in v['latency_ms_per_doc'].items()
        }

    report = {'mode': 'arch-bench', 'threads': threads, 'reference': ref_key, 'arms': report_arms}
    (out_dir / 'exp15_arch_bench_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def _extract_skill_char_spans(body: str, row: dict) -> list[tuple[int, int]]:
    """Find verbatim character offsets in `body` for both positive and negated skills."""
    if not body:
        return []
    spans: list[tuple[int, int]] = []
    for key in ('skills', 'negated_skills'):
        for item in (row.get(key) or ()):
            term = item.get('term') if isinstance(item, dict) else str(item)
            if not term:
                continue
            start = body.find(term)
            if start < 0:
                start = body.lower().find(term.lower())
            if start >= 0:
                spans.append((start, start + len(term)))
    return spans


def _find_all_char_occurrences(hay: str, hay_low: str, term: str, *, limit: int = 16) -> list[tuple[int, int]]:
    if not term:
        return []
    found: list[tuple[int, int]] = []
    t_len = len(term)
    pos = 0
    while len(found) < limit:
        idx = hay.find(term, pos)
        if idx < 0:
            break
        found.append((idx, idx + t_len))
        pos = idx + max(1, t_len)
    if not found:
        t_low = term.lower()
        t_low_len = len(t_low)
        pos = 0
        while len(found) < limit:
            idx = hay_low.find(t_low, pos)
            if idx < 0:
                break
            found.append((idx, idx + t_low_len))
            pos = idx + max(1, t_low_len)
    return found


def _extract_all_skill_char_spans(body: str, row: dict) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Find all verbatim occurrences in `body` separately for positive and negated skills."""
    if not body:
        return [], []
    body_low = body.lower()
    pos_seen: set[tuple[int, int]] = set()
    neg_seen: set[tuple[int, int]] = set()
    pos_spans: list[tuple[int, int]] = []
    neg_spans: list[tuple[int, int]] = []
    for key, seen, out in (('skills', pos_seen, pos_spans), ('negated_skills', neg_seen, neg_spans)):
        for item in (row.get(key) or ()):
            term = (item.get('term') if isinstance(item, dict) else str(item)) or ''
            for sp in _find_all_char_occurrences(body, body_low, term):
                if sp not in seen:
                    seen.add(sp)
                    out.append(sp)
    return pos_spans, neg_spans


def _build_banded_span_and_bio_targets_v11(
    raw_offsets_list: list[list[tuple[int, int]]],
    doc_ids: list[int],
    rows_sub: list[dict],
    seq_len: int,
    *,
    max_width: int = 16,
    excluded_non_skills: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact V10.1-aligned PU-banded span targets, partial/sparse ignore masks, negated hard-negatives, and BIO labels."""
    n_win = len(raw_offsets_list)
    y_span = torch.zeros((n_win, seq_len, max_width), dtype=torch.float32)
    pu_ign = torch.zeros((n_win, seq_len, max_width), dtype=torch.bool)
    noise_neg = torch.zeros((n_win, seq_len, max_width), dtype=torch.bool)
    y_bio = torch.full((n_win, seq_len), -100, dtype=torch.long)
    skill_win_mask = torch.zeros((n_win,), dtype=torch.float32)

    doc_to_wins: dict[int, list[int]] = {}
    for wi, di in enumerate(doc_ids):
        doc_to_wins.setdefault(int(di), []).append(wi)

    for di, row in enumerate(rows_sub):
        wins = doc_to_wins.get(di) or ()
        if not wins:
            continue
        is_flagged = row.get('split') == 'flagged_train'
        is_qf_only = bool(row.get('qf_only_supervise', False))
        has_skills = bool(row.get('skills'))
        is_sparse_pv2 = row.get('dataset_origin') == 'supplement_v2_fresh'
        if is_flagged or is_qf_only or not has_skills or is_sparse_pv2:
            for wi in wins:
                pu_ign[wi, :, :] = True
            continue

        body = row.get('body') or ''
        body_low = body.lower()
        pos_spans, neg_spans = _extract_all_skill_char_spans(body, row)
        if excluded_non_skills:
            neg_set = set(neg_spans)
            for ex_term in excluded_non_skills:
                if not ex_term or len(ex_term) < 2:
                    continue
                if ex_term.lower() not in body_low:
                    continue
                is_ascii_term = all(ord(ch) < 128 for ch in ex_term)
                if is_ascii_term:
                    matches = [
                        (m.start(), m.end())
                        for m in re.finditer(r'(?<![A-Za-z0-9_])' + re.escape(ex_term) + r'(?![A-Za-z0-9_])', body, re.IGNORECASE)
                    ][:8]
                else:
                    matches = _find_all_char_occurrences(body, body_low, ex_term, limit=8)
                for sp in matches:
                    if sp in neg_set:
                        continue
                    # Only mark as hard-negative if it does NOT overlap any positive GT skill span in this doc
                    if any(max(sp[0], ps[0]) < min(sp[1], ps[1]) for ps in pos_spans):
                        continue
                    neg_set.add(sp)
                    neg_spans.append(sp)
        for wi in wins:
            offs = raw_offsets_list[wi]
            valid_toks = [ti for ti, (cs, ce) in enumerate(offs) if ti < seq_len and cs >= 0 and ce > cs]
            if not valid_toks:
                pu_ign[wi, :, :] = True
                continue
            skill_win_mask[wi] = 1.0
            for ti in valid_toks:
                y_bio[wi, ti] = 0

            for gs, ge in pos_spans:
                hits = [ti for ti in valid_toks if max(offs[ti][0], gs) < min(offs[ti][1], ge)]
                if not hits:
                    continue
                s_t, e_t = hits[0], hits[-1]
                w = e_t - s_t
                if 0 <= w < max_width:
                    y_span[wi, s_t, w] = 1.0
                y_bio[wi, hits[0]] = 1
                for ti in hits[1:]:
                    y_bio[wi, ti] = 2

            for ns, ne in neg_spans:
                hits = [ti for ti in valid_toks if max(offs[ti][0], ns) < min(offs[ti][1], ne)]
                if not hits:
                    continue
                s_t, e_t = hits[0], hits[-1]
                w = e_t - s_t
                if 0 <= w < max_width and y_span[wi, s_t, w] < 0.5:
                    noise_neg[wi, s_t, w] = True
                    pu_ign[wi, s_t, w] = False

    # Never ignore exact positive cells even if two gold spans overlap closely
    pu_ign = pu_ign & (y_span < 0.5)
    return y_span, pu_ign, noise_neg, y_bio, skill_win_mask


def _asymmetric_pu_loss_per_win(
    y_true: torch.Tensor,
    banded_scores: torch.Tensor,
    valid_band_mask: torch.Tensor,
    pu_ignore_mask: torch.Tensor,
    noise_neg_mask: torch.Tensor,
    *,
    pos_margin: float = 0.40,
    pos_weight: float = 1.0,
    noise_margin: float = 0.45,
) -> torch.Tensor:
    """Exact V10.1 PU-Banded Span LogSumExp Loss per active window."""
    pos_b = (y_true > 0.5) & valid_band_mask
    neg_b = (y_true < 0.5) & valid_band_mask & (~pu_ignore_mask)
    n_win = banded_scores.size(0)
    sf = banded_scores.float().reshape(n_win, -1)
    pb = pos_b.reshape(n_win, -1)
    nb = neg_b.reshape(n_win, -1)
    nm = noise_neg_mask.reshape(n_win, -1).float()
    pos_logits = (-(sf - pos_margin)).masked_fill(~pb, -1e4)
    neg_logits = (sf + noise_margin * nm).masked_fill(~nb, -1e4)
    zeros = torch.zeros((n_win, 1), device=sf.device, dtype=torch.float32)
    loss_pos = torch.logsumexp(torch.cat([pos_logits, zeros], dim=-1), dim=-1)
    loss_neg = torch.logsumexp(torch.cat([neg_logits, zeros], dim=-1), dim=-1)
    return pos_weight * loss_pos + loss_neg


def _decode_banded_cand_best_for_batch(
    banded_scores_np: np.ndarray,
    raw_offsets_list: list[list[tuple[int, int]]],
    doc_ids: list[int],
    rows_sub: list[dict],
    *,
    zone_logits_np: np.ndarray | None = None,
    kept_indices_np: np.ndarray | None = None,
    min_scan_score: float = -1.5,
) -> tuple[list[list[tuple[float, int, int, str]]], list[float]]:
    """Decode production-filtered candidate spans `(score, rs, re, norm_text)` per doc."""
    cand_lists: list[list[tuple[float, int, int, str]]] = [[] for _ in range(len(rows_sub))]
    doc_maxes: list[float] = [-99.0 for _ in range(len(rows_sub))]

    zp_np = None
    if zone_logits_np is not None:
        zl_f = zone_logits_np.astype(np.float32)
        ez = np.exp(zl_f - zl_f.max(axis=-1, keepdims=True))
        zp_np = ez / ez.sum(axis=-1, keepdims=True).clip(min=1e-9)

    for wi, di in enumerate(doc_ids):
        di_i = int(di)
        body = rows_sub[di_i].get('body') or ''
        if not body:
            continue
        offs = raw_offsets_list[wi]
        k_idx = kept_indices_np[wi] if kept_indices_np is not None else None
        bs_w = banded_scores_np[wi]
        valid_cells = bs_w > -100.0
        if valid_cells.any():
            m_val = float(bs_w[valid_cells].max())
            if m_val > doc_maxes[di_i]:
                doc_maxes[di_i] = m_val

        hits = np.argwhere(bs_w >= float(min_scan_score))
        if hits.size == 0:
            continue
        c_list = cand_lists[di_i]
        n_offs = len(offs)
        for ti_k, w in hits:
            ti_k_i, w_i = int(ti_k), int(w)
            s_orig = int(k_idx[ti_k_i]) if k_idx is not None else ti_k_i
            e_orig = s_orig + w_i
            if s_orig < 0 or e_orig >= n_offs:
                continue
            cs, _ = offs[s_orig]
            _, ce = offs[e_orig]
            if cs < 0 or ce <= cs or (ce - cs) > 64:
                continue
            if zp_np is not None:
                inv_p = float(zp_np[wi, ti_k_i: ti_k_i + w_i + 1, 0].mean() + zp_np[wi, ti_k_i: ti_k_i + w_i + 1, 1].mean())
                if inv_p > 0.45:
                    continue
            rs, re_i = _trim_raw_span_fn(body, cs, ce)
            if re_i <= rs:
                continue
            nt = _normalize_skill_text(body[rs:re_i])
            if not nt:
                continue
            sc = float(bs_w[ti_k_i, w_i])
            c_list.append((sc, rs, re_i, nt))
    return cand_lists, doc_maxes


def _apply_nms_cand_set(
    cand_items: list[tuple[float, int, int, str]] | dict[str, float],
    thr_ascii: float,
    thr_cjk: float,
) -> set[str]:
    if isinstance(cand_items, dict):
        return {nt for nt, sc in cand_items.items() if sc >= (thr_cjk if _is_cjk_text(nt) else thr_ascii)}
    kept = [
        item for item in cand_items
        if item[0] >= (thr_cjk if _is_cjk_text(item[3]) else thr_ascii)
    ]
    chosen: list[tuple[float, int, int, str]] = []
    for sc, rs, re_i, nt in sorted(kept, key=lambda x: -x[0]):
        if any(not (re_i <= crs or rs >= cre) for _, crs, cre, _ in chosen):
            continue
        chosen.append((sc, rs, re_i, nt))
    return {x[3] for x in chosen}


def _compute_skill_proposal_metrics(
    cand_entries: list[tuple[dict, list[tuple[float, int, int, str]] | dict[str, float], float]],
) -> dict[str, float]:
    """Compute strict Skill Span Proposal Precision/Recall/F1 across operating points with production NMS."""
    if not cand_entries:
        return {}
    tp = fp = fn = 0
    tp_05 = fp_05 = fn_05 = 0
    tp_10 = fp_10 = fn_10 = 0
    neg_leak = 0
    max_scores: list[float] = []

    for row, cand_raw, dmax in cand_entries:
        ann = row.get('annotation') or {}
        raw_skills = row.get('skills') or ann.get('skills') or ()
        gs = {
            _normalize_skill_text(sp['term'] if isinstance(sp, dict) else str(sp))
            for sp in raw_skills
        }
        gs.discard('')
        if not gs:
            continue
        if dmax > -50.0:
            max_scores.append(dmax)
        ns = {
            _normalize_skill_text(sp['term'] if isinstance(sp, dict) else str(sp))
            for sp in (row.get('negated_skills') or ())
        }
        ns.discard('')

        preds_prod = _apply_nms_cand_set(cand_raw, -0.25, 0.25)
        preds_05 = _apply_nms_cand_set(cand_raw, -0.50, -0.50)
        preds_10 = _apply_nms_cand_set(cand_raw, -1.00, -1.00)

        tp += len(preds_prod & gs); fp += len(preds_prod - gs); fn += len(gs - preds_prod)
        tp_05 += len(preds_05 & gs); fp_05 += len(preds_05 - gs); fn_05 += len(gs - preds_05)
        tp_10 += len(preds_10 & gs); fp_10 += len(preds_10 - gs); fn_10 += len(gs - preds_10)
        neg_leak += len(preds_prod & ns)

    if (tp + fn) == 0:
        return {}

    def _f1_tuple(a: int, b: int, c: int) -> tuple[float, float, float]:
        p = a / max(1, a + b)
        r = a / max(1, a + c)
        f1 = 2.0 * p * r / max(1e-9, p + r)
        return round(p, 4), round(r, 4), round(f1, 4)

    p_p, r_p, f1_p = _f1_tuple(tp, fp, fn)
    _, r_05, f1_05 = _f1_tuple(tp_05, fp_05, fn_05)
    _, r_10, f1_10 = _f1_tuple(tp_10, fp_10, fn_10)
    return {
        'skill_p': p_p,
        'skill_r': r_p,
        'skill_f1': f1_p,
        'skill_r_m050': r_05,
        'skill_f1_m050': f1_05,
        'skill_r_m100': r_10,
        'skill_f1_m100': f1_10,
        'skill_neg_leak': float(neg_leak),
        'bs_max_med': round(float(statistics.median(max_scores)), 3) if max_scores else -99.0,
    }


def _eval_v11_golden(
    model: XDataUnifiedModelV11Fast,
    golden_rows: list[dict],
    tok,
    tok_meta_fn,
    l2_to_idx: dict[str, int],
    *,
    device: torch.device,
    old_to_new_t: torch.Tensor | None = None,
    batch_size: int = 16,
    prune_mode: str = 'hard_compact',
) -> dict[str, float]:
    """Evaluate Role L2 accuracy, OOT recall, and token keep rate on Golden 300 blind master."""
    if not golden_rows:
        return {}
    from sklearn.metrics import accuracy_score
    y_l2_t, y_l2_p = [], []
    oot_t, oot_p = 0, 0
    keep_rates: list[float] = []
    skill_cand_entries: list[tuple[dict, dict[str, float], float]] = []
    model.eval()
    with torch.no_grad():
        for off in range(0, len(golden_rows), batch_size):
            sub = golden_rows[off: off + batch_size]
            pk = pack_raw_jobs_batch_v11(sub, tok, max_windows=6, max_window_tokens=384)
            col = collate_active_windows_v11(pk, pad_id=1)
            ids_in = col['input_ids'].to(device)
            if old_to_new_t is not None:
                ids_in = old_to_new_t[ids_in.clamp(max=old_to_new_t.numel() - 1)]
            else:
                ids_in = ids_in.clamp(max=model.cfg.vocab_size - 1)
            co_ids, co_att = tok_meta_fn([r.get('company_name') or '' for r in sub])
            ind_ids, ind_att = tok_meta_fn([r.get('industry_raw') or '' for r in sub])
            hco = torch.tensor([1.0 if (r.get('company_name') or '').strip() else 0.0 for r in sub], dtype=torch.float32, device=device)
            hind = torch.tensor([1.0 if (r.get('industry_raw') or '').strip() else 0.0 for r in sub], dtype=torch.float32, device=device)
            out = model(
                ids_in,
                col['attention_mask'].to(device),
                col['is_title_mask'].to(device),
                col['is_body_mask'].to(device),
                col['sentence_ids'].to(device),
                col['doc_ids'].to(device),
                col['win_pos_ids'].to(device),
                col['has_title'].to(device),
                co_input_ids=torch.tensor(co_ids, dtype=torch.long, device=device),
                co_attention_mask=torch.tensor(co_att, dtype=torch.long, device=device),
                ind_input_ids=torch.tensor(ind_ids, dtype=torch.long, device=device),
                ind_attention_mask=torch.tensor(ind_att, dtype=torch.long, device=device),
                has_co=hco,
                has_ind_raw=hind,
                prune_mode=prune_mode,
            )
            if 'token_keep_rate' in out:
                keep_rates.append(float(out['token_keep_rate'].item()))
            cands_b, maxes_b = _decode_banded_cand_best_for_batch(
                out['banded_span_scores'].detach().cpu().numpy(),
                col['raw_offsets_list'],
                col['doc_ids'].tolist(),
                sub,
                zone_logits_np=out['zone_logits'].detach().cpu().numpy(),
                kept_indices_np=(out['kept_indices'].detach().cpu().numpy() if 'kept_indices' in out else None),
            )
            for i, r in enumerate(sub):
                ann = r.get('annotation') or {}
                if r.get('skills') or ann.get('skills'):
                    skill_cand_entries.append((r, cands_b[i], maxes_b[i]))
            p_all = out['l2_logits'].argmax(dim=-1).cpu().tolist()
            p_tax = out['l2_logits'][:, :model.num_l2].argmax(dim=-1).cpu().tolist()
            for i, r in enumerate(sub):
                ann = r.get('annotation') or {}
                rid = str(r.get('gold_l2') or r.get('role_id') or r.get('l2_role_id') or ann.get('role_id') or ann.get('l2_role_id') or '')
                raw_oot = r.get('is_oot') if r.get('is_oot') is not None else ann.get('is_oot')
                if raw_oot is None and not rid:
                    continue
                is_oot = bool(raw_oot) or (rid in ('unknown', 'out_of_taxonomy'))
                if is_oot:
                    oot_t += 1
                    if p_all[i] == model.num_l2:
                        oot_p += 1
                elif rid in l2_to_idx:
                    y_l2_t.append(l2_to_idx[rid])
                    y_l2_p.append(p_tax[i])
    metrics: dict[str, float] = {'n_rows': float(len(golden_rows))}
    if y_l2_t:
        metrics['golden_l2_acc'] = round(float(accuracy_score(y_l2_t, y_l2_p)), 4)
    if oot_t > 0:
        metrics['golden_oot_recall'] = round(float(oot_p / oot_t), 4)
    if keep_rates:
        metrics['token_keep_rate'] = round(float(statistics.mean(keep_rates)), 4)
    metrics.update(_compute_skill_proposal_metrics(skill_cand_entries))
    return metrics


def _eval_v11_split(
    model: XDataUnifiedModelV11Fast,
    rows: list[dict],
    tok,
    tok_meta_fn,
    l2_to_idx: dict[str, int],
    *,
    device: torch.device,
    old_to_new_t: torch.Tensor | None = None,
    batch_size: int = 16,
    prune_mode: str = 'hard_compact',
) -> dict[str, float]:
    """Evaluate Role, Tier-1 macro-F1s, and EarlyZoneGate keep/missed-skill-sentence rates."""
    if not rows:
        return {}
    ind_to_i = {k: i for i, k in enumerate(INDUSTRY_LABELS)}
    sen_to_i = {k: i for i, k in enumerate(SENIORITY_SPEC_LABELS)}
    mgr_to_i = {k: i for i, k in enumerate(MANAGER_LABELS)}
    ai_to_i = {k: i for i, k in enumerate(AI_ADOPTION_LABELS)}
    qf_to_i = {k: i for i, k in enumerate(QUALITY_FLAG_LABELS)}

    y_l2_true, y_l2_pred = [], []
    y_ind_t, y_ind_p = [], []
    y_sen_t, y_sen_p = [], []
    y_mgr_t, y_mgr_p = [], []
    y_ai_t, y_ai_p = [], []
    y_qf_t, y_qf_p = [], []
    keep_rates: list[float] = []
    missed_sent_n = 0
    total_pos_sent_n = 0
    skill_cand_entries: list[tuple[dict, dict[str, float], float]] = []

    model.eval()
    with torch.no_grad():
        for off in range(0, len(rows), batch_size):
            sub = rows[off: off + batch_size]
            pk = pack_raw_jobs_batch_v11(sub, tok, max_windows=6, max_window_tokens=384)
            col = collate_active_windows_v11(pk, pad_id=1)
            ids_in = col['input_ids'].to(device)
            if old_to_new_t is not None:
                ids_in = old_to_new_t[ids_in.clamp(max=old_to_new_t.numel() - 1)]
            else:
                ids_in = ids_in.clamp(max=model.cfg.vocab_size - 1)
            co_ids, co_att = tok_meta_fn([r.get('company_name') or '' for r in sub])
            ind_ids, ind_att = tok_meta_fn([r.get('industry_raw') or '' for r in sub])
            hco = torch.tensor([1.0 if (r.get('company_name') or '').strip() else 0.0 for r in sub], dtype=torch.float32, device=device)
            hind = torch.tensor([1.0 if (r.get('industry_raw') or '').strip() else 0.0 for r in sub], dtype=torch.float32, device=device)

            out = model(
                ids_in,
                col['attention_mask'].to(device),
                col['is_title_mask'].to(device),
                col['is_body_mask'].to(device),
                col['sentence_ids'].to(device),
                col['doc_ids'].to(device),
                col['win_pos_ids'].to(device),
                col['has_title'].to(device),
                co_input_ids=torch.tensor(co_ids, dtype=torch.long, device=device),
                co_attention_mask=torch.tensor(co_att, dtype=torch.long, device=device),
                ind_input_ids=torch.tensor(ind_ids, dtype=torch.long, device=device),
                ind_attention_mask=torch.tensor(ind_att, dtype=torch.long, device=device),
                has_co=hco,
                has_ind_raw=hind,
                prune_mode=prune_mode,
            )
            if 'token_keep_rate' in out:
                keep_rates.append(float(out['token_keep_rate'].item()))
            if 'sent_gate_logits' in out:
                spans_per_doc = [_extract_skill_char_spans(r.get('body') or '', r) for r in sub]
                s_tgt, s_val = build_sentence_keep_targets_v11(col['sentence_char_spans_list'], col['doc_ids'], spans_per_doc)
                probs = torch.sigmoid(out['sent_gate_logits'].detach().cpu())
                pos_m = (s_tgt > 0.5) & (s_val > 0.5)
                n_pos = int(pos_m.sum().item())
                total_pos_sent_n += n_pos
                if n_pos > 0:
                    missed_sent_n += int(((probs < model.cfg.early_gate_threshold) & pos_m).sum().item())
            if off < 400 and 'banded_span_scores' in out:
                cands_b, maxes_b = _decode_banded_cand_best_for_batch(
                    out['banded_span_scores'].detach().cpu().numpy(),
                    col['raw_offsets_list'],
                    col['doc_ids'].tolist(),
                    sub,
                    zone_logits_np=out['zone_logits'].detach().cpu().numpy(),
                    kept_indices_np=(out['kept_indices'].detach().cpu().numpy() if 'kept_indices' in out else None),
                )
                for i, r in enumerate(sub):
                    if r.get('skills'):
                        skill_cand_entries.append((r, cands_b[i], maxes_b[i]))

            p_l2 = out['l2_logits'][:, :model.num_l2].argmax(dim=-1).cpu().tolist()
            p_ind = out['industry_logits'].argmax(dim=-1).cpu().tolist()
            p_sen = out['seniority_cls_logits'].argmax(dim=-1).cpu().tolist()
            p_mgr = out['manager_logits'].argmax(dim=-1).cpu().tolist()
            p_ai = out['ai_logits'].argmax(dim=-1).cpu().tolist()
            p_qf = out['quality_flag_logits'].argmax(dim=-1).cpu().tolist()

            for i, r in enumerate(sub):
                rid = r.get('role_id')
                if not r.get('is_oot') and rid in l2_to_idx:
                    y_l2_true.append(l2_to_idx[rid]); y_l2_pred.append(p_l2[i])
                iv = r.get('industry_vertical')
                if iv in ind_to_i:
                    y_ind_t.append(ind_to_i[iv]); y_ind_p.append(p_ind[i])
                sl = r.get('seniority_level')
                if sl in sen_to_i and r.get('sen_supervise', True):
                    y_sen_t.append(sen_to_i[sl]); y_sen_p.append(p_sen[i])
                mg = str(r.get('is_people_manager')).lower() if r.get('is_people_manager') is not None else ''
                if mg in mgr_to_i and r.get('mgr_supervise', True):
                    y_mgr_t.append(mgr_to_i[mg]); y_mgr_p.append(p_mgr[i])
                ai = r.get('ai_adoption_level')
                if ai in ai_to_i:
                    y_ai_t.append(ai_to_i[ai]); y_ai_p.append(p_ai[i])
                qf = r.get('quality_flag')
                if qf in qf_to_i:
                    y_qf_t.append(qf_to_i[qf]); y_qf_p.append(p_qf[i])

    from sklearn.metrics import accuracy_score, f1_score
    metrics: dict[str, float] = {'n_rows': float(len(rows))}
    if y_l2_true:
        metrics['l2_acc'] = round(float(accuracy_score(y_l2_true, y_l2_pred)), 4)
        metrics['l2_macro_f1'] = round(float(f1_score(y_l2_true, y_l2_pred, average='macro', zero_division=0)), 4)
    if y_ind_t:
        metrics['industry_mf1'] = round(float(f1_score(y_ind_t, y_ind_p, average='macro', zero_division=0)), 4)
    if y_sen_t:
        metrics['seniority_mf1'] = round(float(f1_score(y_sen_t, y_sen_p, average='macro', zero_division=0)), 4)
    if y_mgr_t:
        metrics['manager_mf1'] = round(float(f1_score(y_mgr_t, y_mgr_p, average='macro', zero_division=0)), 4)
    if y_ai_t:
        metrics['ai_mf1'] = round(float(f1_score(y_ai_t, y_ai_p, average='macro', zero_division=0)), 4)
    if y_qf_t:
        metrics['qf_mf1'] = round(float(f1_score(y_qf_t, y_qf_p, average='macro', zero_division=0)), 4)
    if keep_rates:
        metrics['token_keep_rate'] = round(float(statistics.mean(keep_rates)), 4)
    if total_pos_sent_n > 0:
        metrics['missed_skill_sent_rate'] = round(float(missed_sent_n / total_pos_sent_n), 4)
    metrics.update(_compute_skill_proposal_metrics(skill_cand_entries))
    return metrics


def _extract_labeled_skill_char_spans(
    body: str,
    row: dict,
    cat_to_idx: dict[str, int],
    asrt_to_idx: dict[str, int],
) -> list[tuple[int, int, int, int]]:
    """Extract `(char_start, char_end, cat_idx, assert_idx)` spans for skill-detail training."""
    if not body:
        return []
    spans: list[tuple[int, int, int, int]] = []
    body_low = body.lower()
    for key in ('skills', 'negated_skills'):
        for item in (row.get(key) or ()):
            if isinstance(item, dict):
                term = str(item.get('term') or '')
                cat_i = cat_to_idx.get(str(item.get('skill_category') or ''), -100)
                asrt_i = asrt_to_idx.get(str(item.get('assertion') or ''), -100) if key == 'skills' else -100
            else:
                term, cat_i, asrt_i = str(item), -100, -100
            if not term:
                continue
            start = body.find(term)
            if start < 0:
                start = body_low.find(term.lower())
            if start >= 0:
                spans.append((start, start + len(term), cat_i, asrt_i))
    return spans


def _map_labeled_spans_to_tokens(
    raw_offsets_list: list[list[tuple[int, int]]],
    doc_ids: list[int],
    win_pos_ids: list[int],
    labeled_spans_per_doc: list[list[tuple[int, int, int, int]]],
    *,
    max_windows_k: int,
    max_spans: int = 64,
    max_width_tokens: int = 14,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int]]:
    """Align gold char spans to `(s_win_idx, t_win_idx, s_tok, e_tok, cat_idx, asrt_idx)`."""
    sb, tb, ss, se, yc, ya = [], [], [], [], [], []
    doc_to_wins: dict[int, list[int]] = {}
    for wi, di in enumerate(doc_ids):
        doc_to_wins.setdefault(int(di), []).append(wi)

    for di, spans in enumerate(labeled_spans_per_doc):
        wins = doc_to_wins.get(di) or ()
        if not wins or not spans:
            continue
        for gs, ge, cat_i, asrt_i in spans:
            if cat_i < 0 and asrt_i < 0:
                continue
            for wi in wins:
                offs = raw_offsets_list[wi]
                hits = [ti for ti, (cs, ce) in enumerate(offs) if cs >= 0 and max(cs, gs) < min(ce, ge)]
                if not hits:
                    continue
                s_t = hits[0]
                e_t = min(hits[-1], s_t + max_width_tokens - 1)
                if s_t <= e_t:
                    sb.append(wi)
                    tb.append(int(di) * int(max_windows_k) + int(win_pos_ids[wi]))
                    ss.append(s_t)
                    se.append(e_t)
                    yc.append(cat_i)
                    ya.append(asrt_i)
                    break
            if len(sb) >= max_spans:
                return sb, tb, ss, se, yc, ya
    return sb, tb, ss, se, yc, ya


def _pre_distill_meta_encoder(
    student: XDataUnifiedModelV11Fast,
    teacher_model,
    orig_tok,
    orig_vocab_size: int,
    old_to_new_t: torch.Tensor | None,
    tok_meta_fn,
    rows: list[dict],
    device: torch.device,
    *,
    steps: int = 150,
    batch_size: int = 64,
) -> dict[str, float]:
    """Warm-up `LightweightMetaEncoder` + `meta_distill_proj` directly against Teacher `encode_short_text`."""
    if teacher_model is None or student.meta_encoder is None or student.meta_distill_proj is None:
        return {}
    uniq: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in ('company_name', 'industry_raw'):
            s = (r.get(k) or '').strip()
            if s and s not in seen:
                seen.add(s)
                uniq.append(s)
                if len(uniq) >= 12_000:
                    break
        if len(uniq) >= 12_000:
            break
    if not uniq:
        return {}

    emb_params = []
    enc_proj_params = []
    for n, p in student.meta_encoder.named_parameters():
        if 'embeddings.' in n:
            emb_params.append(p)
        else:
            enc_proj_params.append(p)
    enc_proj_params.extend(student.meta_distill_proj.parameters())
    params = emb_params + enc_proj_params
    param_groups = []
    if emb_params:
        param_groups.append({'params': emb_params, 'lr': 1.5e-4})
    if enc_proj_params:
        param_groups.append({'params': enc_proj_params, 'lr': 6.0e-4})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    student.train()
    rng = random.Random(42)
    last_loss = 0.0
    n_steps = min(steps, 5) if len(rows) < 50 else steps
    warmup_m = max(1, int(0.10 * n_steps))

    def _meta_lr_mult(st: int) -> float:
        if n_steps <= 1:
            return 1.0
        if st < warmup_m:
            return float(st + 1) / float(warmup_m)
        prog = min(1.0, float(st - warmup_m) / float(max(1, n_steps - warmup_m)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_meta_lr_mult)
    for _ in range(n_steps):
        batch_txt = rng.choices(uniq, k=min(batch_size, len(uniq)))
        t_ids_np, t_att_np = tok_meta_fn(batch_txt, orig_tok, orig_vocab_size)
        t_ids = torch.tensor(t_ids_np, dtype=torch.long, device=device)
        t_att = torch.tensor(t_att_np, dtype=torch.long, device=device)
        s_ids = old_to_new_t[t_ids] if old_to_new_t is not None else t_ids.clamp(max=int(student.cfg.vocab_size) - 1)
        with torch.no_grad():
            v_t = F.normalize(teacher_model.encode_short_text(t_ids, t_att).float(), p=2, dim=-1)
        v_s = student.encode_meta(s_ids, t_att)
        p_s = F.normalize(student.meta_distill_proj(v_s.float()), p=2, dim=-1)
        cos_loss = (1.0 - (p_s * v_t).sum(dim=-1)).mean()
        mse_loss = F.mse_loss(p_s, v_t)
        std_reg = F.relu(0.03 - v_s.float().std(dim=0)).mean() if v_s.shape[0] >= 2 else torch.tensor(0.0, device=device)
        m_loss = cos_loss + mse_loss + 0.5 * std_reg
        opt.zero_grad()
        m_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        last_loss = float(m_loss.detach().item())

    # Anti-collapse sanity check across distinct company/industry strings
    offdiag_cos_mean = 0.0
    if len(uniq) >= 4:
        student.eval()
        check_txt = uniq[: min(64, len(uniq))]
        c_ids_np, c_att_np = tok_meta_fn(check_txt, orig_tok, orig_vocab_size)
        c_ids = torch.tensor(c_ids_np, dtype=torch.long, device=device)
        c_att = torch.tensor(c_att_np, dtype=torch.long, device=device)
        sc_ids = old_to_new_t[c_ids] if old_to_new_t is not None else c_ids.clamp(max=int(student.cfg.vocab_size) - 1)
        with torch.no_grad():
            vc = F.normalize(student.encode_meta(sc_ids, c_att).float(), p=2, dim=-1)
            sim = torch.matmul(vc, vc.t())
            eye = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
            offdiag_cos_mean = float(sim[~eye].mean().item())
        student.train()
    if len(rows) >= 50 and len(uniq) >= 16 and not (offdiag_cos_mean < 0.70 and last_loss < 0.22):
        raise RuntimeError(
            f'MetaEncoder pre-distill collapsed or failed to converge! '
            f'offdiag_cos_mean={offdiag_cos_mean:.4f} (need <0.70), final_loss={last_loss:.4f} (need <0.22)'
        )
    return {
        'steps': float(n_steps),
        'uniq_strings': float(len(uniq)),
        'final_loss': round(last_loss, 4),
        'offdiag_cos_mean': round(offdiag_cos_mean, 4),
    }


def _build_llrd_cosine_optimizer(
    student: XDataUnifiedModelV11Fast,
    lr: float,
    total_steps: int,
    *,
    llrd: float = 0.92,
    head_lr_mult: float = 3.0,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Build AdamW with LLRD across backbone layers, `head_lr_mult` LR for heads/meta/gate, and warmup+cosine."""
    num_layers = int(student.cfg.num_layers)
    groups: dict[float, list[torch.nn.Parameter]] = {}
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('encoder.embeddings.'):
            g_lr = lr * (llrd ** (num_layers + 1))
        elif name.startswith('encoder.encoder.layer.'):
            parts = name.split('.')
            l_idx = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
            g_lr = lr * (llrd ** max(0, num_layers - 1 - l_idx))
        elif name.startswith('encoder.'):
            g_lr = lr
        else:
            g_lr = lr * float(head_lr_mult)
        g_key = round(g_lr, 12)
        groups.setdefault(g_key, []).append(p)
    param_groups = [{'params': ps, 'lr': g_lr} for g_lr, ps in groups.items()]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    warmup = min(200, max(1, total_steps // 10))

    def _lr_mult(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    return opt, sched


def _eval_v11_qf(
    model: XDataUnifiedModelV11Fast,
    clean_rows: list[dict],
    flagged_rows: list[dict],
    tok,
    tok_meta_fn,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute QualityFlag real AUROC and recall@2%FPR over clean vs flagged split."""
    if not clean_rows or not flagged_rows:
        return {}
    from sklearn.metrics import roc_auc_score

    scores: list[float] = []
    labels: list[int] = []
    model.eval()
    all_rows = [(r, 0) for r in clean_rows] + [(r, 1) for r in flagged_rows]
    with torch.no_grad():
        for off in range(0, len(all_rows), batch_size):
            pair_sub = all_rows[off: off + batch_size]
            sub = [p[0] for p in pair_sub]
            pk = pack_raw_jobs_batch_v11(sub, tok, max_windows=6, max_window_tokens=384)
            col = collate_active_windows_v11(pk, pad_id=1)
            co_ids, co_att = tok_meta_fn([r.get('company_name') or '' for r in sub])
            ind_ids, ind_att = tok_meta_fn([r.get('industry_raw') or '' for r in sub])
            hco = torch.tensor([1.0 if (r.get('company_name') or '').strip() else 0.0 for r in sub], dtype=torch.float32, device=device)
            hind = torch.tensor([1.0 if (r.get('industry_raw') or '').strip() else 0.0 for r in sub], dtype=torch.float32, device=device)
            out = model(
                col['input_ids'].clamp(max=model.cfg.vocab_size - 1).to(device),
                col['attention_mask'].to(device),
                col['is_title_mask'].to(device),
                col['is_body_mask'].to(device),
                col['sentence_ids'].to(device),
                col['doc_ids'].to(device),
                col['win_pos_ids'].to(device),
                col['has_title'].to(device),
                co_input_ids=torch.tensor(co_ids, dtype=torch.long, device=device),
                co_attention_mask=torch.tensor(co_att, dtype=torch.long, device=device),
                ind_input_ids=torch.tensor(ind_ids, dtype=torch.long, device=device),
                ind_attention_mask=torch.tensor(ind_att, dtype=torch.long, device=device),
                has_co=hco,
                has_ind_raw=hind,
                prune_mode='hard_compact' if model.enable_early_gate else 'none',
            )
            probs = torch.softmax(out['quality_flag_logits'].float(), dim=-1)
            non_clean = (1.0 - probs[:, 0]).cpu().tolist()
            scores.extend(float(s) for s in non_clean)
            labels.extend(p[1] for p in pair_sub)

    clean_scores = np.asarray([s for s, y in zip(scores, labels) if y == 0], dtype=np.float64)
    flag_scores = np.asarray([s for s, y in zip(scores, labels) if y == 1], dtype=np.float64)
    thr_2pct = float(np.quantile(clean_scores, 0.98)) if clean_scores.size > 0 else 1.0
    rec_2pct = float(np.mean(flag_scores >= thr_2pct)) if flag_scores.size > 0 else 0.0
    return {
        'clean_n': float(len(clean_scores)),
        'flagged_n': float(len(flag_scores)),
        'real_auroc': round(float(roc_auc_score(labels, scores)), 4),
        'real_recall_at_fpr_2pct': round(rec_2pct, 4),
    }


def run_train_mode(
    out_dir: Path,
    arms: list[str],
    *,
    data_jsonl: Path,
    golden_jsonl: Path,
    teacher_ckpt: Path | None,
    v100_bundle: Path = DEFAULT_V100_BUNDLE,
    tokenizer_json: Path | None = None,
    taxonomy_csv: Path | None = None,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 1,
    lr: float = 2e-5,
    max_steps: int | None = None,
    max_steps_per_epoch: int | None = None,
    stage2_frac: float = 0.25,
    use_amp: bool = True,
    grad_checkpointing: bool = False,
    resume_student_ckpt: Path | None = None,
    resume_tokenizer_json: Path | None = None,
    resume_vocab_remap: Path | None = None,
    span_warmup_steps: int = 0,
    freeze_backbone_for_span: bool = False,
    span_refiner_mode: str = 'mlp',
    span_refiner_dim: int = 256,
    role_logit_adj_tau: float = 0.0,
    role_margin_weight: float = 0.0,
    excluded_non_skills_json: Path | None = None,
    hybrid_pos_weight: float = 1.35,
    mask_noisy_wave_tier1: bool = True,
) -> dict[str, Any]:
    """Full E2E V11 Stage-1 Distillation + Stage-2 STE/QAT Training + Multi-Split Eval + ONNX Export."""
    if not data_jsonl.is_file():
        raise FileNotFoundError(f'Missing training JSONL: {data_jsonl}')
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    amp_enabled = bool(use_amp and device.type == 'cuda')

    from model import load_taxonomy_vocab
    from model_v95_tier1 import XDataUnifiedModelV95
    from vocab_pruner_v11 import prune_tokenizer_json

    tax_csv = taxonomy_csv if (taxonomy_csv is not None and taxonomy_csv.is_file()) else next(
        (
            p for p in (
                WORKSPACE_ROOT / 'xdata-local-distill/models/jd_unified/data/job_role_taxonomy_v5.csv',
                WORKSPACE_ROOT / 'xdata-pipelines/dbt/seeds/job_role_taxonomy.csv',
                ROOT / 'data/taxonomy_v4.csv',
            )
            if p.is_file()
        ),
        None,
    )
    vocab = load_taxonomy_vocab(tax_csv) if tax_csv is not None else {'l2_labels': [], 'l1_labels': [], 'l2_to_idx': {}, 'l1_to_idx': {}}

    rows: list[dict] = []
    with data_jsonl.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    train_rows = [r for r in rows if r.get('split', 'train') == 'train'] or rows
    flagged_train = [r for r in rows if r.get('split') == 'flagged_train']
    flagged_test = [r for r in rows if r.get('split') == 'flagged_test']
    all_train_rows = train_rows + flagged_train
    tier1_test = [r for r in rows if r.get('split') == 'tier1_test']
    new12_test = [r for r in rows if r.get('split') == 'v5_new12_test']
    sea_eval_rows = [r for r in rows if r.get('split') == 'sea_eval']
    dev_rows = [r for r in rows if r.get('split') == 'dev']
    eval_split = tier1_test or dev_rows
    excluded_non_skills: list[str] = []
    if excluded_non_skills_json is not None and excluded_non_skills_json.is_file():
        ex_raw = json.loads(excluded_non_skills_json.read_text(encoding='utf-8'))
        ex_list = ex_raw.get('excluded_non_skills', []) if isinstance(ex_raw, dict) else (ex_raw if isinstance(ex_raw, list) else [])
        excluded_non_skills = [str(t).strip() for t in ex_list if str(t).strip()]
        print(f'[Exp15] Loaded {len(excluded_non_skills)} excluded_non_skills hard-neg terms from {excluded_non_skills_json}', flush=True)
    golden_rows: list[dict] = []
    if golden_jsonl.is_file():
        with golden_jsonl.open('r', encoding='utf-8') as gf:
            golden_rows = [json.loads(line) for line in gf if line.strip()]

    l2_labels = sorted({r['role_id'] for r in rows if r.get('role_id') and not r.get('is_oot')}) if not vocab['l2_labels'] else vocab['l2_labels']
    l2_to_idx = {k: i for i, k in enumerate(l2_labels)} if not vocab['l2_to_idx'] else vocab['l2_to_idx']
    num_l2 = max(len(l2_to_idx), 93)
    num_l1 = max(len(vocab.get('l1_labels', ())), 16)

    teacher_sd = None
    teacher_model = None
    if teacher_ckpt is not None and teacher_ckpt.is_file():
        from transformers import XLMRobertaConfig

        t_cfg_dir = out_dir / '_teacher_hf_cfg'
        t_cfg_dir.mkdir(parents=True, exist_ok=True)
        XLMRobertaConfig(
            vocab_size=250002,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            max_position_embeddings=514,
            type_vocab_size=1,
            pad_token_id=1,
        ).save_pretrained(str(t_cfg_dir))

        ckpt = torch.load(str(teacher_ckpt), map_location='cpu')
        teacher_sd = ckpt.get('model_state_dict', ckpt)
        t_model = XDataUnifiedModelV95(
            str(t_cfg_dir),
            num_l2=num_l2,
            num_l1=num_l1,
            arch_variant='m5_base_native',
            backbone_from_config=True,
            use_company_meta=True,
            enable_quality_flag=True,
            enable_cross_cond=True,
        )
        t_model.load_state_dict(teacher_sd, strict=False)
        teacher_model = t_model.to(device).eval()

    base_tok_path = tokenizer_json if (tokenizer_json is not None and tokenizer_json.is_file()) else (v100_bundle / 'tokenizer.json')
    if not base_tok_path.is_file():
        base_tok_path = _build_synthetic_word_tokenizer(out_dir / 'fallback_tok.json', vocab_size=512)
    orig_tok = _SimpleHFWrapperTokenizer(base_tok_path)
    orig_vocab_size = Tokenizer.from_file(str(base_tok_path)).get_vocab_size()

    def _tok_meta_with_cap(texts: list[str], tok_obj, cap: int):
        return _tokenize_meta_batch(texts, tok_obj, cap, max_length=24)

    pareto_results: dict[str, Any] = {}
    ind_to_i = {k: i for i, k in enumerate(INDUSTRY_LABELS)}
    sen_to_i = {k: i for i, k in enumerate(SENIORITY_SPEC_LABELS)}
    mgr_to_i = {k: i for i, k in enumerate(MANAGER_LABELS)}
    ai_to_i = {k: i for i, k in enumerate(AI_ADOPTION_LABELS)}
    qf_to_i = {k: i for i, k in enumerate(QUALITY_FLAG_LABELS)}
    l1_to_i = vocab.get('l1_to_idx') or {
        k: i for i, k in enumerate(sorted({r.get('role_l1') for r in rows if r.get('role_l1')}))
    }
    cat_to_i = {k: i for i, k in enumerate(SKILL_CATEGORIES_V8)}
    asrt_to_i = dict(SKILL_ASSERT_TO_IDX)

    # Industry log-priors for logit-adjusted CE (matches V10.0/V10.1 tau=0.40)
    ind_counts = Counter(r.get('industry_vertical') for r in train_rows if r.get('industry_vertical') in ind_to_i)
    ind_tot = max(1, sum(ind_counts.values()))
    ind_log_prior = torch.tensor(
        [math.log(max(1.0, float(ind_counts.get(k, 1))) / float(ind_tot)) for k in INDUSTRY_LABELS],
        dtype=torch.float32,
        device=device,
    )

    # Balanced sampling weights across rare roles, Wave 6/7, synth QF guards, and flagged_train
    role_counts = Counter(r.get('role_id') for r in train_rows if r.get('role_id') and not r.get('is_oot') and not r.get('qf_only_supervise', False))
    l2_total = max(1, sum(role_counts.values()))
    l2_log_prior_list = [math.log(max(1.0, float(role_counts.get(k, 1))) / float(l2_total)) for k in l2_labels]
    l2_lp_mean = sum(l2_log_prior_list) / max(1, len(l2_log_prior_list))
    l2_log_prior_vals = [v - l2_lp_mean for v in l2_log_prior_list] + [0.0] * max(0, num_l2 + 1 - len(l2_log_prior_list))
    l2_log_prior_vals[num_l2] = 0.0
    l2_log_prior = torch.tensor(l2_log_prior_vals[:num_l2 + 1], dtype=torch.float32, device=device)

    med_role_cnt = float(statistics.median(role_counts.values())) if role_counts else 1.0
    sample_weights: list[float] = []
    for r in all_train_rows:
        if r.get('split') == 'flagged_train':
            w = 4.0
        elif r.get('qf_only_supervise', False):
            w = 0.6
        else:
            rc = role_counts.get(r.get('role_id'), 1)
            w = min(4.0, max(0.5, (med_role_cnt / max(1.0, float(rc))) ** 0.5))
            origin = r.get('dataset_origin')
            if origin == 'wave7_v111':
                w *= 2.0
            elif origin == 'wave6_v101':
                w *= 1.4
            if (
                r.get('wave8_sen_clean')
                or r.get('wave8_hyb_clean')
                or r.get('wave8_role_clean')
                or r.get('wave9_sen_clean')
                or r.get('wave9_hyb_clean')
                or r.get('wave9_role_clean')
                or r.get('wave9_mgr_clean')
                or r.get('wave9_ind_clean')
                or r.get('wave9_qf_clean')
            ):
                w *= 1.5
        sample_weights.append(float(w))

    for arm_name in arms:
        if arm_name == 'arm0_v100_ref':
            continue
        spec = EXP15_ARMS[arm_name]
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_t0 = time.time()

        # Vocabulary pruning for 50K arms (while keeping dual-tokenizer alignment for Teacher distillation)
        new_to_old = None
        old_to_new_t: torch.Tensor | None = None
        tok_path = base_tok_path
        has_resume = resume_student_ckpt is not None and resume_student_ckpt.is_file()
        if has_resume and resume_tokenizer_json is not None and resume_tokenizer_json.is_file():
            pruned_tok_p = arm_dir / 'tokenizer_pruned.json'
            if Path(resume_tokenizer_json).resolve() != pruned_tok_p.resolve():
                shutil.copy2(resume_tokenizer_json, pruned_tok_p)
            tok_path = pruned_tok_p
            if resume_vocab_remap is not None and resume_vocab_remap.is_file():
                remap_p = arm_dir / 'vocab_remap.json'
                if Path(resume_vocab_remap).resolve() != remap_p.resolve():
                    shutil.copy2(resume_vocab_remap, remap_p)
                remap_data = json.loads(remap_p.read_text(encoding='utf-8'))
                new_to_old = remap_data.get('new_to_old_id')
                old_to_new_id = remap_data.get('old_to_new_id')
                if old_to_new_id is not None:
                    mapped_arr = [nid if nid >= 0 else 3 for nid in old_to_new_id]
                    old_to_new_t = torch.tensor(mapped_arr, dtype=torch.long, device=device)
        elif spec.vocab_size < 100_000 and base_tok_path.is_file():
            pruned_tok_p = arm_dir / 'tokenizer_pruned.json'
            prune_res = prune_tokenizer_json(
                base_tok_path,
                (f"{r.get('title', '')} {r.get('body', '')}" for r in train_rows[:50_000]),
                pruned_tok_p,
                target_vocab_size=spec.vocab_size,
                remap_out_path=arm_dir / 'vocab_remap.json',
            )
            tok_path = pruned_tok_p
            new_to_old = prune_res['new_to_old_id']
            mapped_arr = [nid if nid >= 0 else 3 for nid in prune_res['old_to_new_id']]
            old_to_new_t = torch.tensor(mapped_arr, dtype=torch.long, device=device)

        student_tok = _SimpleHFWrapperTokenizer(tok_path)
        actual_vocab = Tokenizer.from_file(str(tok_path)).get_vocab_size()

        eff_span_mode = spec.span_refiner_mode_override or span_refiner_mode
        eff_span_dim = int(spec.span_refiner_dim_override) if spec.span_refiner_dim_override is not None else int(span_refiner_dim)
        cfg = V11ModelConfig(
            backbone_from_config=True,
            vocab_size=actual_vocab,
            num_layers=spec.num_layers,
            hidden_size=768,
            intermediate_size=spec.intermediate_size,
            num_attention_heads=12,
            split_layer=spec.split_layer,
            enable_early_gate=spec.enable_early_gate,
            meta_num_layers=spec.meta_num_layers,
            meta_hidden_size=spec.meta_hidden_size,
            meta_intermediate_size=spec.meta_intermediate_size,
            meta_num_heads=spec.meta_num_heads,
            tier1_pool_mode=spec.tier1_pool_mode,
            tier1_pool_queries=spec.tier1_pool_queries,
            enable_ffn_qat=False,
            ffn_keep_clip_on_export=spec.ffn_keep_clip_on_export,
            fp32_last_n_ffn_output=spec.fp32_last_n_ffn_output,
            fp32_ffn_output_layers=spec.fp32_ffn_output_layers,
            fp32_attn_output_layers=spec.fp32_attn_output_layers,
            wrap_attn_output_qat=spec.wrap_attn_output_qat,
            num_l2=num_l2,
            num_l1=num_l1,
            span_refiner_mode=eff_span_mode,
            span_refiner_dim=eff_span_dim,
            span_refiner_rope=spec.span_refiner_rope,
            span_skip_layer=spec.span_skip_layer,
            qf_duty_cos_features=spec.qf_duty_cos_features,
        )
        student = XDataUnifiedModelV11Fast(cfg).to(device)
        if has_resume:
            try:
                r_ckpt = torch.load(str(resume_student_ckpt), map_location='cpu', weights_only=False)
            except TypeError:
                r_ckpt = torch.load(str(resume_student_ckpt), map_location='cpu')
            r_sd = r_ckpt.get('model_state_dict', r_ckpt)
            is_qat_wrapped = any('.linear.weight' in k for k in r_sd.keys())
            if spec.enable_ffn_qat and is_qat_wrapped:
                attach_v11_ffn_qat(
                    student,
                    clip_val=6.0,
                    qat_enabled=False,
                    keep_clip_on_export=spec.ffn_keep_clip_on_export,
                    skip_last_n_layers=spec.fp32_last_n_ffn_output,
                    skip_ffn_layers=spec.fp32_ffn_output_layers,
                    wrap_attn_output=spec.wrap_attn_output_qat,
                    skip_attn_output_layers=spec.fp32_attn_output_layers,
                )
                load_res = student.load_state_dict(r_sd, strict=False)
            else:
                load_res = student.load_state_dict(r_sd, strict=False)
                if spec.enable_ffn_qat:
                    attach_v11_ffn_qat(
                        student,
                        clip_val=6.0,
                        qat_enabled=False,
                        keep_clip_on_export=spec.ffn_keep_clip_on_export,
                        skip_last_n_layers=spec.fp32_last_n_ffn_output,
                        skip_ffn_layers=spec.fp32_ffn_output_layers,
                        wrap_attn_output=spec.wrap_attn_output_qat,
                        skip_attn_output_layers=spec.fp32_attn_output_layers,
                    )
            if student.span_zone_head is not None and not any(k.startswith('span_zone_head.') for k in r_sd.keys()):
                student.span_zone_head.load_state_dict(student.zone_head.state_dict())
            zero_emb_rows = int((student.encoder.embeddings.word_embeddings.weight.detach().float().norm(dim=1) < 1e-6).sum().item())
            if zero_emb_rows > 100:
                raise RuntimeError(f'Corrupted resume checkpoint detected: {zero_emb_rows} exact-zero rows in word_embeddings.weight!')
            print(
                f'[{arm_name}] Warm-started from {resume_student_ckpt} '
                f'(missing={len(load_res.missing_keys)}, unexpected={len(load_res.unexpected_keys)}, '
                f'span_refiner_mode={eff_span_mode}, span_refiner_dim={eff_span_dim})',
                flush=True,
            )
            if grad_checkpointing and (not freeze_backbone_for_span) and hasattr(student.encoder, 'gradient_checkpointing_enable'):
                try:
                    student.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                except TypeError:
                    student.encoder.gradient_checkpointing_enable()
            meta_pre = {}
        else:
            if teacher_sd is not None:
                init_info = init_v11_student_from_teacher(student, teacher_sd, new_to_old_vocab=new_to_old)
                print(f'[{arm_name}] Teacher init: {init_info}', flush=True)
            if student.span_zone_head is not None:
                student.span_zone_head.load_state_dict(student.zone_head.state_dict())
            if grad_checkpointing and (not freeze_backbone_for_span) and hasattr(student.encoder, 'gradient_checkpointing_enable'):
                try:
                    student.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                except TypeError:
                    student.encoder.gradient_checkpointing_enable()

            if spec.enable_ffn_qat:
                attach_v11_ffn_qat(
                    student,
                    clip_val=6.0,
                    qat_enabled=False,
                    keep_clip_on_export=spec.ffn_keep_clip_on_export,
                    skip_last_n_layers=spec.fp32_last_n_ffn_output,
                    skip_ffn_layers=spec.fp32_ffn_output_layers,
                    wrap_attn_output=spec.wrap_attn_output_qat,
                    skip_attn_output_layers=spec.fp32_attn_output_layers,
                )

            if not freeze_backbone_for_span:
                meta_svd = init_meta_embeddings_from_backbone_svd(student)
                if meta_svd:
                    print(f'[{arm_name}] Meta SVD init: {meta_svd}', flush=True)
            meta_pre = (
                {}
                if freeze_backbone_for_span
                else _pre_distill_meta_encoder(
                    student,
                    teacher_model,
                    orig_tok,
                    orig_vocab_size,
                    old_to_new_t,
                    _tok_meta_with_cap,
                    all_train_rows,
                    device,
                    steps=int(spec.meta_pre_distill_steps),
                )
            )
            if meta_pre:
                print(f'[{arm_name}] Meta pre-distill: {meta_pre}', flush=True)

        planned_opt_steps = int(max_steps) if max_steps is not None else max(1, (epochs * max(1, len(all_train_rows) // batch_size)) // max(1, grad_accum))
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        stage2_start_step = int(planned_opt_steps * (1.0 - float(stage2_frac)))

        use_ema = planned_opt_steps >= 100
        ema_decay = 0.996 if freeze_backbone_for_span else (0.995 if planned_opt_steps <= 2500 else 0.997)
        if freeze_backbone_for_span:
            frozen_span_prefixes = ('span_refiner.', 'span_zone_head.', 'span_ctx_refine.', 'span_ctx_gate', 'span_head.')
            for pn, p in student.named_parameters():
                p.requires_grad_(any(pn.startswith(pfx) for pfx in frozen_span_prefixes))
            span_params = [p for p in student.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(span_params, lr=lr, weight_decay=0.01)
            warmup_f = min(150, max(1, planned_opt_steps // 10))

            def _frozen_lr_mult(step: int) -> float:
                if planned_opt_steps <= 1:
                    return 1.0
                if step < warmup_f:
                    return float(step + 1) / float(warmup_f)
                prog = min(1.0, float(step - warmup_f) / float(max(1, planned_opt_steps - warmup_f)))
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_frozen_lr_mult)
            ema_state = (
                {k: v.detach().float().clone() for k, v in student.named_parameters() if v.requires_grad}
                if use_ema else None
            )
            in_span_warmup = False
            n_tr_p = sum(p.numel() for p in span_params)
            print(
                f'[{arm_name}] Frozen-backbone span mode enabled (trainable_tensors={len(span_params)}, '
                f'trainable_params={n_tr_p / 1e6:.2f}M, lr={lr}, ema_decay={ema_decay})',
                flush=True,
            )
        else:
            span_param_prefixes = ('span_head.', 'span_ctx_refine.', 'span_ctx_gate', 'zone_head.')
            in_span_warmup = int(span_warmup_steps) > 0 and planned_opt_steps > 1
            if in_span_warmup:
                for pn, p in student.named_parameters():
                    p.requires_grad_(any(pn.startswith(pfx) for pfx in span_param_prefixes))
                span_params = [p for p in student.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(span_params, lr=3.0e-4, weight_decay=0.01)
                warmup_a = min(25, max(1, int(span_warmup_steps) // 4))
                sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: min(1.0, float(s + 1) / float(warmup_a)))
                ema_state = None
                print(f'[{arm_name}] Phase A span warmup enabled for {span_warmup_steps} steps (span_params={len(span_params)})', flush=True)
            else:
                opt, sched = _build_llrd_cosine_optimizer(
                    student,
                    lr,
                    planned_opt_steps,
                    llrd=(0.90 if has_resume else 0.92),
                    head_lr_mult=(2.0 if has_resume else 3.0),
                )
                ema_state = (
                    {k: v.detach().float().clone() for k, v in student.named_parameters() if v.requires_grad}
                    if use_ema else None
                )

        opt_steps = 0
        micro_steps = 0
        opt.zero_grad()
        last_gate_telemetry: dict[str, float] = {}
        stop_arm = False

        if freeze_backbone_for_span:
            span_pool = [
                r for r in train_rows
                if r.get('skills')
                and r.get('dataset_origin') != 'supplement_v2_fresh'
                and not r.get('qf_only_supervise', False)
            ]
            if not span_pool:
                span_pool = all_train_rows
            span_pool_weights = [
                1.8 if r.get('dataset_origin') == 'wave7_v111'
                else (1.4 if r.get('dataset_origin') == 'wave6_v101' else 1.0)
                for r in span_pool
            ]
            active_train_pool = span_pool
            active_weights = span_pool_weights
        else:
            active_train_pool = all_train_rows
            active_weights = sample_weights

        if max_steps is not None and len(active_train_pool) >= 50:
            batch_rng = random.Random(2026)
            total_micros = int(planned_opt_steps) * max(1, grad_accum)
            epoch_batches = [
                batch_rng.choices(active_train_pool, weights=active_weights, k=batch_size)
                for _ in range(total_micros)
            ]
            epoch_schedule = [epoch_batches]
        else:
            epoch_schedule = []
            for ep in range(epochs):
                rng_rows = list(active_train_pool)
                random.Random(100 + ep).shuffle(rng_rows)
                ep_batches = [rng_rows[off: off + batch_size] for off in range(0, len(rng_rows), batch_size)]
                if max_steps_per_epoch is not None:
                    ep_batches = ep_batches[:max_steps_per_epoch]
                epoch_schedule.append(ep_batches)

        for ep_batches in epoch_schedule:
            if stop_arm:
                break
            student.train()
            if freeze_backbone_for_span:
                set_v11_qat_mode(student, False)
            for sub in ep_batches:
                if max_steps is not None and opt_steps >= max_steps:
                    stop_arm = True
                    break
                is_stage2 = (not freeze_backbone_for_span) and (not in_span_warmup) and (
                    (opt_steps >= stage2_start_step) if max_steps is not None else (opt_steps >= int(0.75 * planned_opt_steps))
                )
                if spec.enable_ffn_qat:
                    set_v11_qat_mode(student, False if freeze_backbone_for_span else is_stage2)

                # Tokenize once with orig_tok (250K) so Teacher & Student share exact token/sentence offsets
                pk = pack_raw_jobs_batch_v11(sub, orig_tok, max_windows=6, max_window_tokens=384)
                col = collate_active_windows_v11(pk, pad_id=1)
                teacher_ids = col['input_ids'].clamp(max=orig_vocab_size - 1).to(device)
                student_ids = old_to_new_t[teacher_ids] if old_to_new_t is not None else teacher_ids.clamp(max=actual_vocab - 1)

                # Apply synchronized V10.1 meta dropout on real training sets
                if len(all_train_rows) >= 50:
                    drop_rng = random.Random(micro_steps + 777)
                    co_texts, ind_texts = [], []
                    for r in sub:
                        ct = (r.get('company_name') or '').strip()
                        it_s = (r.get('industry_raw') or '').strip()
                        if drop_rng.random() < 0.20:
                            ct, it_s = '', ''
                        else:
                            if drop_rng.random() < 0.40:
                                ct = ''
                            if drop_rng.random() < 0.45:
                                it_s = ''
                        co_texts.append(ct)
                        ind_texts.append(it_s)
                else:
                    co_texts = [(r.get('company_name') or '').strip() for r in sub]
                    ind_texts = [(r.get('industry_raw') or '').strip() for r in sub]

                t_co_ids, t_co_att = _tok_meta_with_cap(co_texts, orig_tok, orig_vocab_size)
                t_ind_ids, t_ind_att = _tok_meta_with_cap(ind_texts, orig_tok, orig_vocab_size)
                s_co_ids = old_to_new_t[torch.tensor(t_co_ids, dtype=torch.long, device=device)] if old_to_new_t is not None else torch.tensor(t_co_ids, dtype=torch.long, device=device).clamp(max=actual_vocab - 1)
                s_ind_ids = old_to_new_t[torch.tensor(t_ind_ids, dtype=torch.long, device=device)] if old_to_new_t is not None else torch.tensor(t_ind_ids, dtype=torch.long, device=device).clamp(max=actual_vocab - 1)

                hco = torch.tensor([1.0 if s else 0.0 for s in co_texts], dtype=torch.float32, device=device)
                hind = torch.tensor([1.0 if s else 0.0 for s in ind_texts], dtype=torch.float32, device=device)
                attn_d = col['attention_mask'].to(device)
                it_d = col['is_title_mask'].to(device)
                ib_d = col['is_body_mask'].to(device)
                sids_d = col['sentence_ids'].to(device)
                doc_d = col['doc_ids'].to(device)
                wpos_d = col['win_pos_ids'].to(device)
                ht_d = col['has_title'].to(device)

                mode = ('ste' if is_stage2 else 'soft') if spec.enable_early_gate else 'none'
                need_layer_align = (
                    (teacher_model is not None)
                    and (not freeze_backbone_for_span)
                    and (not in_span_warmup)
                    and bool(spec.layer_align_pairs)
                    and (spec.layer_align_weight > 0.0 or spec.l7_var_reg_weight > 0.0)
                )
                collect_s_indices = (
                    tuple(sorted({int(s_i) for s_i, _ in spec.layer_align_pairs}))
                    if need_layer_align
                    else None
                )
                with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=torch.float16):
                    out = student(
                        student_ids,
                        attn_d,
                        it_d,
                        ib_d,
                        sids_d,
                        doc_d,
                        wpos_d,
                        ht_d,
                        co_input_ids=s_co_ids,
                        co_attention_mask=torch.tensor(t_co_att, dtype=torch.long, device=device),
                        ind_input_ids=s_ind_ids,
                        ind_attention_mask=torch.tensor(t_ind_att, dtype=torch.long, device=device),
                        has_co=hco,
                        has_ind_raw=hind,
                        prune_mode=mode,
                        freeze_backbone_no_grad=freeze_backbone_for_span,
                        collect_layer_indices=collect_s_indices,
                    )

                    loss = out['banded_span_scores'].sum() * 0.0
                    d_loss_val = 0.0
                    t_out: dict[str, torch.Tensor] = {}
                    if teacher_model is not None:
                        B_d = int(col['num_docs'])
                        K_d = int(col['max_windows_in_batch'])
                        L_d = int(teacher_ids.shape[1])
                        t_ids = torch.ones((B_d, K_d, L_d), dtype=torch.long, device=device)
                        t_att = torch.zeros((B_d, K_d, L_d), dtype=torch.long, device=device)
                        t_it = torch.zeros((B_d, K_d, L_d), dtype=torch.long, device=device)
                        t_ib = torch.zeros((B_d, K_d, L_d), dtype=torch.long, device=device)
                        t_cm = torch.zeros((B_d, K_d), dtype=torch.long, device=device)
                        d_arr = col['doc_ids'].tolist()
                        w_arr = col['win_pos_ids'].tolist()
                        for wi, (di, wpi) in enumerate(zip(d_arr, w_arr)):
                            t_ids[di, wpi] = teacher_ids[wi]
                            t_att[di, wpi] = attn_d[wi]
                            t_it[di, wpi] = it_d[wi]
                            t_ib[di, wpi] = ib_d[wi]
                            t_cm[di, wpi] = 1
                        with torch.no_grad():
                            if need_layer_align:
                                enc_out_t = teacher_model.encoder(
                                    input_ids=t_ids.reshape(B_d * K_d, L_d),
                                    attention_mask=t_att.reshape(B_d * K_d, L_d),
                                    output_hidden_states=True,
                                )
                                h_local_t = enc_out_t.last_hidden_state.reshape(B_d, K_d, L_d, -1)
                                h_t = teacher_model.cross_chunk(h_local_t, t_att, t_cm)
                                zl_t = teacher_model.zone_head(h_t)
                            else:
                                enc_out_t = None
                                h_t, zl_t = teacher_model.encode_windows(t_ids, t_att, t_cm)
                            v_co_t = teacher_model.encode_short_text(
                                torch.tensor(t_co_ids, dtype=torch.long, device=device),
                                torch.tensor(t_co_att, dtype=torch.long, device=device),
                            )
                            v_ind_t = teacher_model.encode_short_text(
                                torch.tensor(t_ind_ids, dtype=torch.long, device=device),
                                torch.tensor(t_ind_att, dtype=torch.long, device=device),
                            )
                            t_out = teacher_model.forward_tier1_and_role(
                                h_t, t_att, t_it, t_cm, ht_d, zl_t,
                                v_co=v_co_t, v_ind_raw=v_ind_t, has_co=hco, has_ind_raw=hind,
                            )
                            h_sp_t = teacher_model.refine_span_hidden(h_t.float().reshape(B_d * K_d, L_d, -1), t_out['z_doc'], B_d, K_d)
                            bs_t, bio_t, _ = teacher_model.span_head.forward_proposal(
                                h_sp_t,
                                (t_att * t_cm[:, :, None]).reshape(B_d * K_d, L_d),
                                (t_ib * t_cm[:, :, None]).reshape(B_d * K_d, L_d),
                                zl_t.float().reshape(B_d * K_d, L_d, -1),
                            )
                            idx_d = torch.tensor(d_arr, dtype=torch.long, device=device)
                            idx_w = torch.tensor(w_arr, dtype=torch.long, device=device)
                            t_out['zone_logits'] = zl_t[idx_d, idx_w]
                            t_out['bio_logits'] = bio_t.reshape(B_d, K_d, L_d, -1)[idx_d, idx_w]
                            t_out['banded_span_scores'] = bs_t.reshape(B_d, K_d, L_d, -1)[idx_d, idx_w]
                            t_out['h_fused'] = h_t[idx_d, idx_w]
                            t_out['h_span'] = h_sp_t.reshape(B_d, K_d, L_d, -1)[idx_d, idx_w]
                            t_out['v_co'] = v_co_t
                            t_out['v_ind_raw'] = v_ind_t
                            if need_layer_align and enc_out_t is not None and enc_out_t.hidden_states is not None:
                                t_hs_all = enc_out_t.hidden_states
                                t_out['layer_hidden_states'] = {
                                    int(t_i): t_hs_all[int(t_i) + 1].reshape(B_d, K_d, L_d, -1)[idx_d, idx_w]
                                    for _, t_i in spec.layer_align_pairs
                                    if 0 <= int(t_i) + 1 < len(t_hs_all)
                                }
                        if freeze_backbone_for_span:
                            d_res = compute_v11_distillation_loss(
                                out,
                                t_out,
                                logit_weight=0.0,
                                hidden_weight=0.0,
                                span_weight=2.0,
                                span_hidden_weight=spec.span_hidden_weight,
                                meta_weight=0.0,
                                valid_span_mask=out.get('valid_band'),
                                valid_token_mask=attn_d,
                            )
                        elif in_span_warmup:
                            d_res = compute_v11_distillation_loss(
                                out,
                                t_out,
                                logit_weight=0.0,
                                hidden_weight=0.0,
                                span_weight=1.5,
                                span_hidden_weight=spec.span_hidden_weight,
                                meta_weight=0.0,
                                valid_span_mask=out.get('valid_band'),
                                valid_token_mask=attn_d,
                            )
                        else:
                            d_res = compute_v11_distillation_loss(
                                out,
                                t_out,
                                logit_weight=(2.5 if has_resume else 1.0),
                                hidden_weight=(1.0 if has_resume else 0.5),
                                span_weight=(1.2 if has_resume else 1.5),
                                l2_logit_boost=spec.l2_logit_boost,
                                token_hidden_weight=spec.token_hidden_weight,
                                span_hidden_weight=(0.5 * spec.span_hidden_weight),
                                layer_align_pairs=spec.layer_align_pairs,
                                layer_align_weight=spec.layer_align_weight,
                                l7_var_reg_weight=spec.l7_var_reg_weight,
                                meta_distill_proj=student.meta_distill_proj,
                                meta_weight=0.5,
                                has_co=hco,
                                has_ind_raw=hind,
                                valid_span_mask=out.get('valid_band'),
                                valid_token_mask=attn_d,
                            )
                        loss = loss + d_res['loss']
                        d_loss_val = float(d_res['loss'].detach().item())

                    if (not in_span_warmup) and (not freeze_backbone_for_span):
                        # Full multi-head ground-truth supervision (Role-anchored when warm-starting)
                        w_l2 = 1.5 if has_resume else 1.0
                        l2_targets = [num_l2 if r.get('is_oot') else l2_to_idx.get(r.get('role_id', ''), -1) for r in sub]
                        valid_l2 = [i for i, t in enumerate(l2_targets) if t >= 0]
                        if valid_l2:
                            l2_logits_sup = out['l2_logits'][valid_l2].float()
                            if float(role_logit_adj_tau) > 0.0:
                                l2_logits_sup = l2_logits_sup + float(role_logit_adj_tau) * l2_log_prior.unsqueeze(0)
                            loss = loss + w_l2 * F.cross_entropy(l2_logits_sup, torch.tensor([l2_targets[i] for i in valid_l2], dtype=torch.long, device=device))
                            if float(role_margin_weight) > 0.0:
                                in_tax_l2 = [i for i in valid_l2 if l2_targets[i] < num_l2]
                                if in_tax_l2:
                                    l2_it = out['l2_logits'][in_tax_l2, :num_l2].float()
                                    y_it = torch.tensor([l2_targets[i] for i in in_tax_l2], dtype=torch.long, device=device)
                                    true_sc = l2_it.gather(1, y_it.unsqueeze(1))
                                    masked_it = l2_it.scatter(1, y_it.unsqueeze(1), -1e4)
                                    k_neg = min(3, max(1, num_l2 - 1))
                                    top_neg = torch.topk(masked_it, k=k_neg, dim=-1).values
                                    loss = loss + float(role_margin_weight) * F.softplus(1.0 - (true_sc - top_neg)).mean()

                        l1_targets = [num_l1 if r.get('is_oot') else l1_to_i.get(r.get('role_l1', ''), -1) for r in sub]
                        valid_l1 = [i for i, t in enumerate(l1_targets) if t >= 0]
                        if valid_l1:
                            loss = loss + 0.35 * F.cross_entropy(out['l1_logits'][valid_l1], torch.tensor([l1_targets[i] for i in valid_l1], dtype=torch.long, device=device))

                        sec_targets = [(-1 if r.get('qf_only_supervise', False) else l2_to_idx.get(r.get('secondary_l2_role', ''), -1)) for r in sub]
                        valid_sec = [i for i, t in enumerate(sec_targets) if t >= 0]
                        if valid_sec:
                            loss = loss + 0.50 * F.cross_entropy(out['sec_l2_logits'][valid_sec], torch.tensor([sec_targets[i] for i in valid_sec], dtype=torch.long, device=device))
                        _SEN_GATE_NOISY_ORIGINS = {
                            'wave5_50k_v99_al', 'wave5_5k_oot_v5_seed', 'wave4_10k_acl',
                            'wave1_part04', 'supplement_v1_fresh',
                        }
                        _HYB_UNDER_ORIGINS = {'wave5_50k_v99_al', 'wave5_5k_oot_v5_seed'}
                        _HYB_OVER_ORIGINS = {'wave2_50k_al', 'wave4_10k_acl', 'wave3_20k_targeted', 'wave6_v101'}
                        _MGR_NOISY_ORIGINS = {
                            'wave5_50k_v99_al', 'wave5_5k_oot_v5_seed',
                            'wave1_part04', 'supplement_v1_fresh',
                        }
                        hyb_valid = [i for i, r in enumerate(sub) if (not r.get('qf_only_supervise', False)) and r.get('role_id') and not r.get('is_oot')]
                        if hyb_valid:
                            hyb_t = torch.tensor([1.0 if sub[i].get('secondary_l2_role') else 0.0 for i in hyb_valid], dtype=torch.float32, device=device)
                            hyb_bce = F.binary_cross_entropy_with_logits(
                                out['hybrid_logit'][hyb_valid].float(),
                                hyb_t,
                                pos_weight=torch.tensor(float(hybrid_pos_weight), device=device),
                                reduction='none',
                            )
                            if mask_noisy_wave_tier1:
                                hyb_w = torch.tensor(
                                    [
                                        1.5 if (sub[i].get('wave8_hyb_clean', False) or sub[i].get('wave9_hyb_clean', False))
                                        else (
                                            0.0 if sub[i].get('dataset_origin') in _HYB_UNDER_ORIGINS
                                            else (0.4 if sub[i].get('dataset_origin') in _HYB_OVER_ORIGINS else 1.0)
                                        )
                                        for i in hyb_valid
                                    ],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                hyb_den = hyb_w.sum()
                                if float(hyb_den.item()) > 0.0:
                                    loss = loss + 0.35 * ((hyb_bce * hyb_w).sum() / hyb_den)
                            else:
                                loss = loss + 0.35 * hyb_bce.mean()

                        vi_ind = [i for i, r in enumerate(sub) if (not r.get('qf_only_supervise', False)) and r.get('industry_vertical') in ind_to_i]
                        if vi_ind:
                            ind_ce = F.cross_entropy(
                                out['industry_logits'][vi_ind].float() + 0.40 * ind_log_prior.unsqueeze(0),
                                torch.tensor([ind_to_i[sub[i]['industry_vertical']] for i in vi_ind], dtype=torch.long, device=device),
                                reduction='none',
                            )
                            if mask_noisy_wave_tier1:
                                ind_w = torch.tensor(
                                    [2.0 if sub[i].get('wave9_ind_clean', False) else 1.0 for i in vi_ind],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                loss = loss + 0.90 * ((ind_ce * ind_w).sum() / ind_w.sum().clamp(min=1.0))
                            else:
                                loss = loss + 0.90 * ind_ce.mean()

                        vi_sen_sup = [i for i, r in enumerate(sub) if (not r.get('qf_only_supervise', False)) and r.get('sen_supervise', True) and r.get('seniority_level') is not None]
                        if vi_sen_sup:
                            vi_sen_gate = (
                                [
                                    i for i in vi_sen_sup
                                    if (
                                        sub[i].get('wave8_sen_clean', False)
                                        or sub[i].get('wave9_sen_clean', False)
                                        or (sub[i].get('dataset_origin') not in _SEN_GATE_NOISY_ORIGINS)
                                    )
                                ]
                                if mask_noisy_wave_tier1
                                else vi_sen_sup
                            )
                            if vi_sen_gate:
                                y_has_s = torch.tensor([0.0 if sub[i].get('seniority_level') == 'unspecified' else 1.0 for i in vi_sen_gate], dtype=torch.float32, device=device)
                                sen_bce = F.binary_cross_entropy_with_logits(
                                    out['seniority_has_logit'][vi_sen_gate].float(),
                                    y_has_s,
                                    reduction='none',
                                )
                                if mask_noisy_wave_tier1:
                                    sen_w = torch.tensor(
                                        [2.0 if (sub[i].get('wave8_sen_clean', False) or sub[i].get('wave9_sen_clean', False)) else 1.0 for i in vi_sen_gate],
                                        dtype=torch.float32,
                                        device=device,
                                    )
                                    loss = loss + 0.40 * ((sen_bce * sen_w).sum() / sen_w.sum().clamp(min=1.0))
                                else:
                                    loss = loss + 0.40 * sen_bce.mean()
                            vi_sen_spec = [i for i in vi_sen_sup if sub[i].get('seniority_level') in sen_to_i]
                            if vi_sen_spec:
                                y_sp = torch.tensor([sen_to_i[sub[i]['seniority_level']] for i in vi_sen_spec], dtype=torch.long, device=device)
                                l_sc = F.cross_entropy(out['seniority_cls_logits'][vi_sen_spec].float(), y_sp, label_smoothing=0.04)
                                ks = torch.arange(1, len(SENIORITY_SPEC_LABELS), device=device).unsqueeze(0)
                                coral_t = (y_sp.unsqueeze(1) >= ks).float()
                                l_coral = F.binary_cross_entropy_with_logits(out['seniority_coral_logits'][vi_sen_spec].float(), coral_t)
                                loss = loss + 0.50 * (0.5 * l_sc + 0.5 * l_coral)

                        vi_m = [i for i, r in enumerate(sub) if (not r.get('qf_only_supervise', False)) and r.get('mgr_supervise', True) and str(r.get('is_people_manager')).lower() in mgr_to_i]
                        if vi_m:
                            mgr_ce = F.cross_entropy(
                                out['manager_logits'][vi_m],
                                torch.tensor([mgr_to_i[str(sub[i]['is_people_manager']).lower()] for i in vi_m], dtype=torch.long, device=device),
                                reduction='none',
                            )
                            if mask_noisy_wave_tier1:
                                mgr_w = torch.tensor(
                                    [
                                        2.0 if sub[i].get('wave9_mgr_clean', False)
                                        else (0.25 if sub[i].get('dataset_origin') in _MGR_NOISY_ORIGINS else 1.0)
                                        for i in vi_m
                                    ],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                loss = loss + 0.85 * ((mgr_ce * mgr_w).sum() / mgr_w.sum().clamp(min=1.0))
                            else:
                                loss = loss + 0.85 * mgr_ce.mean()

                        vi_ai = [i for i, r in enumerate(sub) if (not r.get('qf_only_supervise', False)) and r.get('ai_adoption_level') in ai_to_i]
                        if vi_ai:
                            y_ai = torch.tensor([ai_to_i[sub[i]['ai_adoption_level']] for i in vi_ai], dtype=torch.long, device=device)
                            ai_ce = F.cross_entropy(out['ai_logits'][vi_ai].float(), y_ai, reduction='none')
                            pt_ai = torch.exp(-ai_ce)
                            loss = loss + 0.65 * (((1.0 - pt_ai) ** 1.5) * ai_ce).mean()

                        vi_qf = [i for i, r in enumerate(sub) if r.get('quality_flag') in qf_to_i]
                        if vi_qf:
                            loss = loss + 0.35 * F.cross_entropy(out['quality_flag_logits'][vi_qf], torch.tensor([qf_to_i[sub[i]['quality_flag']] for i in vi_qf], dtype=torch.long, device=device))

                        if float(spec.query_ortho_weight) > 0.0 and hasattr(student.shared_mq_pool, 'query_orthogonality_loss'):
                            loss = loss + float(spec.query_ortho_weight) * student.shared_mq_pool.query_orthogonality_loss()

                    # Ground-truth PU-Banded Span Proposal + BIO Boundary supervision (sharp boundaries + Teacher high-conf lexicon ignore)
                    pu_loss_val = 0.0
                    w_pu = 0.45 if freeze_backbone_for_span else (1.0 if in_span_warmup else (0.65 if has_resume else 1.40))
                    w_bio = 0.50 if freeze_backbone_for_span else (0.35 if (has_resume and not in_span_warmup) else 0.45)
                    if 'banded_span_scores' in out and 'valid_band' in out:
                        y_sp_t, pu_ign_t, noise_neg_t, y_bio_t, sk_win_m = _build_banded_span_and_bio_targets_v11(
                            col['raw_offsets_list'],
                            col['doc_ids'].tolist(),
                            sub,
                            int(out['banded_span_scores'].shape[1]),
                            max_width=int(student.span_head.max_width),
                            excluded_non_skills=excluded_non_skills or None,
                        )
                        y_sp_d = y_sp_t.to(device)
                        pu_ign_d = pu_ign_t.to(device)
                        noise_neg_d = noise_neg_t.to(device)
                        if teacher_model is not None and 'banded_span_scores' in t_out and t_out['banded_span_scores'].shape == y_sp_d.shape:
                            teacher_pos_extra = (t_out['banded_span_scores'].detach() > 0.25) & (y_sp_d < 0.5) & (~noise_neg_d)
                            pu_ign_d = pu_ign_d | teacher_pos_extra
                        sk_win_d = sk_win_m.to(device)
                        if float(sk_win_d.sum().item()) > 0.5:
                            pu_vec = _asymmetric_pu_loss_per_win(
                                y_sp_d,
                                out['banded_span_scores'],
                                out['valid_band'],
                                pu_ign_d,
                                noise_neg_d,
                                pos_margin=0.40,
                                pos_weight=1.0,
                                noise_margin=0.45,
                            )
                            l_pu = (pu_vec * sk_win_d).sum() / sk_win_d.sum().clamp(min=1.0)
                            loss = loss + w_pu * l_pu
                            pu_loss_val = float(l_pu.detach().item())
                        if (y_bio_t >= 0).any():
                            l_bio = F.cross_entropy(
                                out['bio_logits'].float().reshape(-1, 3),
                                y_bio_t.to(device).reshape(-1),
                                ignore_index=-100,
                            )
                            loss = loss + w_bio * l_bio

                    # Skill Span Details GT supervision + Teacher KL distillation
                    labeled_spans = [_extract_labeled_skill_char_spans(r.get('body') or '', r, cat_to_i, asrt_to_i) for r in sub]
                    sb_i, tb_i, ss_i, se_i, yc_i, ya_i = _map_labeled_spans_to_tokens(
                        col['raw_offsets_list'],
                        col['doc_ids'].tolist(),
                        col['win_pos_ids'].tolist(),
                        labeled_spans,
                        max_windows_k=int(col['max_windows_in_batch']),
                    )
                    if sb_i:
                        sb_t = torch.tensor(sb_i, dtype=torch.long, device=device)
                        ss_t = torch.tensor(ss_i, dtype=torch.long, device=device)
                        se_t = torch.tensor(se_i, dtype=torch.long, device=device)
                        cat_s, asrt_s = student.span_head.forward_span_details(
                            out['h_out'], out['zone_logits'], sb_t, ss_t, se_t, attn_flat=attn_d,
                        )
                        yc_t = torch.tensor(yc_i, dtype=torch.long, device=device)
                        ya_t = torch.tensor(ya_i, dtype=torch.long, device=device)
                        if (yc_t >= 0).any():
                            loss = loss + 0.50 * F.cross_entropy(cat_s.float(), yc_t, ignore_index=-100, label_smoothing=0.04)
                        if (ya_t >= 0).any():
                            asrt_w = (
                                torch.tensor(spec.assertion_class_weights, dtype=torch.float32, device=device)
                                if spec.assertion_class_weights is not None and len(spec.assertion_class_weights) == asrt_s.shape[-1]
                                else None
                            )
                            loss = loss + 0.60 * F.cross_entropy(asrt_s.float(), ya_t, weight=asrt_w, ignore_index=-100, label_smoothing=0.02)
                        if teacher_model is not None:
                            tb_t = torch.tensor(tb_i, dtype=torch.long, device=device)
                            with torch.no_grad():
                                cat_t, asrt_t = teacher_model.span_head.forward_span_details(
                                    h_sp_t,
                                    zl_t.float().reshape(B_d * K_d, L_d, -1),
                                    tb_t,
                                    ss_t,
                                    se_t,
                                    attn_flat=(t_att * t_cm[:, :, None]).reshape(B_d * K_d, L_d),
                                )
                            T_sp = 2.0
                            kl_cat = F.kl_div(F.log_softmax(cat_s.float() / T_sp, dim=-1), F.softmax(cat_t.float() / T_sp, dim=-1), reduction='batchmean') * (T_sp * T_sp)
                            kl_asrt = F.kl_div(F.log_softmax(asrt_s.float() / T_sp, dim=-1), F.softmax(asrt_t.float() / T_sp, dim=-1), reduction='batchmean') * (T_sp * T_sp)
                            loss = loss + 0.35 * (kl_cat + kl_asrt)

                    if spec.enable_early_gate:
                        spans_per_doc = [[(s[0], s[1]) for s in doc_sp] for doc_sp in labeled_spans]
                        s_tgt, s_val = build_sentence_keep_targets_v11(col['sentence_char_spans_list'], col['doc_ids'], spans_per_doc)
                        g_loss = compute_speculative_gate_loss(
                            out['sent_gate_logits'],
                            s_tgt.to(device),
                            s_val.to(device),
                            pos_weight=spec.gate_pos_weight,
                            target_keep_rate=spec.target_keep_rate,
                            budget_weight=4.0,
                        )
                        loss = loss + g_loss['loss']
                        last_gate_telemetry = {
                            'mean_keep_rate': round(g_loss['mean_keep_rate'], 4),
                            'pos_recall_at_035': round(g_loss['pos_recall_at_035'], 4),
                            'pos_recall_at_050': round(g_loss.get('pos_recall_at_050', 1.0), 4),
                            'missed_skill_sent_rate': round(g_loss['missed_skill_sent_rate'], 4),
                        }

                scaled_loss = loss / max(1, grad_accum)
                scaler.scale(scaled_loss).backward()
                micro_steps += 1
                if micro_steps % max(1, grad_accum) == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                    prev_scale = scaler.get_scale() if amp_enabled else 1.0
                    scaler.step(opt)
                    scaler.update()
                    if (not amp_enabled) or (scaler.get_scale() >= prev_scale):
                        sched.step()
                    opt.zero_grad()
                    opt_steps += 1
                    if ema_state is not None:
                        with torch.no_grad():
                            for pn, p in student.named_parameters():
                                if pn in ema_state:
                                    ema_state[pn].mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)
                    if opt_steps == 1 or opt_steps % 100 == 0 or (in_span_warmup and opt_steps >= int(span_warmup_steps)):
                        ph_str = 'ph=FRZ' if freeze_backbone_for_span else ('ph=A' if in_span_warmup else 'ph=B')
                        g_str = f" keep={last_gate_telemetry.get('mean_keep_rate', 1.0):.2f} r35={last_gate_telemetry.get('pos_recall_at_035', 1.0):.3f} r50={last_gate_telemetry.get('pos_recall_at_050', 1.0):.3f}" if spec.enable_early_gate else ''
                        print(f'  [{arm_name}] step={opt_steps}/{planned_opt_steps} {ph_str} stg2={int(is_stage2)} loss={float(loss.detach().item()):.3f} distill={d_loss_val:.3f} pu={pu_loss_val:.3f}{g_str} ({time.time()-arm_t0:.0f}s)', flush=True)
                    if in_span_warmup and opt_steps >= int(span_warmup_steps):
                        in_span_warmup = False
                        for p in student.parameters():
                            p.requires_grad_(True)
                        rem_steps = max(1, planned_opt_steps - int(span_warmup_steps))
                        opt, sched = _build_llrd_cosine_optimizer(
                            student,
                            lr,
                            rem_steps,
                            llrd=(0.90 if has_resume else 0.92),
                            head_lr_mult=(2.0 if has_resume else 3.0),
                        )
                        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
                        if use_ema:
                            ema_state = {k: v.detach().float().clone() for k, v in student.named_parameters() if v.requires_grad}
                        print(f'[{arm_name}] Phase B joint fine-tuning started at step {opt_steps}/{planned_opt_steps} (lr={lr}, rem_steps={rem_steps})', flush=True)

        if micro_steps % max(1, grad_accum) != 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            opt_steps += 1
            if ema_state is not None:
                with torch.no_grad():
                    for pn, p in student.named_parameters():
                        if pn in ema_state:
                            ema_state[pn].mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)

        if ema_state is not None:
            with torch.no_grad():
                for pn, p in student.named_parameters():
                    if pn in ema_state:
                        p.copy_(ema_state[pn].to(p.dtype))
            print(f'[{arm_name}] Loaded EMA weights (decay={ema_decay})', flush=True)

        set_v11_qat_mode(student, False)
        def _eval_meta_tok(texts):
            return _tok_meta_with_cap(texts, orig_tok, orig_vocab_size)
        # Note: pass student_tok + None remap when evaluating real standalone student tokenizer,
        # or orig_tok + old_to_new_t — here we use student_tok (cap=actual_vocab) as deployed!
        t1_metrics = _eval_v11_split(
            student,
            eval_split[:1200],
            student_tok,
            lambda texts: _tok_meta_with_cap(texts, student_tok, actual_vocab),
            l2_to_idx,
            device=device,
        )
        n12_metrics = (
            _eval_v11_split(
                student,
                new12_test[:1000],
                student_tok,
                lambda texts: _tok_meta_with_cap(texts, student_tok, actual_vocab),
                l2_to_idx,
                device=device,
            )
            if new12_test else {}
        )
        sea_metrics = (
            _eval_v11_split(
                student,
                sea_eval_rows[:500],
                student_tok,
                lambda texts: _tok_meta_with_cap(texts, student_tok, actual_vocab),
                l2_to_idx,
                device=device,
            )
            if sea_eval_rows else {}
        )
        golden_metrics = (
            _eval_v11_golden(
                student,
                golden_rows,
                student_tok,
                lambda texts: _tok_meta_with_cap(texts, student_tok, actual_vocab),
                l2_to_idx,
                device=device,
            )
            if golden_rows else {}
        )
        qf_metrics = _eval_v11_qf(
            student,
            eval_split[:1200],
            flagged_test,
            student_tok,
            lambda texts: _tok_meta_with_cap(texts, student_tok, actual_vocab),
            device=device,
        )
        gate_sweep: dict[str, dict[str, float]] = {}
        if spec.enable_early_gate and eval_split:
            orig_thr = float(student.cfg.early_gate_threshold)
            for sw_thr in (0.35, 0.45, 0.55):
                student.cfg.early_gate_threshold = sw_thr
                gate_sweep[f'thr_{sw_thr:.2f}'] = _eval_v11_split(
                    student,
                    eval_split[:300],
                    student_tok,
                    lambda texts: _tok_meta_with_cap(texts, student_tok, actual_vocab),
                    l2_to_idx,
                    device=device,
                )
            student.cfg.early_gate_threshold = orig_thr

        torch.save({'model_state_dict': student.state_dict(), 'config': cfg.to_dict()}, str(arm_dir / f'{arm_name}.pt'))
        print(
            f'[{arm_name}] eval tier1={t1_metrics} v5_new12={n12_metrics} sea={sea_metrics} golden={golden_metrics} qf={qf_metrics}',
            flush=True,
        )
        manifest = export_v11_onnx_bundle(
            student,
            tok_path,
            arm_dir / 'onnx_bundle',
            quantize_int8=True,
            quantize_ffn_output=spec.quantize_ffn_output,
            fp32_last_n_ffn_output=spec.fp32_last_n_ffn_output,
            fp32_ffn_output_layers=spec.fp32_ffn_output_layers,
            fp32_attn_output_layers=spec.fp32_attn_output_layers,
            keep_fp32=False,
        )
        pareto_results[arm_name] = {
            'opt_steps': opt_steps,
            'elapsed_sec': round(time.time() - arm_t0, 1),
            'meta_pre_distill': meta_pre,
            'last_gate_telemetry': last_gate_telemetry,
            'tier1_eval': t1_metrics,
            'v5_new12_eval': n12_metrics,
            'sea_eval': sea_metrics,
            'golden_eval': golden_metrics,
            'qf_eval': qf_metrics,
            'gate_sweep': gate_sweep,
            'onnx_manifest': manifest['artifacts'],
        }
        report = {
            'mode': 'train',
            'device': str(device),
            'amp_enabled': amp_enabled,
            'train_rows': len(train_rows),
            'golden_rows': len(golden_rows),
            'teacher_loaded': teacher_model is not None,
            'arms': pareto_results,
        }
        (out_dir / 'exp15_pareto_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    report = {
        'mode': 'train',
        'device': str(device),
        'amp_enabled': amp_enabled,
        'train_rows': len(train_rows),
        'golden_rows': len(golden_rows),
        'teacher_loaded': teacher_model is not None,
        'arms': pareto_results,
    }
    (out_dir / 'exp15_pareto_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description='Exp 15 V11 Speed-vs-Accuracy Pareto Ablation & Bench')
    ap.add_argument('--mode', choices=('smoke', 'arch-bench', 'train'), default='smoke')
    ap.add_argument(
        '--arms',
        nargs='+',
        default=['arm1_6l_distill', 'arm2_8l_distill', 'arm3_6l_ffn2048_qat', 'arm4_6l_earlygate_r45', 'arm5_8l_earlygate_r45'],
        choices=list(EXP15_ARMS.keys()),
    )
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--data-jsonl', type=Path, default=DEFAULT_145K_JSONL)
    ap.add_argument('--golden-jsonl', type=Path, default=DEFAULT_GOLDEN_JSONL)
    ap.add_argument('--v100-bundle', type=Path, default=DEFAULT_V100_BUNDLE)
    ap.add_argument('--tokenizer-json', type=Path, default=None)
    ap.add_argument('--taxonomy-csv', type=Path, default=None)
    ap.add_argument('--teacher-ckpt', type=Path, default=DEFAULT_V100_CKPT)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--per-bucket', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=1)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--max-steps-per-epoch', type=int, default=None)
    ap.add_argument('--stage2-frac', type=float, default=0.25)
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--grad-checkpointing', action='store_true')
    ap.add_argument('--resume-student-ckpt', type=Path, default=None)
    ap.add_argument('--resume-tokenizer-json', type=Path, default=None)
    ap.add_argument('--resume-vocab-remap', type=Path, default=None)
    ap.add_argument('--span-warmup-steps', type=int, default=0)
    ap.add_argument('--freeze-backbone-for-span', action='store_true')
    ap.add_argument('--span-refiner-mode', choices=('mlp', 'hybrid_conv_attn'), default='mlp')
    ap.add_argument('--span-refiner-dim', type=int, default=256)
    ap.add_argument('--role-logit-adj-tau', type=float, default=0.0)
    ap.add_argument('--role-margin-weight', type=float, default=0.0)
    ap.add_argument('--excluded-non-skills-json', type=Path, default=None)
    ap.add_argument('--hybrid-pos-weight', type=float, default=1.35)
    ap.add_argument('--mask-noisy-wave-tier1', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.mode == 'smoke':
        res = run_smoke_mode(args.out_dir, args.arms)
    elif args.mode == 'arch-bench':
        res = run_arch_bench_mode(
            args.out_dir,
            args.arms,
            data_jsonl=args.data_jsonl,
            v100_bundle=args.v100_bundle,
            threads=args.threads,
            per_bucket=args.per_bucket,
        )
    else:
        res = run_train_mode(
            args.out_dir,
            args.arms,
            data_jsonl=args.data_jsonl,
            golden_jsonl=args.golden_jsonl,
            teacher_ckpt=args.teacher_ckpt,
            v100_bundle=args.v100_bundle,
            tokenizer_json=args.tokenizer_json,
            taxonomy_csv=args.taxonomy_csv,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            max_steps=args.max_steps,
            max_steps_per_epoch=args.max_steps_per_epoch,
            stage2_frac=args.stage2_frac,
            use_amp=(not args.no_amp),
            grad_checkpointing=args.grad_checkpointing,
            resume_student_ckpt=args.resume_student_ckpt,
            resume_tokenizer_json=args.resume_tokenizer_json,
            resume_vocab_remap=args.resume_vocab_remap,
            span_warmup_steps=args.span_warmup_steps,
            freeze_backbone_for_span=args.freeze_backbone_for_span,
            span_refiner_mode=args.span_refiner_mode,
            span_refiner_dim=args.span_refiner_dim,
            role_logit_adj_tau=args.role_logit_adj_tau,
            role_margin_weight=args.role_margin_weight,
            excluded_non_skills_json=args.excluded_non_skills_json,
            hybrid_pos_weight=args.hybrid_pos_weight,
            mask_noisy_wave_tier1=args.mask_noisy_wave_tier1,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
