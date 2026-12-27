"""XData V11 Fast Architecture Chunker: Sentence-Aligned Packing & 2D Active-Window Collation.

Implements Optimizations #2 and #3:
1. Strict Sentence-Aligned Packing (`overlap_chars=0`):
   - Splits JD bodies along clean sentence/newline/bullet boundaries (`split_body_sentences_v11`)
     without slicing inside a sentence or emitting redundant overlapping char spans.
   - Emits per-token `sentence_ids` (`0` = title/prefix/special, `1..S_w` = body sentences)
     and exact `sentence_char_spans` in `raw_body`, directly feeding `EarlyZoneGate` (Scheme A)
     and preserving exact verbatim character offsets (`raw_offsets`).
2. Native 2D Active-Window Collation (`collate_active_windows_v11`):
   - Packs variable-length documents into `[N_active_windows, L_batch]` + `doc_ids` +
     `win_pos_ids`, completely eliminating the 28%–42% empty padding windows created by
     rectangular `[B, max_K, max_L]` batching.
"""
from __future__ import annotations

import bisect
import re

import torch

from raw_chunker import (
    MAX_SPAN_WIDTH_V7,
    MAX_WINDOW_TOKENS_V7,
    _decode_window_encoding,
    _est_tokens,
    _prefix_for_title,
)
from raw_chunker_v9 import _score_segment_salience

MAX_WINDOWS_V11_TRAIN = 6
MAX_WINDOWS_V11_INFER = 6
MAX_SENTS_PER_WINDOW = 64

_SENT_BOUNDARY_RE = re.compile(r'(?<=[。！？；;!?])\s*|(?<=\.)\s+')
_INLINE_BULLET_RE = re.compile(r'(?=\s*[•●▪▸◆◇■□]\s*)')
_HTML_BLOCK_TAG_RE = re.compile(
    r'(?:<br(?:\s[^<>]*|/)?>|</(?:p|div|gdiv|li|h[1-6]|tr|blockquote|pre|section|article|header|footer|dt|dd)>)',
    re.I,
)
_HTML_TAG_RE = re.compile(
    r'</?(?:br|p|li|ul|ol|div|gdiv|span|strong|b|i|em|u|h[1-6]|a|hr|blockquote|pre|code|font|small|sub|sup|'
    r'table|thead|tbody|tr|td|th|section|article|header|footer|dl|dt|dd|meta|img)(?:\s[^<>]*|/)?>',
    re.I,
)
_HTML_SPACE_ENTITY_RE = re.compile(r'&(?:nbsp|bull|middot|zwj|zwnj|ensp|emsp|thinsp);', re.I)
_LINKEDIN_SHOW_MORE_LESS_RE = re.compile(r'(?:(?:(?<=\s)|^)(?:Show\s+more|Show\s+less)\s*)+$', re.I)


def _mask_with_spaces(match: re.Match[str]) -> str:
    return ' ' * (match.end() - match.start())


def _mask_block_with_newline(match: re.Match[str]) -> str:
    return '\n' + ' ' * (match.end() - match.start() - 1)


def sanitize_raw_body_preserve_offsets(body: str | None) -> str:
    """Mask HTML tags, spacing entities, and trailing LinkedIn controls preserving offsets and block newlines."""
    if not body:
        return ''
    masked = _HTML_BLOCK_TAG_RE.sub(_mask_block_with_newline, body)
    masked = _HTML_TAG_RE.sub(_mask_with_spaces, masked)
    masked = _HTML_SPACE_ENTITY_RE.sub(_mask_with_spaces, masked)
    return _LINKEDIN_SHOW_MORE_LESS_RE.sub(_mask_with_spaces, masked)


def split_body_sentences_v11(raw_body: str, max_sent_chars: int = 120) -> list[tuple[int, int]]:
    """Split `raw_body` into non-overlapping sentence `(char_start, char_end)` spans.

    Contiguous non-empty spans cover `raw_body` along newlines, sentence terminators,
    and bullets without ever duplicating characters (`overlap == 0`). Oversized sentences
    exceeding `max_sent_chars` are split cleanly at punctuation or whitespace into ~35-45 token clauses.
    """
    n = len(raw_body)
    if n == 0:
        return []

    # Step 1: line segments preserving trailing newlines inside each span
    line_spans: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r'\n+', raw_body):
        end = m.end()
        if end > pos:
            line_spans.append((pos, end))
        pos = end
    if pos < n:
        line_spans.append((pos, n))

    # Step 2: split lines into sentences + optional bullet breaks
    raw_sents: list[tuple[int, int]] = []
    for ls, le in line_spans:
        sub = raw_body[ls:le]
        cuts = [0]
        for sm in _SENT_BOUNDARY_RE.finditer(sub):
            if sm.end() > cuts[-1]:
                cuts.append(sm.end())
        if len(sub) > 80:
            for bm in _INLINE_BULLET_RE.finditer(sub):
                if bm.start() > 0:
                    cuts.append(bm.start())
        cuts.append(len(sub))
        cuts = sorted(set(cuts))

        for a, b in zip(cuts[:-1], cuts[1:]):
            gs, ge = ls + a, ls + b
            if ge <= gs or not raw_body[gs:ge].strip():
                continue
            # Step 3: sub-split oversized sentences cleanly
            cur = gs
            while ge - cur > max_sent_chars:
                limit = min(ge, cur + max_sent_chars)
                chunk = raw_body[cur:limit]
                p_cut = max(
                    chunk.rfind('。'),
                    chunk.rfind('；'),
                    chunk.rfind('、'),
                    chunk.rfind('，'),
                    chunk.rfind(','),
                    chunk.rfind('/'),
                    chunk.rfind(' '),
                )
                if p_cut >= max_sent_chars // 3:
                    nxt = cur + p_cut + 1
                else:
                    nxt = limit
                if nxt <= cur:
                    nxt = limit
                if raw_body[cur:nxt].strip():
                    raw_sents.append((cur, nxt))
                cur = nxt
            if ge > cur and raw_body[cur:ge].strip():
                raw_sents.append((cur, ge))

    if not raw_sents and raw_body.strip():
        return [(0, n)]
    return raw_sents


def _pack_sentence_windows(
    raw_body: str,
    sents: list[tuple[int, int]],
    prefix_toks_est: int,
    *,
    max_windows: int,
    max_window_tokens: int,
    max_sents_per_window: int,
) -> list[tuple[int, int, list[tuple[int, int]], float]]:
    """Group non-overlapping whole sentences into windows without slicing mid-sentence."""
    if not sents:
        return [(0, 0, [], 1.0)]

    budget = max(120, max_window_tokens - prefix_toks_est - 24)
    sent_toks = [_est_tokens(raw_body[s:e]) for s, e in sents]
    sent_sal = [_score_segment_salience(raw_body[s:e]) for s, e in sents]

    windows: list[tuple[int, int, list[tuple[int, int]], float]] = []
    idx = 0
    n_sents = len(sents)
    while idx < n_sents:
        win_sents: list[tuple[int, int]] = [sents[idx]]
        acc_toks = sent_toks[idx]
        sal_sum = sent_sal[idx] * max(1, sent_toks[idx])
        tok_sum = max(1, sent_toks[idx])
        j = idx + 1
        while j < n_sents:
            st = sent_toks[j]
            if acc_toks + st > budget:
                break
            win_sents.append(sents[j])
            acc_toks += st
            sal_sum += sent_sal[j] * max(1, st)
            tok_sum += max(1, st)
            j += 1

        # Compact trailing sentences if a single window has > max_sents_per_window short bullets
        if len(win_sents) > max_sents_per_window:
            merged: list[tuple[int, int]] = []
            group_size = (len(win_sents) + max_sents_per_window - 1) // max_sents_per_window
            for g in range(0, len(win_sents), group_size):
                blk = win_sents[g: g + group_size]
                merged.append((blk[0][0], blk[-1][1]))
            win_sents = merged[:max_sents_per_window]

        win_s = win_sents[0][0]
        win_e = win_sents[-1][1]
        windows.append((win_s, win_e, win_sents, sal_sum / tok_sum))
        idx = j

    if len(windows) <= max_windows:
        return windows
    if max_windows <= 1:
        return windows[:1]
    rest = [(i, w[3]) for i, w in enumerate(windows) if i > 0]
    rest.sort(key=lambda x: (-x[1], x[0]))
    chosen_idx = sorted([0] + [i for i, _ in rest[: max_windows - 1]])
    return [windows[i] for i in chosen_idx]


def _assign_token_sentence_ids(
    raw_offsets: list[tuple[int, int]],
    is_body: list[int],
    win_sents: list[tuple[int, int]],
) -> list[int]:
    """Map each token in a window to `0` (non-body) or `1..len(win_sents)` sentence ID."""
    if not win_sents:
        return [0] * len(raw_offsets)

    starts = [s for s, _ in win_sents]
    out: list[int] = []
    n_sents = len(win_sents)
    for (rs, re_i), ib in zip(raw_offsets, is_body):
        if not ib or rs < 0 or re_i <= rs:
            out.append(0)
            continue
        mid = (rs + re_i) // 2
        idx = bisect.bisect_right(starts, mid) - 1
        if idx < 0:
            idx = 0
        elif idx >= n_sents:
            idx = n_sents - 1
        out.append(idx + 1)
    return out


def pack_raw_job_windows_v11(
    title: str | None,
    body: str | None,
    tokenizer,
    *,
    max_windows: int = MAX_WINDOWS_V11_INFER,
    max_window_tokens: int = MAX_WINDOW_TOKENS_V7,
    max_sents_per_window: int = MAX_SENTS_PER_WINDOW,
) -> dict:
    """Pack a single raw JD using strict sentence-aligned windows (`overlap_chars=0`)."""
    return pack_raw_jobs_batch_v11(
        [{'title': title, 'body': body}],
        tokenizer,
        max_windows=max_windows,
        max_window_tokens=max_window_tokens,
        max_sents_per_window=max_sents_per_window,
        batch_size=1,
    )[0]


def pack_raw_jobs_batch_v11(
    rows: list[dict],
    tokenizer,
    *,
    max_windows: int = MAX_WINDOWS_V11_INFER,
    max_window_tokens: int = MAX_WINDOW_TOKENS_V7,
    max_sents_per_window: int = MAX_SENTS_PER_WINDOW,
    batch_size: int = 512,
) -> list[dict]:
    """Batched V11 sentence-aligned packer producing `sentence_ids` and exact `raw_offsets`."""
    job_meta: list[tuple[str | None, str, int, int]] = []
    flat_texts: list[str] = []
    flat_meta: list[tuple[int, int, int, int, int, int, int, int, int, list[tuple[int, int]]]] = []

    for r_idx, row in enumerate(rows):
        title = row.get('title')
        raw_body = sanitize_raw_body_preserve_offsets(row.get('body'))
        body_len = len(raw_body)
        prefix, prefix_len, title_start, title_end, has_title = _prefix_for_title(title)
        if body_len == 0 or not raw_body.strip():
            selected = [(0, 0, [], 1.0)]
        else:
            sents = split_body_sentences_v11(raw_body)
            selected = _pack_sentence_windows(
                raw_body,
                sents,
                max(6, len(prefix) // 3),
                max_windows=max_windows,
                max_window_tokens=max_window_tokens,
                max_sents_per_window=max_sents_per_window,
            )
        job_meta.append((title, raw_body, has_title, len(selected)))
        for w_idx, (ws, we, win_sents, _) in enumerate(selected):
            flat_texts.append(prefix + raw_body[ws:we])
            flat_meta.append(
                (r_idx, w_idx, ws, we, prefix_len, title_start, title_end, has_title, body_len, win_sents)
            )

    packed: list[list[dict | None]] = [[None] * m[3] for m in job_meta]
    for off in range(0, len(flat_texts), batch_size):
        enc = tokenizer(
            flat_texts[off: off + batch_size],
            truncation=True,
            max_length=max_window_tokens,
            return_offsets_mapping=True,
        )
        for bi in range(len(enc['input_ids'])):
            r_idx, w_idx, ws, we, p_len, t_s, t_e, ht, b_len, win_sents = flat_meta[off + bi]
            win, _ = _decode_window_encoding(
                enc['input_ids'][bi],
                enc['offset_mapping'][bi],
                win_s=ws,
                win_e=we,
                prefix_len=p_len,
                title_start=t_s,
                title_end=t_e,
                has_title=ht,
                body_len=b_len,
            )
            win['sentence_ids'] = _assign_token_sentence_ids(
                win['raw_offsets'], win['is_body'], win_sents,
            )
            win['sentence_char_spans'] = win_sents
            packed[r_idx][w_idx] = win

    return [
        {
            'raw_title': (job_meta[i][0] or '').strip(),
            'has_title': job_meta[i][2],
            'windows': [w for w in packed[i] if w is not None],
        }
        for i in range(len(job_meta))
    ]


def collate_active_windows_v11(
    packed_jobs: list[dict],
    *,
    pad_id: int = 1,
    max_seq_len: int | None = None,
) -> dict:
    """Collate packed V11 jobs into flat 2D active-window tensors `[N_win, L_batch]`.

    Unlike rectangular `[B, max_K, max_L]` batching, documents with `K=1` (e.g. title-only
    or short JDs) consume strictly 1 row in `[N_win, L_batch]` even when mixed in the same
    batch as `K=6` ultra-long JDs.
    """
    num_docs = len(packed_jobs)
    if num_docs == 0:
        raise ValueError('collate_active_windows_v11 received empty packed_jobs list')

    flat_wins: list[dict] = []
    doc_ids_list: list[int] = []
    win_pos_list: list[int] = []
    has_title_list: list[float] = []

    for d_idx, job in enumerate(packed_jobs):
        has_title_list.append(float(job.get('has_title', 0)))
        wins = job.get('windows') or []
        if not wins:
            raise ValueError(f'Job {d_idx} has zero windows')
        for w_pos, win in enumerate(wins):
            flat_wins.append(win)
            doc_ids_list.append(d_idx)
            win_pos_list.append(w_pos)

    raw_max_l = max(len(w['ids']) for w in flat_wins)
    L = min(raw_max_l, int(max_seq_len)) if max_seq_len is not None else raw_max_l
    L = max(1, L)
    N_win = len(flat_wins)

    input_ids = torch.full((N_win, L), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((N_win, L), dtype=torch.long)
    is_title_mask = torch.zeros((N_win, L), dtype=torch.long)
    is_body_mask = torch.zeros((N_win, L), dtype=torch.long)
    sentence_ids = torch.zeros((N_win, L), dtype=torch.long)
    raw_offsets_list: list[list[tuple[int, int]]] = []
    sentence_char_spans_list: list[list[tuple[int, int]]] = []

    for wi, win in enumerate(flat_wins):
        cur_len = min(L, len(win['ids']))
        input_ids[wi, :cur_len] = torch.tensor(win['ids'][:cur_len], dtype=torch.long)
        attention_mask[wi, :cur_len] = 1
        is_title_mask[wi, :cur_len] = torch.tensor(win['is_title'][:cur_len], dtype=torch.long)
        is_body_mask[wi, :cur_len] = torch.tensor(win['is_body'][:cur_len], dtype=torch.long)
        s_ids = win.get('sentence_ids')
        if s_ids is not None:
            sentence_ids[wi, :cur_len] = torch.tensor(s_ids[:cur_len], dtype=torch.long)
        offs = list(win['raw_offsets'][:cur_len])
        if cur_len < L:
            offs.extend([(-1, -1)] * (L - cur_len))
        raw_offsets_list.append(offs)
        sentence_char_spans_list.append(list(win.get('sentence_char_spans') or []))

    # Theoretical rectangular equivalent tokens vs active tokens
    max_k = max(len(j['windows']) for j in packed_jobs)
    rect_tokens = num_docs * max_k * L
    active_tokens = int(attention_mask.sum().item())

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'is_title_mask': is_title_mask,
        'is_body_mask': is_body_mask,
        'sentence_ids': sentence_ids,
        'doc_ids': torch.tensor(doc_ids_list, dtype=torch.long),
        'win_pos_ids': torch.tensor(win_pos_list, dtype=torch.long),
        'has_title': torch.tensor(has_title_list, dtype=torch.float32),
        'num_docs': num_docs,
        'max_windows_in_batch': max_k,
        'active_windows': N_win,
        'padding_saved_frac': float(1.0 - (N_win / max(1, num_docs * max_k))),
        'active_token_density': float(active_tokens / max(1, rect_tokens)),
        'raw_offsets_list': raw_offsets_list,
        'sentence_char_spans_list': sentence_char_spans_list,
    }


def build_sentence_keep_targets_v11(
    sentence_char_spans_list: list[list[tuple[int, int]]],
    doc_ids: torch.Tensor | list[int],
    gold_skill_char_spans_per_job: list[list[tuple[int, int]]],
    max_sents: int = MAX_SENTS_PER_WINDOW,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive exact binary sentence-keep supervision from verbatim skill spans (including negated).

    Returns `(sent_keep_targets [N_win, max_sents], sent_valid_mask [N_win, max_sents])`.
    A sentence `j` gets target `1.0` if any gold skill span overlaps its `(char_s, char_e)` span.
    """
    n_win = len(sentence_char_spans_list)
    targets = torch.zeros((n_win, max_sents), dtype=torch.float32)
    valid = torch.zeros((n_win, max_sents), dtype=torch.float32)
    d_list = doc_ids.tolist() if isinstance(doc_ids, torch.Tensor) else list(doc_ids)

    for wi, s_spans in enumerate(sentence_char_spans_list):
        d_idx = int(d_list[wi])
        g_spans = gold_skill_char_spans_per_job[d_idx] if d_idx < len(gold_skill_char_spans_per_job) else ()
        for si, (cs, ce) in enumerate(s_spans[:max_sents]):
            valid[wi, si] = 1.0
            for gs, ge in g_spans:
                if max(cs, gs) < min(ce, ge):
                    targets[wi, si] = 1.0
                    break
    return targets, valid


__all__ = [
    'MAX_SENTS_PER_WINDOW',
    'MAX_SPAN_WIDTH_V7',
    'MAX_WINDOWS_V11_INFER',
    'MAX_WINDOWS_V11_TRAIN',
    'MAX_WINDOW_TOKENS_V7',
    'build_sentence_keep_targets_v11',
    'collate_active_windows_v11',
    'pack_raw_job_windows_v11',
    'pack_raw_jobs_batch_v11',
    'sanitize_raw_body_preserve_offsets',
    'split_body_sentences_v11',
]
