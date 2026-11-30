"""Zero-rule multi-window raw job packer and training-only silver supervision builder for v7."""
from __future__ import annotations

import re

import numpy as np

from condenser import (
    _EXTRA_DUTY_HEADER_RE,
    _EXTRA_NEGATION_RE,
    _EXTRA_OTHER_HEADER_RE,
    _EXTRA_PREF_HEADER_RE,
    _EXTRA_REQ_HEADER_RE,
    _INLINE_BULLET_SPLIT_RE,
    _extract_job_clauses,
)
from model import SKILL_ASSERT_TO_IDX, SKILL_CAT_TO_IDX
from xdata_pipeline.cleaning import body_rules

LZONE_NOISE = 0
LZONE_NEGATED = 1
LZONE_DUTY = 2
LZONE_REQ_REQUIRED = 3
LZONE_REQ_PREFERRED = 4
NUM_LATENT_ZONES = 5

MAX_WINDOWS_V7 = 4
MAX_WINDOW_TOKENS_V7 = 384
MAX_SPAN_WIDTH_V7 = 14

_PREFIX_HEAD = 'query: [title] '
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[。；;！？!?])\s*|(?<=\.)\s+')
_EST_TOKEN_RE = re.compile(r'[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]')


def _est_tokens(txt: str) -> int:
    """Fast heuristic subword count for SentencePiece pre-packing (~15% safety headroom)."""
    est = 0.0
    for m in _EST_TOKEN_RE.finditer(txt):
        seg = m.group()
        if seg.isspace():
            continue
        if seg.isascii() and seg[0].isalnum():
            est += max(1.0, len(seg) / 3.8)
        elif '\u4e00' <= seg[0] <= '\u9fff':
            est += 0.72
        else:
            est += 1.0
    return int(est * 1.08) + 1


def _raw_segments(raw_body: str, *, max_seg_chars: int = 380) -> list[tuple[int, int]]:
    """Partition raw_body[0:len] into contiguous character slices without skipping any char."""
    n = len(raw_body)
    if n == 0:
        return []
    line_spans: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r'\n+', raw_body):
        end = m.end()
        if end > pos:
            line_spans.append((pos, end))
        pos = end
    if pos < n:
        line_spans.append((pos, n))

    segs: list[tuple[int, int]] = []
    for ls, le in line_spans:
        if le - ls <= max_seg_chars:
            segs.append((ls, le))
            continue
        sub = raw_body[ls:le]
        cur = 0
        for sm in _SENTENCE_SPLIT_RE.finditer(sub):
            if sm.end() - cur >= max_seg_chars // 2 and sm.end() > cur:
                segs.append((ls + cur, ls + sm.end()))
                cur = sm.end()
        while le - (ls + cur) > max_seg_chars:
            cut = min(le, ls + cur + max_seg_chars)
            ws = raw_body.rfind(' ', ls + cur + max_seg_chars // 2, cut)
            if ws > ls + cur:
                cut = ws + 1
            segs.append((ls + cur, cut))
            cur = cut - ls
        if ls + cur < le:
            segs.append((ls + cur, le))
    return segs


def _prefix_for_title(title: str | None) -> tuple[str, int, int, int, int]:
    title_clean = (title or '').strip()[:120]
    has_title = 1 if title_clean else 0
    title_start = len(_PREFIX_HEAD)
    title_end = title_start + len(title_clean)
    prefix = f'{_PREFIX_HEAD}{title_clean} [body] '
    return prefix, len(prefix), title_start, title_end, has_title


def _decode_window_encoding(
    ids: list[int],
    offsets: list[tuple[int, int]],
    *,
    win_s: int,
    win_e: int,
    prefix_len: int,
    title_start: int,
    title_end: int,
    has_title: int,
    body_len: int,
) -> tuple[dict, int]:
    is_title: list[int] = []
    is_body: list[int] = []
    raw_offsets: list[tuple[int, int]] = []
    max_body_re = win_s

    for ts, te in offsets:
        if te <= ts:
            is_title.append(0)
            is_body.append(0)
            raw_offsets.append((-1, -1))
            continue
        if has_title and ts < title_end and te > title_start and te <= prefix_len:
            is_title.append(1)
            is_body.append(0)
            raw_offsets.append((-1, -1))
        elif te > prefix_len:
            rs = min(body_len, win_s + max(0, ts - prefix_len))
            re_i = min(body_len, win_s + min(win_e - win_s, te - prefix_len))
            if re_i > rs:
                is_title.append(0)
                is_body.append(1)
                raw_offsets.append((rs, re_i))
                if re_i > max_body_re:
                    max_body_re = re_i
            else:
                is_title.append(0)
                is_body.append(0)
                raw_offsets.append((-1, -1))
        else:
            is_title.append(0)
            is_body.append(0)
            raw_offsets.append((-1, -1))

    win = {
        'ids': ids,
        'is_title': is_title,
        'is_body': is_body,
        'raw_offsets': raw_offsets,
        'win_s': win_s,
        'win_e': win_e,
        'covered_end': max_body_re,
        'length': len(ids),
    }
    return win, max_body_re


def _pack_candidate_slices(raw_body: str, prefix_tokens_est: int, *, max_windows: int, max_window_tokens: int) -> list[tuple[int, int]]:
    body_len = len(raw_body)
    if body_len == 0:
        return [(0, 0)]

    segs = _raw_segments(raw_body)
    budget = max(120, max_window_tokens - prefix_tokens_est - 28)
    raw_windows: list[tuple[int, int]] = []
    cur_s = segs[0][0]
    cur_e = segs[0][0]
    cur_toks = 0

    for ss, se in segs:
        seg_toks = _est_tokens(raw_body[ss:se])
        if cur_e > cur_s and cur_toks + seg_toks > budget:
            raw_windows.append((cur_s, cur_e))
            cur_s = ss
            cur_e = se
            cur_toks = seg_toks
        else:
            cur_e = se
            cur_toks += seg_toks
    if cur_e > cur_s:
        raw_windows.append((cur_s, cur_e))

    if len(raw_windows) <= max_windows:
        return raw_windows
    if max_windows <= 1:
        return raw_windows[:1]

    # Keep first max_windows - 1 windows and a final window from the tail qualification area
    head_wins = raw_windows[: max_windows - 1]
    min_tail_s = head_wins[-1][1]
    tail_wins: list[tuple[int, int]] = []
    # Walk backwards over segments so the final window fits clean trailing context up to body_len
    acc_toks = 0
    tail_s = body_len
    for ss, se in reversed(segs):
        if ss < min_tail_s:
            break
        st = _est_tokens(raw_body[ss:se])
        if tail_wins and acc_toks + st > budget:
            break
        tail_wins.append((ss, se))
        tail_s = ss
        acc_toks += st
    if tail_s < body_len:
        return head_wins + [(tail_s, body_len)]
    return head_wins + [raw_windows[-1]]


def _pack_single_exact(
    title: str | None,
    body: str | None,
    tokenizer,
    *,
    max_windows: int = MAX_WINDOWS_V7,
    max_window_tokens: int = MAX_WINDOW_TOKENS_V7,
) -> dict:
    raw_body = body or ''
    body_len = len(raw_body)
    prefix, prefix_len, title_start, title_end, has_title = _prefix_for_title(title)

    if body_len == 0:
        enc = tokenizer(prefix, truncation=True, max_length=max_window_tokens, return_offsets_mapping=True)
        win, _ = _decode_window_encoding(
            enc['input_ids'], enc['offset_mapping'],
            win_s=0, win_e=0, prefix_len=prefix_len,
            title_start=title_start, title_end=title_end, has_title=has_title, body_len=0,
        )
        return {'raw_title': (title or '').strip(), 'has_title': has_title, 'windows': [win]}

    segs = _raw_segments(raw_body)
    prefix_toks_est = max(6, len(prefix) // 3)
    budget = max(120, max_window_tokens - prefix_toks_est - 24)
    windows: list[dict] = []
    cur_pos = 0

    for w_idx in range(max_windows):
        if cur_pos >= body_len:
            break
        if w_idx == max_windows - 1 and body_len - cur_pos > 900:
            # Final window covers trailing qualifications cleanly rather than cutting off tail
            tail_toks = 0
            tail_s = body_len
            for ss, se in reversed(segs):
                if ss < cur_pos:
                    break
                st = _est_tokens(raw_body[ss:se])
                if tail_s < body_len and tail_toks + st > budget:
                    break
                tail_s = ss
                tail_toks += st
            if tail_s < body_len:
                cur_pos = tail_s

        # Build greedy slice starting at cur_pos bounded by estimated budget
        win_s = cur_pos
        win_e = win_s
        acc_toks = 0
        for ss, se in segs:
            if se <= win_s:
                continue
            s_clamped = max(win_s, ss)
            st = _est_tokens(raw_body[s_clamped:se])
            if win_e > win_s and acc_toks + st > budget:
                break
            win_e = se
            acc_toks += st
        if win_e <= win_s:
            win_e = min(body_len, win_s + 500)

        enc = tokenizer(
            prefix + raw_body[win_s:win_e],
            truncation=True,
            max_length=max_window_tokens,
            return_offsets_mapping=True,
        )
        win, covered_end = _decode_window_encoding(
            enc['input_ids'], enc['offset_mapping'],
            win_s=win_s, win_e=win_e, prefix_len=prefix_len,
            title_start=title_start, title_end=title_end, has_title=has_title, body_len=body_len,
        )
        windows.append(win)
        cur_pos = covered_end if covered_end > win_s else win_e

    return {'raw_title': (title or '').strip(), 'has_title': has_title, 'windows': windows}


def pack_raw_job_windows(
    title: str | None,
    body: str | None,
    tokenizer,
    *,
    max_windows: int = MAX_WINDOWS_V7,
    max_window_tokens: int = MAX_WINDOW_TOKENS_V7,
) -> dict:
    """Pack unmodified raw title + body into <= max_windows x max_window_tokens with exact raw_body offsets."""
    return _pack_single_exact(
        title, body, tokenizer,
        max_windows=max_windows,
        max_window_tokens=max_window_tokens,
    )


def pack_raw_jobs_batch(
    rows: list[dict],
    tokenizer,
    *,
    max_windows: int = MAX_WINDOWS_V7,
    max_window_tokens: int = MAX_WINDOW_TOKENS_V7,
    batch_size: int = 512,
) -> list[dict]:
    """Fast batched raw-window packer with exact sequential fallback on rare early-truncation rows."""
    job_meta = []
    flat_texts: list[str] = []
    flat_meta: list[tuple[int, int, int, int, int, int, int]] = []  # (row_idx, win_idx, win_s, win_e, prefix_len, title_start, title_end, has_title, body_len)

    for r_idx, r in enumerate(rows):
        title = r.get('title')
        raw_body = r.get('body') or ''
        body_len = len(raw_body)
        prefix, prefix_len, title_start, title_end, has_title = _prefix_for_title(title)
        slices = _pack_candidate_slices(
            raw_body, max(6, len(prefix) // 3),
            max_windows=max_windows, max_window_tokens=max_window_tokens,
        )
        job_meta.append((title, raw_body, has_title, len(slices)))
        for w_idx, (ws, we) in enumerate(slices):
            flat_texts.append(prefix + raw_body[ws:we])
            flat_meta.append((r_idx, w_idx, ws, we, prefix_len, title_start, title_end, has_title, body_len))

    packed_windows: list[list[dict | None]] = [[None] * m[3] for m in job_meta]
    needs_exact: set[int] = set()

    for off in range(0, len(flat_texts), batch_size):
        enc = tokenizer(
            flat_texts[off: off + batch_size],
            truncation=True,
            max_length=max_window_tokens,
            return_offsets_mapping=True,
        )
        for bi in range(len(enc['input_ids'])):
            r_idx, w_idx, ws, we, prefix_len, t_s, t_e, ht, b_len = flat_meta[off + bi]
            ids = enc['input_ids'][bi]
            offsets = enc['offset_mapping'][bi]
            win, covered_end = _decode_window_encoding(
                ids, offsets,
                win_s=ws, win_e=we, prefix_len=prefix_len,
                title_start=t_s, title_end=t_e, has_title=ht, body_len=b_len,
            )
            packed_windows[r_idx][w_idx] = win
            # If an intermediate window (not the last possible tail) hit max_window_tokens and stopped early,
            # re-pack that row sequentially so zero characters are skipped between windows.
            if len(ids) >= max_window_tokens and covered_end < we and w_idx < max_windows - 1 and job_meta[r_idx][3] > 1:
                needs_exact.add(r_idx)

    results: list[dict] = []
    for r_idx, (title, raw_body, ht, _) in enumerate(job_meta):
        if r_idx in needs_exact:
            results.append(
                _pack_single_exact(
                    title, raw_body, tokenizer,
                    max_windows=max_windows, max_window_tokens=max_window_tokens,
                )
            )
        else:
            wins = [w for w in packed_windows[r_idx] if w is not None]
            results.append({'raw_title': (title or '').strip(), 'has_title': ht, 'windows': wins})
    return results


def _build_char_zone_and_headers(raw_title: str | None, raw_body: str) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """Compute character-level 5-class silver zones + header prefix ranges + all clauses for training."""
    n = len(raw_body)
    char_zone = np.zeros(n, dtype=np.int8)  # 0 = NOISE by default
    header_ranges: list[tuple[int, int]] = []
    clause_ranges: list[tuple[int, int]] = []
    if n == 0:
        return char_zone, header_ranges, clause_ranges

    ext = _extract_job_clauses(raw_title, raw_body, max_body_chars=24000)
    for rs, re_i, _, _ in ext['chosen_duties']:
        char_zone[rs:re_i] = LZONE_DUTY
    for rs, re_i, asrt, _ in ext['chosen_reqs']:
        char_zone[rs:re_i] = LZONE_REQ_PREFERRED if asrt == 'preferred' else LZONE_REQ_REQUIRED

    for s_orig, e_orig in body_rules._skill_clauses(raw_body):
        span_txt = raw_body[s_orig:e_orig]
        sub_pos = 0
        sub_spans: list[tuple[int, int]] = []
        for m in _INLINE_BULLET_SPLIT_RE.finditer(span_txt):
            if m.start() > sub_pos:
                sub_spans.append((s_orig + sub_pos, s_orig + m.start()))
            sub_pos = m.end()
        if sub_pos < len(span_txt):
            sub_spans.append((s_orig + sub_pos, e_orig))

        for s_start, s_end in sub_spans:
            clause_ranges.append((s_start, s_end))
            raw = raw_body[s_start:s_end]
            header = body_rules.HEADER.match(raw)
            if header:
                header_ranges.append((s_start, s_start + header.end()))
            else:
                for rx in (_EXTRA_PREF_HEADER_RE, _EXTRA_REQ_HEADER_RE, _EXTRA_DUTY_HEADER_RE, _EXTRA_OTHER_HEADER_RE):
                    mh = rx.match(raw)
                    if mh:
                        header_ranges.append((s_start, s_start + mh.end()))
                        break
                else:
                    if body_rules._BRACKET_SUBHEADER_RE.fullmatch(raw):
                        header_ranges.append((s_start, s_end))

            # Sub-clause level negation detection (so valid skill before negated subclause is preserved)
            for p_s, p_e, _ in body_rules._split_subclauses(raw):
                sub_txt = raw[p_s:p_e]
                if body_rules.NEGATION.search(sub_txt) or _EXTRA_NEGATION_RE.search(sub_txt):
                    char_zone[s_start + p_s: s_start + p_e] = LZONE_NEGATED

    return char_zone, header_ranges, clause_ranges


def _overlaps_any(rs: int, re_i: int, ranges: list[tuple[int, int]]) -> int:
    for hs, he in ranges:
        if rs < he and re_i > hs:
            return 1
    return 0


def _token_zones_for_window(win: dict, char_zone: np.ndarray, header_ranges: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    z_labels: list[int] = []
    h_mask: list[int] = []
    n = len(char_zone)
    for is_b, (rs, re_i) in zip(win['is_body'], win['raw_offsets']):
        if not is_b or re_i <= rs or n == 0:
            z_labels.append(-100)
            h_mask.append(0)
            continue
        mid = min(n - 1, max(0, (rs + re_i - 1) // 2))
        z_labels.append(int(char_zone[mid]))
        h_mask.append(_overlaps_any(rs, re_i, header_ranges))
    return z_labels, h_mask


def build_silver_role_supervision(raw_title: str | None, raw_body: str, windows: list[dict]) -> list[dict]:
    """Attach 5-class token zone_labels and header_mask per window for role-training examples."""
    char_zone, header_ranges, _ = _build_char_zone_and_headers(raw_title, raw_body)
    out_wins: list[dict] = []
    for win in windows:
        z_labels, h_mask = _token_zones_for_window(win, char_zone, header_ranges)
        out_wins.append({
            **win,
            'zone_labels': z_labels,
            'header_mask': h_mask,
        })
    return out_wins


def _char_to_token_span(win: dict, rs: int, re_i: int, max_width: int) -> tuple[int, int] | None:
    toks = [
        ti for ti, (is_b, (ts, te)) in enumerate(zip(win['is_body'], win['raw_offsets']))
        if is_b and te > ts and ts < re_i and te > rs
    ]
    if not toks:
        return None
    s_tok, e_tok = toks[0], toks[-1]
    if (e_tok - s_tok) >= max_width:
        return None
    return s_tok, e_tok


def build_training_body_supervision(
    raw_title: str | None,
    raw_body: str,
    gold_skills: list[dict],
    windows: list[dict],
    lex_matcher,
    *,
    max_width: int = MAX_SPAN_WIDTH_V7,
    skill_cat_to_idx: dict[str, int] = SKILL_CAT_TO_IDX,
) -> list[dict]:
    """Build multi-window gold skill spans (keeping nested terms), zone_labels, header_mask, and PU-lexicon mask."""
    char_zone, header_ranges, clause_ranges = _build_char_zone_and_headers(raw_title, raw_body)
    n_body = len(raw_body)

    # Locate ALL occurrences of positive gold skills in raw_body, allowing nested skills
    gold_matches: list[tuple[int, int, int, int, str]] = []  # (rs, re, cat_idx, assert_idx, term_lower)
    ordered_gold = sorted(
        (s for s in (gold_skills or ()) if (s.get('term') or '').strip() and s.get('assertion') != 'negated'),
        key=lambda s: -len(s['term'].strip()),
    )

    seen_char_spans: set[tuple[int, int]] = set()
    for sp in ordered_gold:
        term = sp['term'].strip()
        cat_idx = skill_cat_to_idx.get(sp.get('skill_category') or 'other', skill_cat_to_idx['other'])
        gold_assert = sp.get('assertion') or 'mentioned'
        if gold_assert not in SKILL_ASSERT_TO_IDX:
            gold_assert = 'mentioned'
        assert_idx = SKILL_ASSERT_TO_IDX[gold_assert]

        is_ascii_word = term[0].isascii() and term[0].isalnum() and term[-1].isascii() and term[-1].isalnum()
        pat = (r'(?<![A-Za-z0-9+#_.-])' if is_ascii_word else '') + re.escape(term) + (r'(?![A-Za-z0-9+#_.-])' if is_ascii_word else '')
        for m in re.finditer(pat, raw_body, re.I):
            rs, re_i = m.start(), m.end()
            if (rs, re_i) in seen_char_spans or re_i <= rs:
                continue
            seg_z = char_zone[rs:re_i]
            if len(seg_z) > 0 and int((seg_z == LZONE_NEGATED).sum()) * 2 >= len(seg_z):
                continue
            # If condenser dropped a clause containing an actual gold skill, upgrade its clause zone from NOISE
            if len(seg_z) > 0 and int((seg_z == LZONE_NOISE).sum()) > 0:
                upgrade_z = LZONE_REQ_PREFERRED if gold_assert == 'preferred' else (LZONE_DUTY if gold_assert == 'mentioned' else LZONE_REQ_REQUIRED)
                for cs, ce in clause_ranges:
                    if rs < ce and re_i > cs:
                        sub_z = char_zone[cs:ce]
                        char_zone[cs:ce] = np.where(sub_z == LZONE_NOISE, upgrade_z, sub_z)
                        break
            seen_char_spans.add((rs, re_i))
            gold_matches.append((rs, re_i, cat_idx, assert_idx, term.lower()))

    # Find approved non-ambiguous lexicon occurrences once via _TermMatcher trie for PU masking
    lex_char_spans: list[tuple[int, int]] = []
    if lex_matcher is not None and n_body > 0:
        norm_txt, norm_offs = body_rules.normalized_offsets(raw_body)
        for m in lex_matcher.finditer(norm_txt):
            rs = norm_offs[m.start()]
            re_i = norm_offs[m.end() - 1] + 1
            if re_i > rs:
                lex_char_spans.append((rs, re_i))

    supervised_wins: list[dict] = []
    for win in windows:
        ws, we = win['win_s'], win['win_e']
        z_labels, h_mask = _token_zones_for_window(win, char_zone, header_ranges)

        spans = []
        pos_tok_pairs: set[tuple[int, int]] = set()
        for rs, re_i, cat_idx, asrt_idx, _ in gold_matches:
            if rs < ws or re_i > we:
                continue
            tok_sp = _char_to_token_span(win, rs, re_i, max_width)
            if tok_sp is None:
                continue
            ts, te = tok_sp
            if (ts, te) in pos_tok_pairs:
                continue
            pos_tok_pairs.add((ts, te))
            spans.append((ts, te, cat_idx, asrt_idx, rs, re_i))

        # PU ignore pairs (ts, width) for unlabeled approved lexicon matches inside valid zones (2, 3, 4)
        pu_ignores: list[tuple[int, int]] = []
        if lex_char_spans:
            for lrs, lre in lex_char_spans:
                if lrs < ws or lre > we:
                    continue
                tok_sp = _char_to_token_span(win, lrs, lre, max_width)
                if tok_sp is None:
                    continue
                ts, te = tok_sp
                if (ts, te) in pos_tok_pairs:
                    continue
                if z_labels[ts] in (LZONE_DUTY, LZONE_REQ_REQUIRED, LZONE_REQ_PREFERRED):
                    pu_ignores.append((ts, te - ts))

        supervised_wins.append({
            **win,
            'zone_labels': z_labels,
            'header_mask': h_mask,
            'spans': spans[:64],
            'pu_ignores': pu_ignores[:96],
        })

    return supervised_wins
