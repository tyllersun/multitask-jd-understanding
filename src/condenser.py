"""Deterministic high-signal job condenser with multi-chunk support & all-occurrence offset alignment.

Preserves verbatim body substrings so any extracted skill span maps back to an
exact ``body[start:end]`` slice (zero hallucination by construction), while
stripping company intros, EEO/fraud disclaimers, benefits, and generic filler.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from xdata_pipeline.cleaning import body_rules, role_classification


ZONE_PREFIX = 0
ZONE_TITLE = 1
ZONE_DUTIES = 2
ZONE_REQ = 3
_EXTRA_NEGATION_RE = re.compile(
    r'不須|無須|無需|不需|不必|毋須|免具備|非必備|非必要|not\s+required|no\s+prior\s+experience',
    re.I,
)
_PURE_BOILERPLATE_RE = re.compile(
    r'^(?:其他|完成|配合|協助|執行|處理)?(?:日常|其他)?(?:主管|上級|長官)?交辦(?:之)?(?:事項|任務|工作)[。！!.]*$|'
    r'^(?:協助|處理)?(?:其他)?(?:主管|上級|長官)?交辦(?:之)?(?:事項|任務|工作)[。！!.]*$|'
    r'^(?:協助|處理)?(?:團隊)?日常(?:行政)?事務[。！!.]*$|'
    r'^定期參加(?:例會|會議)[。！!.]*$|'
    r'^(?:other duties as assigned|handle daily tasks and support)[.!]*$',
    re.I,
)
_INLINE_BULLET_SPLIT_RE = re.compile(r'(?<=\s)-(?=\s+[A-Za-z\u4e00-\u9fff])')
_EXTRA_DUTY_HEADER_RE = re.compile(
    r'^\s*[【\[［#•*-]*\s*(?:key\s+(?:job\s+)?responsibilities|primary\s+responsibilities|essential\s+duties|'
    r'your\s+(?:role|responsibilities|tasks)|aufgaben|deine\s+aufgaben|主要職責|核心職責)'
    r'\s*(?:[:：]?\s*[】\]］]\s*[:：]?\s*|[:：]\s*|$)',
    re.I,
)
_EXTRA_REQ_HEADER_RE = re.compile(
    r'^\s*[【\[［#•*-]*\s*(?:(?:basic|minimum|required|essential)\s+qualifications|must\s+have(?:\s+soft)?\s+skills?|'
    r'desired\s+skills?|your\s+profile|what\s+we(?:\'re|\s+are)\s+looking\s+for|who\s+you\s+are|'
    r'education(?:\s*(?:&|and)\s*experience)?|dein\s+profil|qualifikationen|grundqualifikationen|'
    r'電腦專長|工作技能|語文條件|優勢項目|必備技能)\s*(?:[:：]?\s*[】\]］]\s*[:：]?\s*|[:：]\s*|$)',
    re.I,
)
_EXTRA_PREF_HEADER_RE = re.compile(
    r'^\s*[【\[［#•*-]*\s*(?:preferred\s+qualifications|preferred\s+skills?|bonus\s+points?|bevorzugte\s+qualifikationen|加分技能)'
    r'\s*(?:[:：]?\s*[】\]］]\s*[:：]?\s*|[:：]\s*|$)',
    re.I,
)
_EXTRA_OTHER_HEADER_RE = re.compile(
    r'^\s*[【\[［#•*-]*\s*(?:why\s+(?:choose|join)\s+us|about\s+the\s+company|about\s+[a-z0-9_-]{2,20}|'
    r'our\s+(?:culture|commitment|benefits)|equal\s+opportunity|über\s+uns|was\s+wir\s+bieten)'
    r'\s*(?:[:：]?\s*[】\]］]\s*[:：]?\s*|[:：]\s*|$)',
    re.I,
)
_CORP_PR_BOILERPLATE_RE = re.compile(
    r'make\s+everything\s+from\s+virtual\s+reality\s+experiences|'
    r'relentless\s+pursuit\s+of\s+innovation\s+for\s+customers|'
    r'committing\s+to\s+integrity,\s*sustainability,\s*and\s+giving\s+back',
    re.I,
)


@dataclass(frozen=True)
class SegmentMap:
    cond_start: int
    cond_end: int
    raw_start: int
    raw_end: int
    zone_id: int
    clause_assertion: str


def _cond_range_to_raw(segments: list[SegmentMap], c_start: int, c_end: int) -> tuple[int, int, str] | None:
    """Map condensed text span [c_start, c_end) back to raw body [b_start, b_end) if contained in one raw segment."""
    for seg in segments:
        if seg.raw_start < 0:
            continue
        if c_start >= seg.cond_start and c_end <= seg.cond_end:
            delta_s = c_start - seg.cond_start
            delta_e = c_end - seg.cond_start
            return seg.raw_start + delta_s, seg.raw_start + delta_e, seg.clause_assertion
    return None


def _extract_job_clauses(
    title: str | None,
    body: str | None,
    *,
    max_body_chars: int = 7200,
):
    raw_title = (title or '').strip()
    raw_body = body or ''

    seniority = 'unknown'
    clean_title = raw_title
    if raw_title:
        plan = role_classification.plan_from_clauses(raw_title, lambda: ())
        seniority = plan.seniority
        clean_title = plan.title or raw_title

    duties: list[tuple[int, int, str, int]] = []
    reqs: list[tuple[int, int, str, int]] = []
    unheaded: list[tuple[int, int, str, int]] = []

    section = None
    first_header_pos: int | None = None
    for s_start_orig, s_end_orig in body_rules._skill_clauses(raw_body):
        # Subdivide inline hyphenated bullets ("... - RTL design ... - Collaborate ...") while keeping raw offsets
        span_txt = raw_body[s_start_orig:s_end_orig]
        sub_spans = []
        sub_pos = 0
        for m in _INLINE_BULLET_SPLIT_RE.finditer(span_txt):
            if m.start() > sub_pos:
                sub_spans.append((s_start_orig + sub_pos, s_start_orig + m.start()))
            sub_pos = m.end()
        if sub_pos < len(span_txt):
            sub_spans.append((s_start_orig + sub_pos, s_end_orig))

        for s_start, s_end in sub_spans:
            raw = raw_body[s_start:s_end]
            header = body_rules.HEADER.match(raw)
            if header:
                name = header['name']
                if body_rules._PREFERRED_HEADER_RE.fullmatch(name):
                    section = 'preferred'
                elif body_rules._REQUIREMENT_HEADER_RE.fullmatch(name):
                    section = 'required'
                elif body_rules._SKILL_HEADER_RE.fullmatch(name):
                    section = 'skill'
                elif body_rules._DUTY_HEADER_RE.fullmatch(name):
                    section = 'duty'
                else:
                    section = 'other'
                    continue
                if first_header_pos is None:
                    first_header_pos = s_start
                s_start += header.end()
            else:
                extra_matched = None
                for rx, sec_name in (
                    (_EXTRA_PREF_HEADER_RE, 'preferred'),
                    (_EXTRA_REQ_HEADER_RE, 'required'),
                    (_EXTRA_DUTY_HEADER_RE, 'duty'),
                    (_EXTRA_OTHER_HEADER_RE, 'other'),
                ):
                    mh = rx.match(raw)
                    if mh:
                        extra_matched = (mh, sec_name)
                        break
                if extra_matched is not None:
                    mh, sec_name = extra_matched
                    section = sec_name
                    if sec_name == 'other':
                        continue
                    if first_header_pos is None:
                        first_header_pos = s_start
                    s_start += mh.end()
                elif body_rules._BRACKET_SUBHEADER_RE.fullmatch(raw):
                    section = None
                    continue
            if section == 'other':
                continue
            bullet = body_rules.BULLET.match(raw_body[s_start:s_end])
            if bullet:
                s_start += bullet.end()
            c_start, c_end = body_rules._trim(raw_body, s_start, s_end)
            if c_end <= c_start:
                continue
            clause = raw_body[c_start:c_end]
            if len(clause) < 2 or clause.isdigit():
                continue
            if body_rules.CONTACT.search(clause) or body_rules._EEO_DISCLAIMER_CLAUSE_RE.search(clause) or _CORP_PR_BOILERPLATE_RE.search(clause):
                continue
            if _PURE_BOILERPLATE_RE.fullmatch(clause):
                continue
            if body_rules.NEGATION.search(clause) or _EXTRA_NEGATION_RE.search(clause):
                continue
            inferred_assert = body_rules.assertion(
                clause,
                default='preferred' if section == 'preferred' else ('required' if section == 'required' else 'mentioned'),
            )
            if inferred_assert == 'negated':
                continue
            if section == 'duty':
                duties.append((c_start, c_end, inferred_assert, ZONE_DUTIES))
            elif section in ('required', 'preferred', 'skill'):
                reqs.append((c_start, c_end, inferred_assert, ZONE_REQ))
            else:
                unheaded.append((c_start, c_end, inferred_assert, ZONE_REQ))

    # Strip unheaded corporate intro prose before the first explicit Responsibilities/Qualifications header when duties exist
    if len(duties) >= 2 and first_header_pos is not None and first_header_pos >= 180:
        unheaded = [item for item in unheaded if item[0] >= first_header_pos]

    # Reserve >= 58% budget for Qualifications/Skills first so long JDs never truncate Requirements!
    req_pool = (reqs + unheaded) if (reqs and unheaded) else (reqs or unheaded)
    chosen_reqs: list[tuple[int, int, str, int]] = []
    used_r = 0
    req_budget = int(max_body_chars * 0.58) if duties else max_body_chars
    if not duties or sum(x[1] - x[0] for x in duties) < int(max_body_chars * 0.42):
        req_budget = max(req_budget, max_body_chars - sum(x[1] - x[0] + 3 for x in duties))
    for item in req_pool:
        ln = (item[1] - item[0]) + (3 if chosen_reqs else 0)
        if chosen_reqs and used_r + ln > req_budget:
            break
        chosen_reqs.append(item)
        used_r += ln

    chosen_duties: list[tuple[int, int, str, int]] = []
    used = 0
    duty_budget = max(0, max_body_chars - used_r)
    for item in duties:
        ln = (item[1] - item[0]) + (3 if chosen_duties else 0)
        if chosen_duties and used + ln > duty_budget:
            break
        chosen_duties.append(item)
        used += ln

    return {
        'raw_title': raw_title,
        'clean_title': clean_title,
        'seniority': seniority,
        'has_title': 1 if bool(raw_title) else 0,
        'chosen_duties': chosen_duties,
        'chosen_reqs': chosen_reqs,
    }


def _pack_chunk(
    raw_body: str,
    raw_title: str,
    clean_title: str,
    seniority: str,
    has_title: int,
    duties_slice: list[tuple[int, int, str, int]],
    reqs_slice: list[tuple[int, int, str, int]],
    *,
    title_max_chars: int = 120,
) -> dict:
    parts: list[str] = ['query: [title] ']
    pos = len(parts[0])
    segments: list[SegmentMap] = []

    title_piece = raw_title[:title_max_chars]
    if title_piece:
        parts.append(title_piece)
        segments.append(SegmentMap(pos, pos + len(title_piece), -1, -1, ZONE_TITLE, 'mentioned'))
        pos += len(title_piece)

    parts.append(' [duties] ')
    pos += 10
    for idx, (rs, re_idx, asrt, zone_id) in enumerate(duties_slice):
        if idx > 0:
            parts.append(' ; ')
            pos += 3
        piece = raw_body[rs:re_idx]
        parts.append(piece)
        segments.append(SegmentMap(pos, pos + len(piece), rs, re_idx, zone_id, asrt))
        pos += len(piece)

    parts.append(' [req] ')
    pos += 7
    for idx, (rs, re_idx, asrt, zone_id) in enumerate(reqs_slice):
        if idx > 0:
            parts.append(' ; ')
            pos += 3
        piece = raw_body[rs:re_idx]
        parts.append(piece)
        segments.append(SegmentMap(pos, pos + len(piece), rs, re_idx, zone_id, asrt))
        pos += len(piece)

    return {
        'condensed_text': ''.join(parts),
        'segments': segments,
        'raw_title': raw_title,
        'clean_title': clean_title,
        'seniority': seniority,
        'has_title': has_title,
    }


def condense_job(
    title: str | None,
    body: str | None,
    company_name: str | None = None,
    *,
    max_body_chars: int = 3200,
) -> dict:
    """Condense raw ``title`` and ``body`` into zone-tagged text + exact offset recovery maps."""
    ext = _extract_job_clauses(title, body, max_body_chars=max_body_chars)
    return _pack_chunk(
        body or '',
        ext['raw_title'],
        ext['clean_title'],
        ext['seniority'],
        ext['has_title'],
        ext['chosen_duties'],
        ext['chosen_reqs'],
    )


def extract_all_valid_body_segments(title: str | None, body: str | None) -> list[SegmentMap]:
    """Extract all valid non-intro/non-EEO body segments up to 12,000 chars for rule matching."""
    ext = _extract_job_clauses(title, body, max_body_chars=12000)
    return [
        SegmentMap(0, re_idx - rs, rs, re_idx, zone_id, asrt)
        for rs, re_idx, asrt, zone_id in (ext['chosen_duties'] + ext['chosen_reqs'])
    ]


def build_condensed_chunks(
    title: str | None,
    body: str | None,
    company_name: str | None = None,
    *,
    max_body_chars: int = 7200,
    chunk_char_limit: int = 520,
    max_chunks: int = 9,
) -> list[dict]:
    """Pack duties & req clauses into 1..max_chunks chunks so ~90%+ of skills stay inside 256-token window."""
    raw_body = body or ''
    ext = _extract_job_clauses(title, raw_body, max_body_chars=max_body_chars)
    all_items = ext['chosen_duties'] + ext['chosen_reqs']
    if not all_items:
        return [
            _pack_chunk(
                raw_body, ext['raw_title'], ext['clean_title'], ext['seniority'], ext['has_title'], [], []
            )
        ]

    chunks: list[dict] = []
    cur_d: list[tuple[int, int, str, int]] = []
    cur_r: list[tuple[int, int, str, int]] = []
    cur_chars = 0

    for item in all_items:
        ln = (item[1] - item[0]) + 3
        if (cur_d or cur_r) and cur_chars + ln > chunk_char_limit and len(chunks) + 1 < max_chunks:
            t_lim = 120 if not chunks else 48
            chunks.append(_pack_chunk(
                raw_body, ext['raw_title'], ext['clean_title'], ext['seniority'], ext['has_title'], cur_d, cur_r, title_max_chars=t_lim
            ))
            cur_d, cur_r, cur_chars = [], [], 0
        if item[3] == ZONE_DUTIES:
            cur_d.append(item)
        else:
            cur_r.append(item)
        cur_chars += ln

    if cur_d or cur_r or not chunks:
        t_lim = 120 if not chunks else 48
        chunks.append(_pack_chunk(
            raw_body, ext['raw_title'], ext['clean_title'], ext['seniority'], ext['has_title'], cur_d, cur_r, title_max_chars=t_lim
        ))
    return chunks


def char_zones_for_tokens(offsets: list[tuple[int, int]], segments: list[SegmentMap], *, has_title: int) -> list[int]:
    """Assign each token offset ``(ts, te)`` to zone 0 (special), 1 (title), 2 (duties), or 3 (req)."""
    zones: list[int] = []
    for ts, te in offsets:
        if te <= ts:
            zones.append(ZONE_PREFIX)
            continue
        mid = (ts + te) // 2
        z = ZONE_PREFIX
        for seg in segments:
            if seg.cond_start <= mid < seg.cond_end:
                z = ZONE_REQ if seg.zone_id == ZONE_TITLE and not has_title else seg.zone_id
                break
        zones.append(z)
    return zones


def align_body_skills_to_condensed(
    raw_body: str,
    skills: list[dict],
    segments: list[SegmentMap],
) -> list[dict]:
    """Locate ALL non-overlapping occurrences of every gold skill inside condensed body segments."""
    body_segs = [s for s in segments if s.raw_start >= 0]
    aligned: list[dict] = []
    occupied: list[tuple[int, int]] = []

    # Longest skills first so compound terms ('OpenAI API', 'Google Cloud') take priority over shorter subterms
    ordered_skills = sorted(
        (s for s in skills if (s.get('term') or '').strip() and s.get('assertion') != 'negated'),
        key=lambda s: -len(s['term'].strip()),
    )

    for skill in ordered_skills:
        term = skill['term'].strip()
        cat = skill.get('skill_category') or 'other'
        gold_assert = skill.get('assertion') or 'mentioned'
        if gold_assert not in ('required', 'preferred', 'mentioned'):
            gold_assert = 'mentioned'

        is_ascii_word = term[0].isascii() and term[0].isalnum() and term[-1].isascii() and term[-1].isalnum()
        pat = (r'(?<![A-Za-z0-9+#_.-])' if is_ascii_word else '') + re.escape(term) + (r'(?![A-Za-z0-9+#_.-])' if is_ascii_word else '')
        term_re = re.compile(pat, re.I)

        for seg in body_segs:
            slice_txt = raw_body[seg.raw_start:seg.raw_end]
            for m in term_re.finditer(slice_txt):
                cs = seg.cond_start + m.start()
                ce = seg.cond_start + m.end()
                if any(not (ce <= os_i or cs >= oe_i) for os_i, oe_i in occupied):
                    continue
                occupied.append((cs, ce))
                span_assert = seg.clause_assertion if seg.clause_assertion in ('required', 'preferred') else gold_assert
                aligned.append({
                    'cond_start': cs,
                    'cond_end': ce,
                    'skill_category': cat,
                    'assertion': span_assert,
                    'clause_assertion': seg.clause_assertion,
                    'term': raw_body[seg.raw_start + m.start():seg.raw_start + m.end()],
                })
    return aligned


def map_condensed_span_to_raw(segments: list[SegmentMap], c_start: int, c_end: int) -> tuple[int, int, str] | None:
    return _cond_range_to_raw(segments, c_start, c_end)
