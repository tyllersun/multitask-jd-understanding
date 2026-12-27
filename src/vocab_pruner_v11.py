"""XData V11 Vocabulary & Embedding Pruner (`250K -> ~50K`, Optimization #5b).

Shrinks XLM-RoBERTa / multilingual-e5 `250,002`-token SentencePiece/Unigram vocabularies
and `[250002, D]` `word_embeddings` down to active domain subwords (`~50K`) across
TW/ZH/EN/JA/VI/ID job descriptions (~183 MB -> ~37 MB FP32, ~9 MB INT8), while
preserving special tokens, `pad_token_id=1`, `unk_id=3`, character fallback coverage,
and round-trip HuggingFace `tokenizers.Tokenizer` compatibility.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer
import torch

_CHAR_COVERAGE_SCRIPTS = (
    # ASCII printable + CJK Unified + Bopomofo/Punct + Hiragana/Katakana + Vietnamese/Latin-ext + Thai
    lambda cp: 0x20 <= cp <= 0x7E,
    lambda cp: 0x4E00 <= cp <= 0x9FFF,
    lambda cp: 0x3000 <= cp <= 0x30FF,
    lambda cp: 0x00C0 <= cp <= 0x024F,
    lambda cp: 0x1E00 <= cp <= 0x1EFF,
    lambda cp: 0x0E00 <= cp <= 0x0E7F,
)


def _is_essential_fallback_piece(piece: str) -> bool:
    """Keep single-char & space-prefixed single-char pieces in core scripts to avoid `<unk>`."""
    if piece == '\u2581':
        return True
    stripped = piece.lstrip('\u2581')
    if len(stripped) != 1:
        return False
    cp = ord(stripped)
    return any(pred(cp) for pred in _CHAR_COVERAGE_SCRIPTS)


def _is_target_multilingual_piece(piece: str) -> bool:
    """Prefer CJK/ASCII/EN/JA/VI/ID subwords over unrelated scripts when backfilling."""
    stripped = piece.lstrip('\u2581')
    if not stripped:
        return False
    for ch in stripped:
        cp = ord(ch)
        if any(pred(cp) for pred in _CHAR_COVERAGE_SCRIPTS):
            return True
    return False


def _collect_token_frequencies(
    tokenizer: Tokenizer,
    corpus_texts: Iterable[str],
    *,
    batch_size: int = 512,
    max_texts: int = 100_000,
) -> Counter[int]:
    counts: Counter[int] = Counter()
    batch: list[str] = []
    seen = 0
    for txt in corpus_texts:
        if seen >= max_texts:
            break
        if not txt:
            continue
        batch.append(txt)
        seen += 1
        if len(batch) >= batch_size:
            for enc in tokenizer.encode_batch(batch):
                counts.update(enc.ids)
            batch.clear()
    if batch:
        for enc in tokenizer.encode_batch(batch):
            counts.update(enc.ids)
    return counts


def prune_tokenizer_json(
    tokenizer_json_path: str | Path,
    corpus_texts: Iterable[str],
    out_tokenizer_json_path: str | Path,
    *,
    target_vocab_size: int = 50_000,
    max_texts: int = 100_000,
    remap_out_path: str | Path | None = None,
) -> dict:
    """Prune a Unigram or WordLevel `tokenizer.json` to active corpus subwords & core fallback chars."""
    tok_path = Path(tokenizer_json_path)
    out_path = Path(out_tokenizer_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = json.loads(tok_path.read_text(encoding='utf-8'))
    model_cfg = raw.get('model') or {}
    model_type = model_cfg.get('type', 'Unigram')
    tok = Tokenizer.from_file(str(tok_path))
    freqs = _collect_token_frequencies(tok, corpus_texts, max_texts=max_texts)

    # Identify mandatory special token IDs in original index order
    added_tokens = raw.get('added_tokens') or []
    special_ids = {int(at['id']) for at in added_tokens}
    if model_cfg.get('unk_id') is not None:
        special_ids.add(int(model_cfg['unk_id']))

    if model_type == 'Unigram':
        orig_vocab: list[list] = model_cfg['vocab']
        orig_size = len(orig_vocab)
        target_v = min(int(target_vocab_size), orig_size)

        # Keep first 4 canonical IDs (<s>, <pad>, </s>, <unk>) + any other added_tokens first
        mandatory = sorted(i for i in special_ids if 0 <= i < orig_size)
        kept_set = set(mandatory)

        # Keep active corpus tokens ranked by frequency, then essential single-char fallbacks
        corpus_ranked = [tid for tid, _ in freqs.most_common() if 0 <= tid < orig_size and tid not in kept_set]
        fallback_ranked = [
            tid for tid, entry in enumerate(orig_vocab)
            if tid not in kept_set and _is_essential_fallback_piece(str(entry[0]))
        ]
        backfill_ranked = [
            tid for tid, entry in enumerate(orig_vocab)
            if tid not in kept_set and _is_target_multilingual_piece(str(entry[0]))
        ]

        # Prioritize: mandatory -> top corpus frequent (leaving room for core fallbacks) -> single-char fallbacks -> rest corpus -> backfill
        selected: list[int] = list(mandatory)
        fallback_reserve = min(len(fallback_ranked), max(0, (target_v - len(mandatory)) // 4))
        corpus_first_cap = max(0, target_v - len(mandatory) - fallback_reserve)
        for tid in corpus_ranked:
            if len(selected) >= len(mandatory) + corpus_first_cap:
                break
            if tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)
        for tid in fallback_ranked:
            if len(selected) >= target_v:
                break
            if tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)
        for tid in corpus_ranked:
            if len(selected) >= target_v:
                break
            if tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)
        for tid in backfill_ranked:
            if len(selected) >= target_v:
                break
            if tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)
        for tid in range(orig_size):
            if len(selected) >= target_v:
                break
            if tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)

        # Preserve original ID ordering for special prefix (0,1,2,3) then remaining IDs
        new_to_old = sorted(selected[:target_v])
        old_to_new = [-1] * orig_size
        for new_i, old_i in enumerate(new_to_old):
            old_to_new[old_i] = new_i

        pruned_raw = copy.deepcopy(raw)
        pruned_raw['model']['vocab'] = [orig_vocab[old_i] for old_i in new_to_old]
        if model_cfg.get('unk_id') is not None:
            pruned_raw['model']['unk_id'] = old_to_new[int(model_cfg['unk_id'])]
        for at in pruned_raw.get('added_tokens') or []:
            old_id = int(at['id'])
            if 0 <= old_id < orig_size and old_to_new[old_id] >= 0:
                at['id'] = old_to_new[old_id]
        post_proc = pruned_raw.get('post_processor')
        if isinstance(post_proc, dict) and isinstance(post_proc.get('special_tokens'), dict):
            for st_info in post_proc['special_tokens'].values():
                if 'ids' in st_info:
                    st_info['ids'] = [old_to_new[int(oid)] for oid in st_info['ids'] if 0 <= int(oid) < orig_size and old_to_new[int(oid)] >= 0]

    elif model_type == 'WordLevel':
        orig_map: dict[str, int] = dict(model_cfg['vocab'])
        orig_size = max(orig_map.values(), default=-1) + 1
        id_to_tok = {v: k for k, v in orig_map.items()}
        unk_tok = model_cfg.get('unk_token', '<unk>')
        if unk_tok in orig_map:
            special_ids.add(int(orig_map[unk_tok]))
        target_v = min(int(target_vocab_size), orig_size)
        kept_set = {i for i in special_ids if i in id_to_tok}
        selected = sorted(kept_set)
        for tid, _ in freqs.most_common():
            if len(selected) >= target_v:
                break
            if tid in id_to_tok and tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)
        for tid in sorted(id_to_tok):
            if len(selected) >= target_v:
                break
            if tid not in kept_set:
                kept_set.add(tid)
                selected.append(tid)
        new_to_old = sorted(selected[:target_v])
        old_to_new = [-1] * orig_size
        new_map: dict[str, int] = {}
        for new_i, old_i in enumerate(new_to_old):
            old_to_new[old_i] = new_i
            new_map[id_to_tok[old_i]] = new_i
        pruned_raw = copy.deepcopy(raw)
        pruned_raw['model']['vocab'] = new_map
        for at in pruned_raw.get('added_tokens') or []:
            old_id = int(at['id'])
            if 0 <= old_id < orig_size and old_to_new[old_id] >= 0:
                at['id'] = old_to_new[old_id]
    else:
        raise ValueError(f'Unsupported tokenizer model type for V11 pruning: {model_type}')

    out_path.write_text(json.dumps(pruned_raw, ensure_ascii=False), encoding='utf-8')
    stats = {
        'model_type': model_type,
        'orig_vocab_size': orig_size,
        'new_vocab_size': len(new_to_old),
        'reduction_ratio': float(1.0 - len(new_to_old) / max(1, orig_size)),
        'corpus_unique_tokens': len(freqs),
        'out_tokenizer_json': str(out_path),
    }
    if remap_out_path is not None:
        r_path = Path(remap_out_path)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        r_path.write_text(
            json.dumps({'stats': stats, 'new_to_old_id': new_to_old, 'old_to_new_id': old_to_new}),
            encoding='utf-8',
        )
    return {**stats, 'new_to_old_id': new_to_old, 'old_to_new_id': old_to_new}


def prune_embedding_weight(weight: torch.Tensor, new_to_old_id: list[int]) -> torch.Tensor:
    """Gather `[new_V, D]` embedding weights matching a pruned V11 vocabulary."""
    idx = torch.tensor(new_to_old_id, dtype=torch.long, device=weight.device)
    return weight.index_select(0, idx).clone()


def verify_pruned_tokenizer_roundtrip(pruned_tok_path: str | Path, sample_texts: Iterable[str]) -> dict:
    """Verify pruned `tokenizer.json` loads cleanly and measure UNK token rate on sample texts."""
    tok = Tokenizer.from_file(str(pruned_tok_path))
    vocab = tok.get_vocab()
    unk_id = vocab.get('<unk>', vocab.get('[UNK]', 3))
    total_toks = 0
    unk_toks = 0
    samples = 0
    for txt in sample_texts:
        if not txt:
            continue
        enc = tok.encode(txt)
        total_toks += len(enc.ids)
        unk_toks += sum(1 for i in enc.ids if i == unk_id)
        samples += 1
    return {
        'vocab_size': tok.get_vocab_size(),
        'samples_checked': samples,
        'total_tokens': total_toks,
        'unk_tokens': unk_toks,
        'unk_rate': float(unk_toks / max(1, total_toks)),
    }


def _iter_jsonl_texts(jsonl_path: Path, limit: int) -> Iterable[str]:
    count = 0
    with jsonl_path.open('r', encoding='utf-8') as f:
        for line in f:
            if count >= limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            title = row.get('title') or ''
            body = row.get('body') or ''
            co = row.get('company_name') or ''
            ind = row.get('industry_raw') or ''
            yield f'query: [title] {title} [body] {body}\n{co} {ind}'
            count += 1


def main() -> None:
    ap = argparse.ArgumentParser(description='Prune 250K multilingual-e5 tokenizer.json to ~50K active V11 vocab.')
    ap.add_argument('--tokenizer-json', type=Path, required=True)
    ap.add_argument('--corpus-jsonl', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--target-vocab-size', type=int, default=50_000)
    ap.add_argument('--max-texts', type=int, default=80_000)
    args = ap.parse_args()

    out_tok = args.out_dir / 'tokenizer.json'
    out_remap = args.out_dir / 'vocab_remap.json'
    res = prune_tokenizer_json(
        args.tokenizer_json,
        _iter_jsonl_texts(args.corpus_jsonl, args.max_texts),
        out_tok,
        target_vocab_size=args.target_vocab_size,
        max_texts=args.max_texts,
        remap_out_path=out_remap,
    )
    sample_texts = list(_iter_jsonl_texts(args.corpus_jsonl, 1000))
    check = verify_pruned_tokenizer_roundtrip(out_tok, sample_texts)
    summary = {k: v for k, v in res.items() if k not in ('new_to_old_id', 'old_to_new_id')}
    summary['roundtrip'] = check
    print(json.dumps(summary, indent=2, ensure_ascii=False))


__all__ = [
    'prune_embedding_weight',
    'prune_tokenizer_json',
    'verify_pruned_tokenizer_roundtrip',
]

if __name__ == '__main__':
    main()
