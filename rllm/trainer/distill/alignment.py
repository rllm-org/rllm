"""Utilities for aligning logprobs for cross-tokenizer distillation."""

from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase as PreTrainedTokenizer

logger = logging.getLogger(__name__)


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-to-unicode mapping for byte-level BPE tokenizers."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]

    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs, strict=False))


BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()
BYTE_DECODER: dict[str, int] = {v: k for k, v in BYTE_ENCODER.items()}


_BYTE_DECODER_GETITEM = BYTE_DECODER.__getitem__


def _token_str_to_bytes(token_str: str | None) -> bytes:
    """Convert token string to raw bytes."""
    if token_str is None:
        return b""
    try:
        return bytes(map(_BYTE_DECODER_GETITEM, token_str))
    except KeyError:
        return token_str.encode("utf-8", errors="replace")


def _build_byte_offsets_bytes(tokenizer: PreTrainedTokenizer, token_ids: list[int]) -> tuple[list[int], bytes]:
    """Build cumulative byte offsets and raw reconstructed UTF-8/byte stream."""
    if not token_ids:
        return [0], b""

    token_strs = tokenizer.convert_ids_to_tokens(token_ids)
    n = len(token_strs)
    offsets = [0] * (n + 1)
    all_bytes: list[bytes] = [b""] * n
    cache: dict[str, bytes] = {}
    cache_get = cache.get
    getitem = _BYTE_DECODER_GETITEM
    cumulative = 0

    for i, token_str in enumerate(token_strs):
        if token_str is None:
            token_bytes = b""
        else:
            token_bytes = cache_get(token_str)
            if token_bytes is None:
                try:
                    token_bytes = bytes(map(getitem, token_str))
                except KeyError:
                    token_bytes = token_str.encode("utf-8", errors="replace")
                cache[token_str] = token_bytes
        all_bytes[i] = token_bytes
        cumulative += len(token_bytes)
        offsets[i + 1] = cumulative

    return offsets, b"".join(all_bytes)


def build_byte_offsets(tokenizer: PreTrainedTokenizer, token_ids: list[int]) -> tuple[list[int], str]:
    """
    Build cumulative byte offsets and reconstructed text for token sequence.

    Returns (offsets, text) where:
    - offsets[i] is byte position where token i starts
    - text is the reconstructed text from token bytes (consistent with offsets)

    The reconstructed text is guaranteed to match the byte offsets.
    """
    offsets, reconstructed_bytes = _build_byte_offsets_bytes(tokenizer, token_ids)
    if not reconstructed_bytes:
        return offsets, ""
    return offsets, reconstructed_bytes.decode("utf-8", errors="replace")


def _find_content_byte_ranges_bytes(
    text_bytes: bytes,
    reasoning_str: str,
    content_str: str,
) -> dict[str, tuple[int, int]]:
    """Find byte ranges directly on UTF-8 bytes for reasoning and content regions."""
    regions: dict[str, tuple[int, int]] = {}

    if reasoning_str:
        reasoning_bytes = reasoning_str.encode("utf-8")
        idx = text_bytes.find(reasoning_bytes)
        if idx != -1:
            regions["reasoning"] = (idx, idx + len(reasoning_bytes))

    if content_str:
        content_bytes = content_str.encode("utf-8")
        search_start = regions.get("reasoning", (0, 0))[1]
        idx = text_bytes.find(content_bytes, search_start)
        if idx != -1:
            regions["content"] = (idx, idx + len(content_bytes))

    return regions


def find_content_byte_ranges(
    text: str,
    reasoning_str: str,
    content_str: str,
) -> dict[str, tuple[int, int]]:
    """
    Find byte ranges for reasoning and content regions.

    Returns dict mapping region name to (start_byte, end_byte).
    Only includes regions that were found.
    """
    return _find_content_byte_ranges_bytes(text.encode("utf-8"), reasoning_str, content_str)


def _find_tokens_in_range(
    offsets: list[int],
    range_start: int,
    range_end: int,
) -> tuple[int, int]:
    """Find token indices that overlap with [range_start, range_end)."""
    n_tokens = len(offsets) - 1
    if n_tokens == 0:
        return 0, 0

    first = bisect_right(offsets, range_start) - 1
    first = max(0, first)
    last = bisect_left(offsets, range_end)
    last = min(n_tokens, last)

    return first, last


def _tighten_token_range(offsets: list[int], range_start: int, range_end: int) -> tuple[int, int]:
    """Return [first, last) token indices strictly overlapping [range_start, range_end) with positive length."""
    first, last = _find_tokens_in_range(offsets, range_start, range_end)
    if first >= last or range_start >= range_end:
        return first, first
    while first < last and offsets[first + 1] <= range_start:
        first += 1
    while last > first and offsets[last - 1] >= range_end:
        last -= 1
    return first, last


def _compute_overlap_ranges(
    student_offsets: list[int],
    teacher_offsets: list[int],
    s_region: tuple[int, int],
    t_region: tuple[int, int],
    teacher_usage_count: list[int],
) -> tuple[int, int, dict[int, list[int]]]:
    """Compute sparse {s_idx: [t_idx, ...]} overlap mapping and update teacher_usage_count in place."""
    s_start, s_end = s_region
    t_start, t_end = t_region
    s_len = s_end - s_start
    t_len = t_end - t_start
    if s_len <= 0 or t_len <= 0:
        return 0, 0, {}

    s_first, s_last = _tighten_token_range(student_offsets, s_start, s_end)
    t_first, t_last = _tighten_token_range(teacher_offsets, t_start, t_end)
    if s_first >= s_last or t_first >= t_last:
        return s_first, s_first, {}

    s2t: dict[int, list[int]] = {}
    t_ptr = t_first

    for s_idx in range(s_first, s_last):
        s_tok_start = student_offsets[s_idx]
        s_tok_end = student_offsets[s_idx + 1]

        s_rel_start = s_tok_start - s_start
        if s_rel_start < 0:
            s_rel_start = 0
        s_rel_end = s_tok_end - s_start
        if s_rel_end > s_len:
            s_rel_end = s_len
        if s_rel_start >= s_rel_end:
            continue

        s_rel_start_abs = s_rel_start + t_start
        s_rel_end_abs = s_rel_end + t_start

        while t_ptr < t_last and teacher_offsets[t_ptr + 1] <= s_rel_start_abs:
            t_ptr += 1
        if t_ptr >= t_last:
            break
        if teacher_offsets[t_ptr] >= s_rel_end_abs:
            continue

        overlaps: list[int] = []
        ov_append = overlaps.append
        for t_idx in range(t_ptr, t_last):
            if teacher_offsets[t_idx] >= s_rel_end_abs:
                break
            ov_append(t_idx)
            teacher_usage_count[t_idx] += 1
        s2t[s_idx] = overlaps

    return s_first, s_last, s2t


def _compute_overlap_mapping(
    student_offsets: list[int],
    teacher_offsets: list[int],
    s_region: tuple[int, int],
    t_region: tuple[int, int],
) -> tuple[list[list[int]], list[int]]:
    """
    Map student tokens to overlapping teacher tokens using two-pointer sweep.

    Returns (student_to_teachers, teacher_usage_count) where student_to_teachers[i]
    is list of teacher token indices overlapping student token i.
    """
    n_student = len(student_offsets) - 1
    n_teacher = len(teacher_offsets) - 1

    student_to_teachers: list[list[int]] = [[] for _ in range(n_student)]
    teacher_usage_count = [0] * n_teacher

    _, _, sparse = _compute_overlap_ranges(student_offsets, teacher_offsets, s_region, t_region, teacher_usage_count)
    for s_idx, t_indices in sparse.items():
        student_to_teachers[s_idx] = t_indices

    return student_to_teachers, teacher_usage_count


def _merge_overlap_mappings(
    mappings: list[tuple[list[list[int]], list[int]]],
    n_student: int,
    n_teacher: int,
) -> tuple[list[list[int]], list[int]]:
    """Merge overlap mappings from multiple regions in O(total edges) time."""
    student_to_teachers: list[list[int]] = [[] for _ in range(n_student)]
    teacher_usage_count = [0] * n_teacher
    seen: set[int] = set()

    for m_idx, (s2t, _) in enumerate(mappings):
        if m_idx == 0:
            for s_idx, t_indices in enumerate(s2t):
                if t_indices:
                    student_to_teachers[s_idx] = list(t_indices)
                    for t_idx in t_indices:
                        teacher_usage_count[t_idx] += 1
        else:
            for s_idx, t_indices in enumerate(s2t):
                if not t_indices:
                    continue
                dst = student_to_teachers[s_idx]
                if not dst:
                    dst.extend(t_indices)
                    for t_idx in t_indices:
                        teacher_usage_count[t_idx] += 1
                else:
                    seen.clear()
                    seen.update(dst)
                    dst_append = dst.append
                    seen_add = seen.add
                    for t_idx in t_indices:
                        if t_idx not in seen:
                            seen_add(t_idx)
                            dst_append(t_idx)
                            teacher_usage_count[t_idx] += 1

    return student_to_teachers, teacher_usage_count


def _align_teacher_logprobs_with_mapping(
    student_ids: list[int],
    student_tokenizer: PreTrainedTokenizer,
    teacher_ids: list[int],
    teacher_tokenizer: PreTrainedTokenizer,
    teacher_logprobs: list[float],
    student_logprobs: list[float],
    reasoning_str: str,
    content_str: str,
) -> tuple[list[float], dict[int, list[int]], list[int]]:
    """Align teacher logprobs and return (aligned_logprobs, sparse_s2t, teacher_usage_count)."""
    if not reasoning_str and not content_str:
        raise ValueError("At least one of reasoning_str or content_str must be provided for alignment.")

    n_teacher = len(teacher_ids)

    # Build byte offsets directly on bytes to skip UTF-8 decode + re-encode round-trip
    student_offsets, student_bytes = _build_byte_offsets_bytes(student_tokenizer, student_ids)
    teacher_offsets, teacher_bytes = _build_byte_offsets_bytes(teacher_tokenizer, teacher_ids)

    student_regions = _find_content_byte_ranges_bytes(student_bytes, reasoning_str, content_str)
    teacher_regions = _find_content_byte_ranges_bytes(teacher_bytes, reasoning_str, content_str)

    if reasoning_str:
        if "reasoning" not in student_regions or "reasoning" not in teacher_regions:
            logger.warning(f"reasoning_str not found in decoded text. Zeroing out sample. reasoning_str[:50]={reasoning_str[:50]!r}")
            return list(student_logprobs), {}, [0] * n_teacher

    if content_str:
        if "content" not in student_regions or "content" not in teacher_regions:
            logger.warning(f"content_str not found in decoded text. Zeroing out sample. content_str[:50]={content_str[:50]!r}")
            return list(student_logprobs), {}, [0] * n_teacher

    teacher_usage_count = [0] * n_teacher
    region_maps: list[dict[int, list[int]]] = []
    for region_name in student_regions:
        if region_name not in teacher_regions:
            continue
        _, _, sparse = _compute_overlap_ranges(
            student_offsets,
            teacher_offsets,
            student_regions[region_name],
            teacher_regions[region_name],
            teacher_usage_count,
        )
        if sparse:
            region_maps.append(sparse)

    if not region_maps:
        return list(student_logprobs), {}, teacher_usage_count

    if len(region_maps) == 1:
        s2t_dict = region_maps[0]
        ordered_keys: list[int] | None = None
    else:
        s2t_dict = {}
        seen: set[int] = set()
        for sparse in region_maps:
            for s_idx, t_indices in sparse.items():
                existing = s2t_dict.get(s_idx)
                if existing is None:
                    s2t_dict[s_idx] = t_indices
                else:
                    seen.clear()
                    seen.update(existing)
                    ex_append = existing.append
                    seen_add = seen.add
                    for t_idx in t_indices:
                        if t_idx not in seen:
                            seen_add(t_idx)
                            ex_append(t_idx)
                            teacher_usage_count[t_idx] += 1
        ordered_keys = sorted(s2t_dict)

    n_tlp = len(teacher_logprobs)
    weighted = [lp / cnt if cnt else 0.0 for lp, cnt in zip(teacher_logprobs, teacher_usage_count, strict=False)]

    aligned_logprobs = list(student_logprobs)
    keys_iter = s2t_dict if ordered_keys is None else ordered_keys
    for i in keys_iter:
        teacher_indices = s2t_dict[i]

        # Teacher was truncated in the middle of a student token
        if teacher_indices[-1] >= n_tlp:
            break

        if len(teacher_indices) == 1:
            aligned_logprobs[i] = weighted[teacher_indices[0]]
        else:
            total = 0.0
            for j in teacher_indices:
                total += weighted[j]
            aligned_logprobs[i] = total

    return aligned_logprobs, s2t_dict, teacher_usage_count


def align_teacher_logprobs(
    student_ids: list[int],
    student_tokenizer: PreTrainedTokenizer,
    teacher_ids: list[int],
    teacher_tokenizer: PreTrainedTokenizer,
    teacher_logprobs: list[float],
    student_logprobs: list[float],
    reasoning_str: str,
    content_str: str,
) -> list[float]:
    """
    Align teacher logprobs to student tokens using byte-level alignment.

    Maps teacher logprobs to student tokens based on byte coverage in shared content
    regions. Returns aligned logprobs where content tokens get aggregated teacher
    logprobs and format tokens get 0.0. On failure, returns student_logprobs.

    Args:
        student_ids: Student token IDs
        student_tokenizer: Student tokenizer
        teacher_ids: Teacher token IDs
        teacher_tokenizer: Teacher tokenizer
        teacher_logprobs: Teacher logprobs per token
        student_logprobs: Student logprobs (fallback)
        reasoning_str: Reasoning content (may be empty)
        content_str: Answer content (may be empty)

    Returns:
        Aligned teacher logprobs for each student token.

    Raises:
        ValueError: If both reasoning_str and content_str are empty.
    """
    aligned, _, _ = _align_teacher_logprobs_with_mapping(
        student_ids,
        student_tokenizer,
        teacher_ids,
        teacher_tokenizer,
        teacher_logprobs,
        student_logprobs,
        reasoning_str,
        content_str,
    )
    return aligned


def visualize_alignment(
    student_ids: list[int],
    student_tokenizer: PreTrainedTokenizer,
    teacher_ids: list[int],
    teacher_tokenizer: PreTrainedTokenizer,
    teacher_logprobs: list[float],
    student_logprobs: list[float],
    reasoning_str: str,
    content_str: str,
    max_tokens: int = 100,
) -> None:
    """
    Visualize alignment between student and teacher tokens.

    Prints student and teacher tokens with their logprobs, plus summary statistics.
    """
    aligned, student_to_teachers, teacher_usage_count = _align_teacher_logprobs_with_mapping(
        student_ids,
        student_tokenizer,
        teacher_ids,
        teacher_tokenizer,
        teacher_logprobs,
        student_logprobs,
        reasoning_str,
        content_str,
    )

    student_decoded = [student_tokenizer.decode([tid], clean_up_tokenization_spaces=False) for tid in student_ids[:max_tokens]]
    teacher_decoded = [teacher_tokenizer.decode([tid], clean_up_tokenization_spaces=False) for tid in teacher_ids[:max_tokens]]

    def fmt(tok: str, lp: float) -> str:
        tok_display = repr(tok)[1:-1]
        return f"'{tok_display}' ({lp:.5f})"

    student_parts = []
    for tok, lp in zip(student_decoded, aligned[:max_tokens], strict=False):
        student_parts.append(fmt(tok, lp))

    teacher_parts = []
    for tok, lp in zip(teacher_decoded, teacher_logprobs[:max_tokens], strict=False):
        teacher_parts.append(fmt(tok, lp))

    print()
    print("student -> " + " ".join(student_parts))
    print()
    print("teacher -> " + " ".join(teacher_parts))
    print()

    n_student = len(student_ids)
    n_format = n_student - len(student_to_teachers)
    n_content = len(student_to_teachers)

    print(f"Summary: {n_student} student tokens, {len(teacher_ids)} teacher tokens")
    print(f"         {n_content} content tokens, {n_format} format tokens")

    aligned_sum = sum(lp for lp in aligned if lp != 0.0)
    teacher_content_sum = sum(lp for lp, usage in zip(teacher_logprobs, teacher_usage_count, strict=False) if usage > 0)

    n_perfect = 0
    for t_indices in student_to_teachers.values():
        if len(t_indices) == 1 and teacher_usage_count[t_indices[0]] == 1:
            n_perfect += 1

    perfect_pct = 100.0 * n_perfect / n_content if n_content > 0 else 0.0

    print(f"\nLogprob mass: teacher content={teacher_content_sum:.4f}, aligned sum={aligned_sum:.4f}, diff={abs(teacher_content_sum - aligned_sum):.6f}")
    print(f"Perfect 1:1 transfers: {n_perfect}/{n_content} ({perfect_pct:.1f}% of content tokens)")
