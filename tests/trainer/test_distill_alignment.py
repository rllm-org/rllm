"""Equivalence, edge-case, and conservation tests for cross-tokenizer logprob alignment."""

from __future__ import annotations

import random

import pytest

from rllm.trainer.distill.alignment import (
    BYTE_DECODER,
    BYTE_ENCODER,
    _compute_overlap_mapping,
    _merge_overlap_mappings,
    _token_str_to_bytes,
    align_teacher_logprobs,
    build_byte_offsets,
    find_content_byte_ranges,
    visualize_alignment,
)


class _MockTokenizer:
    def __init__(self, vocab: list[str | None]) -> None:
        self.vocab = vocab

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str | None]:
        return [self.vocab[i] for i in ids]

    def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False) -> str:
        del clean_up_tokenization_spaces
        return "".join(self.vocab[i] or "" for i in ids)


def _to_bpe(text: str) -> str:
    return "".join(BYTE_ENCODER[b] for b in text.encode("utf-8"))


def _reference_merge(
    mappings: list[tuple[list[list[int]], list[int]]],
    n_student: int,
    n_teacher: int,
) -> tuple[list[list[int]], list[int]]:
    student_to_teachers: list[list[int]] = [[] for _ in range(n_student)]
    teacher_usage_count = [0] * n_teacher
    for s2t, _ in mappings:
        for s_idx, t_indices in enumerate(s2t):
            for t_idx in t_indices:
                if t_idx not in student_to_teachers[s_idx]:
                    student_to_teachers[s_idx].append(t_idx)
                    teacher_usage_count[t_idx] += 1
    return student_to_teachers, teacher_usage_count


def _reference_align(
    student_ids: list[int],
    student_tokenizer,
    teacher_ids: list[int],
    teacher_tokenizer,
    teacher_logprobs: list[float],
    student_logprobs: list[float],
    reasoning_str: str,
    content_str: str,
) -> list[float]:
    student_offsets, student_text = build_byte_offsets(student_tokenizer, student_ids)
    teacher_offsets, teacher_text = build_byte_offsets(teacher_tokenizer, teacher_ids)
    student_regions = find_content_byte_ranges(student_text, reasoning_str, content_str)
    teacher_regions = find_content_byte_ranges(teacher_text, reasoning_str, content_str)
    if reasoning_str and ("reasoning" not in student_regions or "reasoning" not in teacher_regions):
        return list(student_logprobs)
    if content_str and ("content" not in student_regions or "content" not in teacher_regions):
        return list(student_logprobs)

    mappings = []
    for region_name in student_regions:
        if region_name not in teacher_regions:
            continue
        mappings.append(
            _compute_overlap_mapping(
                student_offsets,
                teacher_offsets,
                student_regions[region_name],
                teacher_regions[region_name],
            )
        )
    s2t, t_usage = _reference_merge(mappings, len(student_ids), len(teacher_ids))
    aligned: list[float] = []
    for i in range(len(student_ids)):
        t_indices = s2t[i]
        if not t_indices:
            aligned.append(student_logprobs[i])
            continue
        if t_indices[-1] >= len(teacher_logprobs):
            aligned.extend(student_logprobs[i:])
            break
        total = 0.0
        for j in t_indices:
            total += teacher_logprobs[j] / t_usage[j]
        aligned.append(total)
    return aligned


def test_token_str_to_bytes_ascii_bpe_unicode_and_none() -> None:
    assert _token_str_to_bytes(None) == b""
    assert _token_str_to_bytes("") == b""
    assert _token_str_to_bytes(_to_bpe("hello world\n")) == b"hello world\n"
    assert _token_str_to_bytes(_to_bpe("中文🚀")) == "中文🚀".encode()
    # Non-BPE characters fall back to UTF-8 replacement encoding
    assert _token_str_to_bytes("▁hello") == "▁hello".encode()
    assert _token_str_to_bytes("plain text") == b"plain text"
    assert _token_str_to_bytes("\x80\xad") == "\x80\xad".encode()

    # Exhaustive check over Latin-1 + control characters
    for cp in range(0x200):
        ch = chr(cp)
        expected = bytes([BYTE_DECODER[ch]]) if ch in BYTE_DECODER else ch.encode("utf-8", errors="replace")
        assert _token_str_to_bytes(ch) == expected


def test_empty_regions_raises_value_error() -> None:
    tok = _MockTokenizer([_to_bpe("a")])
    with pytest.raises(ValueError, match="At least one"):
        align_teacher_logprobs([0], tok, [0], tok, [-0.5], [-1.0], "", "")


def test_empty_token_sequences_and_missing_regions() -> None:
    tok = _MockTokenizer([_to_bpe("alpha ")])
    assert build_byte_offsets(tok, []) == ([0], "")
    assert align_teacher_logprobs([], tok, [], tok, [], [], "alpha ", "") == []
    assert align_teacher_logprobs([0], tok, [0], tok, [-0.5], [-1.2], "missing", "") == [-1.2]


def test_randomized_cross_tokenizer_equivalence() -> None:
    rng = random.Random(2027)
    words = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "theta",
        "lambda",
        "中文",
        "🚀",
        "café",
    ]
    s_vocab: list[str | None] = [_to_bpe(w + " ") for w in words] + [_to_bpe(w[:2]) for w in words] + [_to_bpe(w[2:] + " ") for w in words] + ["▁sp_tok ", None, ""]
    t_vocab: list[str | None] = (
        [_to_bpe(w + " " + words[(i + 1) % len(words)] + " ") for i, w in enumerate(words)]
        + [_to_bpe(w + " ") for w in words]
        + [_to_bpe(" " + w[:3]) for w in words]
        + [_to_bpe(w[3:] + " ") for w in words]
        + ["▁other ", None]
    )
    s_tok = _MockTokenizer(s_vocab)
    t_tok = _MockTokenizer(t_vocab)

    for case in range(150):
        # Build student sequence with clean reasoning and content regions, plus random interior tokens
        mid_body_s = [rng.randrange(len(s_vocab) - 3) for _ in range(rng.randint(1, 40))]
        tail_body_s = [rng.randrange(len(s_vocab) - 3) for _ in range(rng.randint(1, 40))]
        mid_body_t = [len(words) + rng.randrange(len(words)) for _ in range(rng.randint(1, 40))]
        tail_body_t = [len(words) + rng.randrange(len(words)) for _ in range(rng.randint(1, 40))]

        # Both regions active (including shared boundary tokens when reasoning/content are adjacent)
        if case % 3 == 0:
            s_ids = [0, 1] + mid_body_s + [2, 3] + tail_body_s
            t_ids = [len(words), len(words) + 1] + mid_body_t + [len(words) + 2, len(words) + 3] + tail_body_t
            r_str, c_str = "alpha beta ", "gamma delta "
        elif case % 3 == 1:
            # Reasoning only
            s_ids = [0] + mid_body_s
            t_ids = [len(words)] + mid_body_t
            r_str, c_str = "alpha ", ""
        else:
            # Content only
            s_ids = [2] + tail_body_s
            t_ids = [len(words) + 2] + tail_body_t
            r_str, c_str = "", "gamma "

        s_lp = [rng.uniform(-5.0, -0.01) for _ in range(len(s_ids))]
        truncate = rng.randint(0, 5) if case % 5 == 0 else 0
        t_len = max(0, len(t_ids) - truncate)
        t_lp = [rng.uniform(-5.0, -0.01) for _ in range(t_len)]

        got = align_teacher_logprobs(s_ids, s_tok, t_ids, t_tok, t_lp, s_lp, r_str, c_str)
        expected = _reference_align(s_ids, s_tok, t_ids, t_tok, t_lp, s_lp, r_str, c_str)
        assert got == expected, f"Mismatch on randomized case {case}"


def test_merge_overlap_mappings_disjoint_and_dense_overlap() -> None:
    # Empty mappings
    s2t, counts = _merge_overlap_mappings([], 3, 4)
    assert s2t == [[], [], []]
    assert counts == [0, 0, 0, 0]

    # Disjoint regions
    m1 = ([[0, 1], [], []], [1, 1, 0, 0])
    m2 = ([[], [2], [3]], [0, 0, 1, 1])
    assert _merge_overlap_mappings([m1, m2], 3, 4) == _reference_merge([m1, m2], 3, 4)

    # Overlapping regions with duplicates and preserving insertion order
    m3 = ([[0, 1, 2], [1]], [1, 2, 1])
    m4 = ([[1, 2, 3], [1, 0]], [1, 2, 1, 1])
    got_s2t, got_cnt = _merge_overlap_mappings([m3, m4], 2, 4)
    ref_s2t, ref_cnt = _reference_merge([m3, m4], 2, 4)
    assert got_s2t == ref_s2t == [[0, 1, 2, 3], [1, 0]]
    assert got_cnt == ref_cnt == [2, 2, 1, 1]

    # Dense 100%-overlapping regions
    dense_s2t = [[j for j in range(200)] for _ in range(40)]
    dense_cnt = [40] * 200
    got_s2t, got_cnt = _merge_overlap_mappings([(dense_s2t, dense_cnt), (dense_s2t, dense_cnt)], 40, 200)
    ref_s2t, ref_cnt = _reference_merge([(dense_s2t, dense_cnt), (dense_s2t, dense_cnt)], 40, 200)
    assert got_s2t == dense_s2t == ref_s2t
    assert got_cnt == ref_cnt == [40] * 200


def test_visualize_alignment_smoke_and_summary(capsys: pytest.CaptureFixture[str]) -> None:
    vocab = [_to_bpe("alpha "), _to_bpe("beta ")]
    tok = _MockTokenizer(vocab)
    visualize_alignment(
        student_ids=[0, 1],
        student_tokenizer=tok,
        teacher_ids=[0, 1],
        teacher_tokenizer=tok,
        teacher_logprobs=[-0.4, -0.6],
        student_logprobs=[-1.0, -1.0],
        reasoning_str="alpha ",
        content_str="beta ",
    )
    out = capsys.readouterr().out
    assert "Summary: 2 student tokens, 2 teacher tokens" in out
    assert "2 content tokens, 0 format tokens" in out
    assert "Perfect 1:1 transfers: 2/2 (100.0% of content tokens)" in out
    assert "diff=0.000000" in out
