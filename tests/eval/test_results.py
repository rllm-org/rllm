"""pass@k aggregation in EvalResult (--attempts N)."""

import math

from rllm.eval.results import EvalItem, EvalResult, _pass_at_k


def _items_for(per_task: list[list[bool]]) -> list[EvalItem]:
    """One EvalItem per attempt; per_task[i][j] = attempt j of task i passed."""
    return [EvalItem(idx=i, attempt=j, reward=float(ok), is_correct=ok) for i, attempts in enumerate(per_task) for j, ok in enumerate(attempts)]


def test_pass_at_k_unbiased_estimator():
    assert _pass_at_k([(2, 0)], 2) == 0.0
    assert _pass_at_k([(2, 2)], 1) == 1.0
    assert _pass_at_k([(2, 1)], 1) == 0.5  # 1 - C(1,1)/C(2,1)
    assert _pass_at_k([(2, 1)], 2) == 1.0  # any size-2 subset contains the success
    assert math.isclose(_pass_at_k([(4, 1)], 2), 0.5)  # 1 - C(3,2)/C(4,2)


def test_from_items_groups_attempts_by_task_idx():
    result = EvalResult.from_items("d", "m", "a", _items_for([[True, False], [False, False], [True, True]]), attempts=2)
    assert math.isclose(result.pass_at[1], 0.5)  # (0.5 + 0 + 1) / 3
    assert math.isclose(result.pass_at[2], 2 / 3)  # (1 + 0 + 1) / 3
    assert math.isclose(result.score, 0.5)  # 3/6 rollouts; equals unbiased pass@1 at equal n


def test_single_attempt_keeps_legacy_shape():
    result = EvalResult.from_items("d", "m", "a", _items_for([[True], [False]]))
    assert result.attempts == 1 and result.pass_at == {}


def test_save_load_round_trips_pass_at(tmp_path):
    result = EvalResult.from_items("d", "m", "a", _items_for([[True, False]]), attempts=2)
    loaded = EvalResult.load(result.save(str(tmp_path / "r.json")))
    assert loaded.attempts == 2 and loaded.pass_at == result.pass_at
    assert [(i.idx, i.attempt) for i in loaded.items] == [(0, 0), (0, 1)]


def test_pass_at_k_large_n_and_no_cancellation():
    # Large n where naive comb(n-c, k) / comb(n, k) would be huge or slow
    assert math.isclose(_pass_at_k([(2000, 1)], 1000), 0.5, rel_tol=1e-12)
    assert math.isclose(_pass_at_k([(2000, 500)], 1000), 1.0, rel_tol=1e-12)
    # Small c / huge n: avoid catastrophic cancellation in 1.0 - (n-c)/n
    assert math.isclose(_pass_at_k([(10**18, 1)], 1), 1e-18, rel_tol=1e-15)
    assert _pass_at_k([(10, 0)], 3) == 0.0
    assert _pass_at_k([], 1) == 0.0


def test_pass_at_k_all_matches_single_and_exact_fraction():
    import random
    from fractions import Fraction

    rng = random.Random(2027)
    counts = []
    for _ in range(40):
        n = rng.choice([1, 2, 3, 7, 16, 32])
        c = rng.randint(0, n)
        counts.append((n, c))

    all_res = EvalResult.from_items(
        "d",
        "m",
        "a",
        [EvalItem(idx=i, attempt=j, reward=float(j < c), is_correct=(j < c)) for i, (n, c) in enumerate(counts) for j in range(n)],
        attempts=32,
    )

    for k in range(1, 33):
        expected = 0.0
        for n, c in counts:
            if n < k:
                expected += 1.0 if c > 0 else 0.0
            elif n - c < k:
                expected += 1.0
            else:
                expected += float(1 - Fraction(math.comb(n - c, k), math.comb(n, k)))
        expected /= len(counts)
        assert math.isclose(all_res.pass_at[k], expected, rel_tol=1e-13, abs_tol=1e-15)
        assert math.isclose(_pass_at_k(counts, k), expected, rel_tol=1e-13, abs_tol=1e-15)
