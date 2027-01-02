"""Unit, equivalence, and O(1)-memory regression tests for MetricsAggregator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rllm.trainer.metrics_aggregator import MetricsAggregator, _infer_rule, _reduce


class TestInferRule:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("groups/num_trajs_before_filter", "sum"),
            ("groups/num_trajs_after_filter", "sum"),
            ("groups/num_groups", "sum"),
            ("groups/dropped_min_trajs", "sum"),
            ("groups/dropped_zero_adv", "sum"),
            ("time/step", "last"),
            ("train/loss", "last"),
            ("progress/lr", "last"),
            ("async/queue_depth", "last"),
            ("episode/reward", "mean"),
            ("episode/reward/max", "mean"),  # episode/ prefix takes precedence over /max
            ("time/op/sum", "last"),  # time/ prefix takes precedence over sum
            ("reward/max", "max"),
            ("reward/min", "min"),
            ("reward/mean", "mean"),
            ("reward/avg", "mean"),
            ("reward/std", "mean"),
            ("reward/fraction", "mean"),
            ("custom/metric", "mean"),
        ],
    )
    def test_infer_rule_precedence(self, key: str, expected: str):
        assert _infer_rule(key) == expected


class TestMetricsAggregatorEquivalence:
    def test_empty_flush_returns_empty_dict(self):
        agg = MetricsAggregator()
        assert agg.flush() == {}

    def test_record_all_rule_types(self):
        agg = MetricsAggregator()
        for v in [0.2, 0.8, 0.4]:
            agg.record("episode/reward", v)
        for v in [10, 20, 12]:
            agg.record("groups/num_groups", v)
        for v in [1.5, 0.5, 2.0]:
            agg.record("time/rollout", v)
        for v in [0.1, 0.9, 0.3]:
            agg.record("eval/score/max", v)
        for v in [0.1, 0.9, 0.3]:
            agg.record("eval/score/min", v)
        agg.record("train/lr", 1e-4)
        agg.record("train/lr", 2e-4)

        out = agg.flush()
        assert math.isclose(out["episode/reward"], (0.2 + 0.8 + 0.4) / 3)
        assert math.isclose(out["groups/num_groups"], 42.0)
        assert math.isclose(out["time/rollout"], 2.0)
        assert math.isclose(out["eval/score/max"], 0.9)
        assert math.isclose(out["eval/score/min"], 0.1)
        assert math.isclose(out["train/lr"], 2e-4)
        assert agg.flush() == {}

    def test_record_dict_filters_non_numeric_and_coerces_scalars(self):
        agg = MetricsAggregator()
        agg.record_dict(
            {
                "episode/reward": 1,  # int
                "episode/score": np.float32(0.5),  # numpy scalar
                "groups/num_groups": np.int64(4),  # numpy int
                "time/step": 3.5,
                "custom/flag": True,  # bool matches int in original semantics -> 1.0
                "text/label": "ignored",
                "empty/none": None,
                "nested/dict": {"a": 1},
                "nested/list": [1, 2, 3],
            }
        )
        agg.record_dict(
            {
                "episode/reward": 3,
                "episode/score": np.float64(1.5),
                "groups/num_groups": np.int32(6),
                "time/step": 7.25,
                "custom/flag": False,
            }
        )
        out = agg.flush()
        assert out["episode/reward"] == pytest.approx(2.0)
        assert out["episode/score"] == pytest.approx(1.0)
        assert out["groups/num_groups"] == pytest.approx(10.0)
        assert out["time/step"] == pytest.approx(7.25)
        assert out["custom/flag"] == pytest.approx(0.5)
        assert "text/label" not in out
        assert "empty/none" not in out
        assert "nested/dict" not in out
        assert "nested/list" not in out

    def test_matches_list_based_reference_across_mixed_keys(self):
        rng = np.random.default_rng(42)
        keys = [
            "episode/reward",
            "episode/len",
            "episode/reward/max",  # prefix precedence -> mean
            "groups/num_groups",
            "groups/dropped_min_trajs",
            "time/gen",
            "train/grad_norm",
            "progress/step",
            "async/in_flight",
            "stats/reward/max",
            "stats/reward/min",
            "stats/reward/avg",
        ]
        expected_lists: dict[str, list[float]] = {k: [] for k in keys}
        agg = MetricsAggregator()

        for _ in range(250):
            batch = {k: float(rng.normal(loc=5.0, scale=2.0)) for k in keys}
            batch["ignored_str"] = "abc"
            batch["ignored_none"] = None
            agg.record_dict(batch)
            for k in keys:
                expected_lists[k].append(batch[k])

        actual = agg.flush()
        assert set(actual.keys()) == set(keys)
        for k in keys:
            expected_val = _reduce(_infer_rule(k), expected_lists[k])
            assert math.isclose(actual[k], expected_val, rel_tol=1e-12, abs_tol=1e-12)
        assert agg.flush() == {}

    def test_flush_resets_state_cleanly_across_windows(self):
        agg = MetricsAggregator()
        agg.record("episode/reward", 1.0)
        agg.record("stats/max", 10.0)
        first = agg.flush()
        assert first == {"episode/reward": 1.0, "stats/max": 10.0}

        agg.record("episode/reward", 5.0)
        agg.record("stats/max", 2.0)
        second = agg.flush()
        assert second == {"episode/reward": 5.0, "stats/max": 2.0}
