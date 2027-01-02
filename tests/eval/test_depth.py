"""Tests for depth reward function parsing and evaluation."""

from __future__ import annotations

import pytest

from rllm.eval.reward_fns.depth import _parse_depth, evaluate
from rllm.types import Episode, Task


class TestParseDepth:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("2.5", 2.5),
            ("2", 2.0),
            ("0.75", 0.75),
            (".5", 0.5),
            ("2.5 m", 2.5),
            ("2.5m", 2.5),
            ("2.5 meters", 2.5),
            ("2.5 meter", 2.5),
            ("2.5 metres", 2.5),
            ("2.5 metre", 2.5),
            ("250 cm", 2.5),
            ("250 centimeters", 2.5),
            ("2500 mm", 2.5),
            ("10 ft", pytest.approx(3.048)),
            ("10 feet", pytest.approx(3.048)),
        ],
    )
    def test_basic_values_and_units(self, text, expected):
        assert _parse_depth(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("There are 3 chairs at approximately 2.5 meters", 2.5),
            ("Step 1: 4.2 m", 4.2),
            ("There are 3 monkeys in the room; center depth is 2.5 meters", 2.5),
            ("100 ms exposure, center depth is 2.0 meters", 2.0),
            ("Area is 12 m^2 and center depth is 1.8 m", 1.8),
            ("In 2026, the center depth is 1.5 m.", 1.5),
            ("Step 1: 4.2", 4.2),
            ("There are 3 chairs, depth is 2.5.", 2.5),
            ("Confidence 95%, depth 1.2", 1.2),
            ("**2.5** meters", 2.5),
        ],
    )
    def test_prioritizes_unit_values_over_prefix_numbers(self, text, expected):
        assert _parse_depth(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "Cannot determine depth from this image.",
            "3D scene with no numbers",
            "Version 2.5.1",
            "Confidence 95%",
        ],
    )
    def test_returns_none_when_no_valid_depth(self, text):
        assert _parse_depth(text) is None


class TestDepthEvaluate:
    def test_prefix_number_does_not_corrupt_evaluation(self):
        task = Task(id="d-1", instruction="Estimate depth in meters", metadata={"ground_truth": "2.5"})
        out = evaluate(task, Episode(artifacts={"answer": "There are 3 chairs at approximately 2.5 meters"}))
        assert out.reward == 1.0
        assert out.is_correct is True

    def test_cm_unit_converts_to_meters(self):
        task = Task(id="d-2", instruction="Estimate depth in meters", metadata={"ground_truth": "2.5"})
        out = evaluate(task, Episode(artifacts={"answer": "Step 1: center depth is 250 cm."}))
        assert out.reward == 1.0
        assert out.is_correct is True
