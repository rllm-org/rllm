"""Spatial reward tests with one foreground pixel."""

import pytest
from PIL import Image

from rllm.data.transforms import refspatial_transform
from rllm.eval.evaluator_loader import load_evaluator
from rllm.types import Episode


@pytest.mark.parametrize(
    ("answer", "foreground", "expected"),
    [
        ("(1, 500)", (0, 3), True),
        ("(1, 500)", (9, 3), False),
        ("(500, 1)", (5, 0), True),
        ("(500, 1)", (5, 5), False),
        ("(0.5, 750)", (0, 4), True),
        ("(1000, 1000)", (9, 5), True),
        ("(0.5, 0.5)", (5, 3), True),
        ("(1, 0.5)", (9, 3), True),
    ],
)
def test_point_uses_one_scale_for_both_axes(answer, foreground, expected):
    mask = Image.new("L", (10, 6))
    mask.putpixel(foreground, 255)
    task = refspatial_transform({"object": "block", "mask": mask})
    episode = Episode(artifacts={"answer": answer})

    result = load_evaluator("point_in_mask_reward_fn").evaluate(task, episode)

    assert result.is_correct is expected
    assert result.reward == float(expected)
    assert result.signals[0].value == float(expected)
