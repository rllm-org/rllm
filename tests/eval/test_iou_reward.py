import pytest

from rllm.eval.evaluator_loader import load_evaluator
from rllm.types import Episode, Task


@pytest.mark.parametrize(
    "answer, ground_truth, expected_iou",
    [
        ("[-8, 0, 10, 10]", [8, 0, 10, 10], 1 / 9),
        ("box: [1, -4, 5, 6]", [1, -4, 5, 6], 1.0),
        ("[.2, .3, .4, .5]", [0.2, 0.3, 0.4, 0.5], 1.0),
        ("1 2 3 4", "[1, 2, 3, 4]", 1.0),
        ("[8, 0, 10, 10]", "[-8, 0, 10, 10]", 1 / 9),
        ("[1, 2, 3]", [1, 2, 3, 4], 0.0),
    ],
)
def test_iou_reward_uses_the_actual_coordinates(answer, ground_truth, expected_iou):
    task = Task(id="box", instruction="Locate the object", metadata={"ground_truth_bbox": ground_truth})
    episode = Episode(artifacts={"answer": answer})
    result = load_evaluator("iou_reward_fn").evaluate(task, episode)

    assert result.signals[0].value == pytest.approx(expected_iou)
    assert result.is_correct == (expected_iou >= 0.5)
    assert result.reward == float(expected_iou >= 0.5)
