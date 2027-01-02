"""Depth score function: absolute relative error on depth estimation."""

from __future__ import annotations

import re

from rllm.eval.reward_fns._helpers import extract_answer_text
from rllm.eval.types import EvalOutput, Signal
from rllm.types import Episode, Task


def evaluate(task: Task, episode: Episode) -> EvalOutput:
    answer_text = extract_answer_text(episode)
    pred_depth = _parse_depth(answer_text)

    gt_depth_raw = task.metadata.get("ground_truth", "")
    try:
        gt_depth = float(gt_depth_raw)
    except (TypeError, ValueError):
        return EvalOutput(
            reward=0.0,
            is_correct=False,
            signals=[Signal(name="absrel", value=1.0)],
            metadata={"reason": "invalid_ground_truth"},
        )

    if pred_depth is None or gt_depth <= 0:
        return EvalOutput(
            reward=0.0,
            is_correct=False,
            signals=[Signal(name="absrel", value=1.0)],
            metadata={"reason": "parse_failure"},
        )

    absrel = abs(pred_depth - gt_depth) / gt_depth
    reward = max(0.0, 1.0 - absrel)
    is_correct = reward > 0.5
    return EvalOutput(
        reward=reward,
        is_correct=is_correct,
        signals=[Signal(name="absrel", value=absrel)],
    )


_UNIT_TO_METERS: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "centimetre": 0.01,
    "centimetres": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "millimetre": 0.001,
    "millimetres": 0.001,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}

_DEPTH_WITH_UNIT_RE = re.compile(
    r"(?<![\d\w.])(-?(?:\d+(?:\.\d+)?|\.\d+))\s*(meters?|metres?|centimeters?|centimetres?|millimeters?|millimetres?|feet|foot|ft|cm|mm|m)(?![\w/^²³])",
    re.IGNORECASE,
)

_DEPTH_UNITLESS_RE = re.compile(r"(?<![\d\w.])(-?(?:\d+(?:\.\d+)?|\.\d+))(?![\w%]|\.\d)")


def _parse_depth(text: str) -> float | None:
    unit_match = _DEPTH_WITH_UNIT_RE.search(text)
    if unit_match:
        value = float(unit_match.group(1))
        return value * _UNIT_TO_METERS[unit_match.group(2).lower()]

    unitless_matches = _DEPTH_UNITLESS_RE.findall(text)
    if unitless_matches:
        return float(unitless_matches[-1])
    return None
