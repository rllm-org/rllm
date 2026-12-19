"""Regression test for neutral padding when teacher logprobs are truncated in compute_step_distill_advantage."""

import asyncio

import pytest

from rllm.trainer.distill.advantage import compute_step_distill_advantage
from rllm.types import Step


class _TruncatingTeacherEngine:
    async def compute_logprobs(self, ids: list[int]) -> list[float]:
        # Truncates to 4 tokens (2 prompt + first 2 response tokens); tail 2 response tokens unscored
        return [-0.1, -0.2, -0.5, -1.5]


def test_compute_step_distill_advantage_pads_truncated_teacher_logprobs_neutrally():
    """Truncated teacher logprobs tail must pad with student_logprobs (zero advantage), not 0.0."""
    step = Step(prompt_ids=[1, 2], response_ids=[3, 4, 5, 6], logprobs=[-1.0, -2.0, -3.0, -4.0])
    adv = asyncio.run(
        compute_step_distill_advantage(
            step,
            teacher_engine=_TruncatingTeacherEngine(),
            shared_tokenizer=True,
            kl_penalty_coef=1.0,
        )
    )
    assert adv == pytest.approx([0.5, 0.5, 0.0, 0.0])
