"""Regression tests for _collect_precomputed_advantages missing/scalar values and empty responses."""

import numpy as np
import pytest

from rllm.trainer.algorithms.advantage import collect_reward_and_advantage_from_trajectory_groups
from rllm.trainer.algorithms.config import AlgorithmConfig
from rllm.types import Step, Trajectory, TrajectoryGroup


def test_collect_precomputed_advantages_handles_none_int_and_empty_responses():
    """Precomputed advantages must default None steps to zeros and accept int/np.floating scalars."""
    s0 = Step(response_ids=[1, 2], advantage=[0.5, -0.5])
    s1 = Step(response_ids=[3, 4, 5], advantage=None)
    # Workflows commonly assign step.advantage after Step construction, bypassing Pydantic float coercion.
    s2 = Step(response_ids=[6, 7])
    s2.advantage = 1
    s3 = Step(response_ids=[8])
    s3.advantage = np.float32(0.5)
    s4 = Step(response_ids=[9])
    s4.advantage = np.int64(2)
    group = TrajectoryGroup(
        group_id="t1:student",
        trajectories=[Trajectory(name="student", reward=1.0, steps=[s0, s1, s2, s3, s4])],
    )

    metrics = collect_reward_and_advantage_from_trajectory_groups([group], AlgorithmConfig(use_precomputed_advantage=True))
    assert s1.advantage == [0.0, 0.0, 0.0]
    assert s2.advantage == [1.0, 1.0]
    assert s3.advantage == [pytest.approx(0.5)]
    assert s4.advantage == [2.0]
    assert metrics["advantage/student/mean"] == pytest.approx(4.5 / 9.0)

    # All-empty response_ids must not crash np.max([]) / ZeroDivisionError
    empty_group = TrajectoryGroup(
        group_id="t2:empty",
        trajectories=[Trajectory(name="empty", reward=0.0, steps=[Step(response_ids=[], advantage=[])])],
    )
    empty_metrics = collect_reward_and_advantage_from_trajectory_groups([empty_group], AlgorithmConfig(use_precomputed_advantage=True))
    assert "advantage/empty/mean" not in empty_metrics


@pytest.mark.parametrize("bad_advantage", [True, "invalid"])
def test_collect_precomputed_advantages_rejects_bool_and_unsupported_types(bad_advantage):
    """Booleans and non-numeric types assigned to step.advantage must still raise ValueError."""
    step = Step(response_ids=[1, 2])
    step.advantage = bad_advantage
    group = TrajectoryGroup(
        group_id="t3:bad",
        trajectories=[Trajectory(name="student", reward=1.0, steps=[step])],
    )
    with pytest.raises(ValueError, match="step.advantage must be a scalar or a list"):
        collect_reward_and_advantage_from_trajectory_groups([group], AlgorithmConfig(use_precomputed_advantage=True))
