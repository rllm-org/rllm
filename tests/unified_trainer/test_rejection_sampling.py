"""Zero-variance group filtering on the synchronous rejection-sampling path."""

from rllm.trainer.algorithms.config import RejectionSamplingConfig
from rllm.trainer.algorithms.rejection_sampling import RejectionSamplingState, apply_rejection_sampling_and_filtering
from rllm.trainer.algorithms.transform import _build_trajectory_groups
from rllm.types import Episode, Step, Trajectory


def _episodes(rewards_by_task: dict[str, list[float]]) -> list[Episode]:
    """One single-trajectory episode per reward; correct when the reward is at least 1."""
    return [
        Episode(
            id=f"{task}:{i}",
            trajectories=[Trajectory(name="solver", steps=[Step()], reward=reward)],
            is_correct=reward >= 1.0,
        )
        for task, rewards in rewards_by_task.items()
        for i, reward in enumerate(rewards)
    ]


def _apply(episodes: list[Episode], *, filter_uniform_groups: bool):
    config = RejectionSamplingConfig(mode="none", filter_uniform_groups=filter_uniform_groups)
    groups = _build_trajectory_groups(episodes)
    return apply_rejection_sampling_and_filtering(episodes, groups, config, RejectionSamplingState())


def test_uniform_groups_dropped_after_solve_rates_are_counted():
    episodes = _episodes({"mixed": [1.0, 0.0], "all_right": [1.0, 1.0], "all_wrong": [0.0, 0.0]})

    groups, kept_episodes, metrics = _apply(episodes, filter_uniform_groups=True)

    assert [g.task_id for g in groups] == ["mixed"]
    assert [len(e.trajectories) for e in kept_episodes] == [1, 1, 0, 0, 0, 0]
    assert metrics["batch/num_tasks"] == 3
    assert metrics["batch/solve_all"] == metrics["batch/solve_none"] == metrics["batch/solve_partial"] == 1 / 3
    assert metrics["batch/groups_before_filter"] == 3
    assert metrics["batch/groups_dropped_uniform"] == 2
    assert metrics["batch/groups_after_filter"] == 1


def test_all_wrong_group_with_different_penalties_is_kept():
    episodes = _episodes({"penalized": [0.0, -0.06]})

    groups, _, metrics = _apply(episodes, filter_uniform_groups=True)

    assert [g.task_id for g in groups] == ["penalized"]
    assert metrics["batch/groups_dropped_uniform"] == 0


def test_filter_off_keeps_uniform_groups():
    episodes = _episodes({"mixed": [1.0, 0.0], "all_wrong": [0.0, 0.0]})

    groups, kept_episodes, metrics = _apply(episodes, filter_uniform_groups=False)

    assert [g.task_id for g in groups] == ["mixed", "all_wrong"]
    assert all(len(e.trajectories) == 1 for e in kept_episodes)
    assert metrics["batch/groups_dropped_uniform"] == 0
    assert metrics["batch/groups_after_filter"] == 2
