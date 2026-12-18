import json
from dataclasses import asdict

import numpy as np
import pytest
from omegaconf import OmegaConf

from rllm.trainer.algorithms import advantage
from rllm.trainer.algorithms.config import AlgorithmConfig, rLLMAdvantageEstimator
from rllm.types import Step, Trajectory, TrajectoryGroup


@pytest.fixture
def registered_custom_estimators(monkeypatch):
    monkeypatch.setattr(advantage, "RLLM_ADV_ESTIMATOR_REGISTRY", advantage.RLLM_ADV_ESTIMATOR_REGISTRY.copy())

    @advantage.register_rllm_adv_estimator("batch_mean_baseline")
    def batch_mean_baseline(rewards, algorithm_config, **kwargs):
        baseline = np.mean(np.concatenate(rewards))
        advantages = [group_rewards - baseline for group_rewards in rewards]
        return advantages, advantages

    @advantage.register_rllm_adv_estimator("batch_median_baseline")
    def batch_median_baseline(rewards, algorithm_config, **kwargs):
        baseline = np.median(np.concatenate(rewards))
        advantages = [group_rewards - baseline for group_rewards in rewards]
        return advantages, advantages


def _algorithm_config(name, *, estimator_map=None):
    config = OmegaConf.from_dotlist([f"rllm.algorithm.adv_estimator={name}", "rllm.algorithm.norm_adv_by_std_in_grpo=false"])
    return AlgorithmConfig.from_config(config.rllm.algorithm, estimator_map=estimator_map)


def _trajectory_groups(role="default"):
    return [
        TrajectoryGroup(
            group_id=f"task-{index}:{role}",
            trajectories=[Trajectory(reward=reward, steps=[Step()]) for reward in rewards],
        )
        for index, rewards in enumerate(([0.0, 1.0], [1.0, 1.0]))
    ]


def _step_advantages(groups):
    return [trajectory.steps[0].advantage for group in groups for trajectory in group.trajectories]


@pytest.mark.usefixtures("registered_custom_estimators")
@pytest.mark.parametrize(
    "name, estimator_type, expected_advantages",
    [
        ("batch_mean_baseline", str, [-0.75, 0.25, 0.25, 0.25]),
        ("batch_median_baseline", str, [-1.0, 0.0, 0.0, 0.0]),
        ("grpo", rLLMAdvantageEstimator, [-0.5, 0.5, 0.0, 0.0]),
    ],
)
def test_global_estimator_dispatch(name, estimator_type, expected_advantages):
    config = _algorithm_config(name)
    groups = _trajectory_groups()

    advantage.collect_reward_and_advantage_from_trajectory_groups(groups, config)

    assert _step_advantages(groups) == pytest.approx(expected_advantages)
    assert type(config.estimator) is estimator_type
    assert json.loads(json.dumps(asdict(config)))["estimator"] == name


@pytest.mark.usefixtures("registered_custom_estimators")
def test_role_override_takes_precedence_and_logs_selected_estimator(caplog, monkeypatch):
    monkeypatch.setattr(advantage.logger, "filters", [])
    config = _algorithm_config("batch_median_baseline", estimator_map={"solver": "batch_mean_baseline"})
    solver_groups = _trajectory_groups("solver")
    judge_groups = _trajectory_groups("judge")
    solver_groups[0].trajectories[0].steps[0].advantage = 42.0
    judge_groups[0].trajectories[0].steps[0].advantage = 42.0

    advantage.collect_reward_and_advantage_from_trajectory_groups(solver_groups + judge_groups, config)

    assert _step_advantages(solver_groups) == pytest.approx([-0.75, 0.25, 0.25, 0.25])
    assert _step_advantages(judge_groups) == pytest.approx([-1.0, 0.0, 0.0, 0.0])
    for role, name in [("solver", "batch_mean_baseline"), ("judge", "batch_median_baseline")]:
        assert any(message.startswith(f"[group={role}]") and message.endswith(f"Overwriting with {name}.") for message in caplog.messages)


@pytest.mark.usefixtures("registered_custom_estimators")
def test_unknown_global_estimator_reports_configured_name():
    config = _algorithm_config("batch_mean_basline")

    with pytest.raises(ValueError, match="Unknown advantage estimator batch_mean_basline.*register_rllm_adv_estimator"):
        advantage.collect_reward_and_advantage_from_trajectory_groups(_trajectory_groups(), config)
