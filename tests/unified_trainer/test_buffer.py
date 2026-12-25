import asyncio

import pytest

from rllm.trainer.algorithms import AlgorithmConfig, CompactFilteringConfig, RejectionSamplingConfig, TransformConfig
from rllm.trainer.buffer import TrajectoryGroupBuffer
from rllm.trainer.metrics_aggregator import MetricsAggregator
from rllm.trainer.sync_coordinator import SyncCoordinator, SyncCoordinatorConfig
from rllm.types import Episode, Step, Trajectory


@pytest.mark.parametrize("advantages, keep", [([0.0, -0.5], True), ([0.0, 0.0], False), ([0.0, 1e-9], False)])
def test_filter_uniform_groups_with_token_advantages(advantages, keep):
    async def run():
        config = SyncCoordinatorConfig(mini_batch_size=1, group_size=2, staleness_threshold=0, trigger_parameter_sync_step=1)
        coordinator = SyncCoordinator(config)
        buffer = TrajectoryGroupBuffer(
            group_size=2,
            coordinator=coordinator,
            aggregator=MetricsAggregator(),
            algorithm_config=AlgorithmConfig(use_precomputed_advantage=True),
            transform_config=TransformConfig(),
            cf_config=CompactFilteringConfig(),
            rs_config=RejectionSamplingConfig(filter_uniform_groups=True),
        )
        coordinator.on_group_dispatched()
        for i, values in enumerate(([0.0, 0.0], advantages)):
            step = Step(response_ids=[1, 2], advantage=values)
            episode = Episode(id=f"task:{i}", trajectories=[Trajectory(name="solver", steps=[step], reward=0.0)])
            await buffer.add_episode("task", episode)

        buffer.mark_generation_complete()
        batch = await buffer.get()
        assert (batch is not None) == keep
        if keep:
            assert batch.groups[0].trajectories[1].steps[0].advantage == advantages

    asyncio.run(run())
