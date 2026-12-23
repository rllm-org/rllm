"""Unit tests for TrajectoryGroupBuffer episode offloading."""

import asyncio
import os

from rllm.trainer.buffer import TrajectoryGroupBuffer
from rllm.types import Episode, Trajectory


def test_offload_episode_uses_unique_temp_paths_for_concurrent_and_hierarchical_task_ids(tmp_path):
    """_offload_episode must allocate unique files safe under concurrent calls and '/' or ':' task IDs."""
    buf = TrajectoryGroupBuffer.__new__(TrajectoryGroupBuffer)
    buf._episode_offload_dir = str(tmp_path)
    buf._pending = {}

    ep0 = Episode(id="e0", trajectories=[Trajectory(name="a", reward=0.0)])
    ep1 = Episode(id="e1", trajectories=[Trajectory(name="a", reward=1.0)])
    ep2 = Episode(id="e2", trajectories=[Trajectory(name="a", reward=2.0)])

    async def _run():
        # Concurrent offload for the same task_id before appending to _pending
        p0, p1 = await asyncio.gather(
            buf._offload_episode("task_1", ep0),
            buf._offload_episode("task_1", ep1),
        )
        assert p0 != p1
        assert os.path.dirname(p0) == str(tmp_path)
        assert os.path.dirname(p1) == str(tmp_path)
        buf._pending["task_1"] = [p0, p1]
        loaded = await buf._load_pending_episodes("task_1")
        assert {ep.trajectories[0].reward for ep in loaded} == {0.0, 1.0}
        assert not os.path.exists(p0) and not os.path.exists(p1)

        # Hierarchical task_id containing '/' and ':' must not fail or escape offload_dir
        p2 = await buf._offload_episode("swe/repo:123", ep2)
        assert os.path.dirname(p2) == str(tmp_path)
        buf._pending["swe/repo:123"] = [p2]
        loaded_hier = await buf._load_pending_episodes("swe/repo:123")
        assert [ep.id for ep in loaded_hier] == ["e2"]
        assert not os.path.exists(p2)

    asyncio.run(_run())
