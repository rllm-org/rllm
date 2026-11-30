from contextlib import redirect_stdout
from io import StringIO

from rllm.types import Trajectory
from rllm.utils.compute_pass_at_k import compute_pass_at_k


def test_pass_at_one_weights_each_problem_equally():
    for failed_attempts in (1, 3):
        trajectories = [Trajectory(task="first", reward=1)]
        trajectories.extend(Trajectory(task="second", reward=0) for _ in range(failed_attempts))
        output = StringIO()
        with redirect_stdout(output):
            compute_pass_at_k(trajectories)
        assert "Average Pass@1 Accuracy: 0.5" in output.getvalue().splitlines(), output.getvalue()
