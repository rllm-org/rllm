"""Tests for EvalEpisodeStore serialization and sanitization."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rllm.eval.episode_store import EvalEpisodeStore, _json_default, _sanitize
from rllm.types import Episode, Step, Task, Trajectory


@dataclass
class _InnerDC:
    count: int
    values: Any


@dataclass
class _OuterDC:
    label: str
    inner: _InnerDC
    path: Path


def test_sanitize_ascii_unicode_and_empty():
    assert _sanitize("") == "_"
    assert _sanitize("task_001.v1-ok") == "task_001.v1-ok"
    assert _sanitize("org/repo:task 01//x") == "org_repo_task_01__x"
    assert _sanitize("任务/task:001_测试.v2") == "任务_task_001_测试.v2"
    assert _sanitize(12345) == "12345"


def test_json_default_types_and_nested_dataclasses():
    assert _json_default(np.int64(7)) == 7
    assert type(_json_default(np.int64(7))) is int
    assert _json_default(np.float64(1.5)) == 1.5
    assert type(_json_default(np.float64(1.5))) is float
    assert _json_default(np.bool_(True)) is True
    assert _json_default(np.array([1, 2, 3])) == [1, 2, 3]
    assert _json_default(Path("/tmp/example.json")) == "/tmp/example.json"
    assert _json_default(_OuterDC) == str(_OuterDC)

    nested = _OuterDC("demo", _InnerDC(np.int64(3), np.array([10, 20])), Path("/data/x"))
    encoded = json.dumps(nested, default=_json_default)
    assert json.loads(encoded) == {
        "label": "demo",
        "inner": {"count": 3, "values": [10, 20]},
        "path": "/data/x",
    }


def test_episode_store_write_and_readback(tmp_path):
    store = EvalEpisodeStore(tmp_path / "run1")
    store.write_meta({"dataset": "demo", "model": "m", "agent": "a", "extra": np.int64(4)})
    assert json.loads((store.run_dir / "meta.json").read_text(encoding="utf-8"))["extra"] == 4
    assert not store.episodes_dir.exists()

    task = Task(
        id="org/repo-task_0001:v1",
        instruction="Solve task 1",
        metadata={"idx": np.int64(1), "ok": np.bool_(True), "score": np.float64(0.5)},
        dataset_dir=Path("/datasets/demo"),
    )
    step = Step(
        id="s1",
        chat_completions=[
            {"role": "user", "content": "Compute 1+1"},
            {"role": "assistant", "content": "2"},
        ],
        reward=1.0,
        metadata={"info": _InnerDC(np.int64(9), np.array([3, 4]))},
    )
    episode = Episode(
        id="ep_1:0",
        task=task,
        is_correct=True,
        trajectories=[Trajectory(uid="t1", name="default", task=None, steps=[step], reward=1.0)],
        metrics={"latency": np.float64(0.25)},
    )

    path = store.write(7, episode)
    assert store.episodes_dir.is_dir()
    assert path.name == "episode_000007_org_repo-task_0001_v1.json"

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["eval_idx"] == 7
    assert loaded["is_correct"] is True
    assert loaded["task"]["id"] == "org/repo-task_0001:v1"
    assert loaded["task"]["metadata"] == {"idx": 1, "ok": True, "score": 0.5}
    assert loaded["trajectories"][0]["steps"][0]["metadata"]["info"] == {"count": 9, "values": [3, 4]}

    # Verify equivalence with model_dump(mode="json", fallback=_json_default) + json.dumps
    ref = episode.model_dump(mode="json", fallback=_json_default)
    ref["eval_idx"] = 7
    assert loaded == json.loads(json.dumps(ref, default=_json_default))
