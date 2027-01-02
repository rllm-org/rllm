"""Tests for ATIF trajectory bridge and Step.chat_completions copy isolation."""

from __future__ import annotations

import json
from pathlib import Path

from rllm.integrations.harbor.atif_trajectory_bridge import (
    _atif_step_to_chat_messages,
    _build_step,
    _load_atif_chain,
    load_atif_steps,
)
from rllm.types import Step


def _write_trajectory(agent_dir: Path, filename: str, payload: dict) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / filename).write_text(json.dumps(payload), encoding="utf-8")


def test_load_atif_steps_full_features_and_isolation(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent"
    payload = {
        "steps": [
            {"step_id": 0, "source": "system", "message": "System instruction."},
            {"step_id": 1, "source": "user", "message": [{"type": "text", "text": "Fix issue #1."}]},
            {
                "step_id": 2,
                "source": "agent",
                "is_copied_context": True,
                "reasoning_content": "Prior thought",
                "message": "Prior assistant reply",
            },
            {
                "step_id": 3,
                "source": "agent",
                "reasoning_content": "Check file",
                "message": "Inspecting </think> orphan",
                "tool_calls": [{"function_name": "bash", "arguments": {"cmd": "ls -la"}}],
                "observation": {
                    "results": [
                        {"content": "file_a.py\n"},
                        {"content": [{"type": "text", "text": "part2"}, {"type": "image", "source": {"path": "img.png"}}]},
                    ]
                },
                "metrics": {
                    "prompt_tokens": 120,
                    "completion_tokens": 40,
                    "cached_tokens": None,
                    "cost_usd": 0.002,
                    "ignored_metric": 999,
                },
                "model_name": "local-agent-v1",
                "timestamp": "2027-01-01T00:00:00Z",
            },
            {
                "step_id": 4,
                "source": "agent",
                "message": "All fixed.",
            },
            {"step_id": 5, "source": "user", "message": "Trailing confirmation."},
        ]
    }
    _write_trajectory(agent_dir, "trajectory.json", payload)

    steps = load_atif_steps(f"file://{tmp_path}")
    assert len(steps) == 2

    s0, s1 = steps
    assert s0.done is False
    assert s1.done is True
    assert s0.thought == "Check file"
    assert s0.model_response == "<think>Inspecting </think> orphan"
    assert s0.action == [{"name": "bash", "arguments": {"cmd": "ls -la"}}]
    assert s0.observation == "file_a.py\n\npart2\n[image: img.png]"
    assert s0.metadata == {
        "atif_step_id": 3,
        "source": "agent",
        "model_name": "local-agent-v1",
        "timestamp": "2027-01-01T00:00:00Z",
        "atif_metrics": {"prompt_tokens": 120, "completion_tokens": 40, "cost_usd": 0.002},
    }
    # s0.chat_completions includes history through step 3's assistant response;
    # step 3's observation becomes context for subsequent turns (in s1).
    assert len(s0.chat_completions) == 4
    assert s0.chat_completions[0] == {"role": "user", "content": "System instruction."}
    assert s0.chat_completions[1] == {"role": "user", "content": "Fix issue #1."}
    assert s0.chat_completions[2] == {"role": "assistant", "content": "<think>Prior thought</think>\nPrior assistant reply"}
    assert s0.chat_completions[3]["role"] == "assistant"
    assert '<tool_call>\n{"name": "bash", "arguments": {"cmd": "ls -la"}}\n</tool_call>' in s0.chat_completions[3]["content"]

    # Final emitted step includes step 3's observation and step 4's assistant reply
    # (step 5 occurs after the last emitted agent step).
    assert len(s1.chat_completions) == 6
    assert s1.chat_completions[4] == {"role": "user", "content": "file_a.py\n\npart2\n[image: img.png]"}
    assert s1.chat_completions[5] == {"role": "assistant", "content": "All fixed."}
    assert s1.observation is None

    # Mutating s0's chat_completions must not affect s1 or other steps.
    s0.chat_completions[0]["content"] = "MUTATED"
    s0.chat_completions.append({"role": "user", "content": "EXTRA"})
    assert s1.chat_completions[0]["content"] == "System instruction."
    assert len(s1.chat_completions) == 6


def test_step_chat_completions_isolates_nested_and_empty_inputs() -> None:
    nested = [{"role": "user", "content": [{"type": "text", "text": "original"}]}]
    step1 = Step(chat_completions=nested)
    step2 = Step(chat_completions=nested)

    # Mutate original and step1; neither step2 nor original should cross-contaminate.
    nested[0]["content"][0]["text"] = "mutated_input"
    step1.chat_completions[0]["content"][0]["text"] = "mutated_step1"
    assert step2.chat_completions[0]["content"][0]["text"] == "original"

    empty: list[dict] = []
    step_empty = Step(chat_completions=empty)
    step_empty.chat_completions.append({"role": "user", "content": "added"})
    assert empty == []


def test_build_step_direct_call_isolates_chat_completions() -> None:
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    step = _build_step({"step_id": 1, "source": "agent", "message": "hi"}, history, True)
    history[0]["content"] = "changed"
    step.chat_completions[1]["content"] = "changed_step"
    assert history[1]["content"] == "hi"
    assert step.chat_completions[0]["content"] == "hello"


def test_atif_step_to_chat_messages_unknown_source() -> None:
    assert _atif_step_to_chat_messages({"source": "other", "message": "ignored"}) == []


def test_load_atif_chain_breaks_on_continuation_cycle(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agent"
    _write_trajectory(
        agent_dir,
        "trajectory.json",
        {"steps": [{"step_id": 1, "source": "user", "message": "first"}], "continued_trajectory_ref": "part2.json"},
    )
    _write_trajectory(
        agent_dir,
        "part2.json",
        {"steps": [{"step_id": 2, "source": "agent", "message": "second"}], "continued_trajectory_ref": "trajectory.json"},
    )

    steps = _load_atif_chain(agent_dir)
    assert [s["step_id"] for s in steps] == [1, 2]

    # Self-referential file also terminates cleanly.
    self_dir = tmp_path / "self_loop" / "agent"
    _write_trajectory(
        self_dir,
        "trajectory.json",
        {"steps": [{"step_id": 1, "source": "user", "message": "loop"}], "continued_trajectory_ref": "trajectory.json"},
    )
    assert [s["step_id"] for s in _load_atif_chain(self_dir)] == [1]
