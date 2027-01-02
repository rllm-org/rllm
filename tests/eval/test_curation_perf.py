"""Equivalence and edge-case tests for optimized rllm.eval.curation paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rllm.eval.curation import (
    AttemptGroup,
    CurationConfig,
    FilterError,
    _assistant_signature,
    _AttemptRef,
    _clean_message,
    _content_len,
    _index_episodes,
    _load_messages,
    curate,
)
from rllm.eval.results import EvalItem, EvalResult


def _ref(
    attempt: int,
    score: float,
    is_correct: bool,
    episode_path: str | Path | None = None,
) -> _AttemptRef:
    return _AttemptRef(
        run_id="r0",
        eval_idx=attempt,
        attempt=attempt,
        score=score,
        is_correct=is_correct,
        reward=score,
        signals={},
        error=None,
        episode_path=episode_path,
    )


class TestAttemptGroupAggregates:
    def test_empty_group(self):
        g = AttemptGroup(task_id="t0", metric="reward", attempts=[])
        assert g.n == 0
        assert g.n_correct == 0
        assert g.solved is False
        assert g.avg == 0.0
        assert g.best == 0.0
        assert g.worst == 0.0
        ns = g.filter_namespace()
        assert ns["n"] == 0
        assert ns["n_correct"] == 0
        assert ns["solved"] is False
        assert ns["avg"] == 0.0
        assert ns["best"] == 0.0
        assert ns["worst"] == 0.0
        assert ns["_at"]("pass", 1) == 0.0
        assert ns["_at"]("avg", 1) == 0.0
        assert ns["_at"]("best", 1) == 0.0
        assert ns["_at"]("worst", 1) == 0.0

    def test_single_attempt(self):
        g = AttemptGroup(task_id="t1", metric="reward", attempts=[_ref(0, 0.75, True)])
        assert g.n == 1
        assert g.n_correct == 1
        assert g.solved is True
        assert g.avg == pytest.approx(0.75)
        assert g.best == pytest.approx(0.75)
        assert g.worst == pytest.approx(0.75)
        ns = g.filter_namespace()
        assert ns["avg"] == pytest.approx(0.75)
        assert ns["best"] == pytest.approx(0.75)
        assert ns["worst"] == pytest.approx(0.75)
        assert ns["solved"] is True

    def test_mixed_negative_and_positive_scores(self):
        attempts = [
            _ref(0, -2.5, False),
            _ref(1, 0.0, False),
            _ref(2, 1.5, True),
            _ref(3, 0.5, True),
            _ref(4, -1.0, False),
        ]
        g = AttemptGroup(task_id="t2", metric="reward", attempts=attempts)
        assert g.n == 5
        assert g.n_correct == 2
        assert g.solved is True
        assert g.avg == pytest.approx(-0.3)
        assert g.best == pytest.approx(1.5)
        assert g.worst == pytest.approx(-2.5)

        ns = g.filter_namespace()
        assert ns["n"] == 5
        assert ns["n_correct"] == 2
        assert ns["solved"] is True
        assert ns["avg"] == pytest.approx(g.avg)
        assert ns["best"] == pytest.approx(g.best)
        assert ns["worst"] == pytest.approx(g.worst)
        assert ns["_at"]("pass", 1) == pytest.approx(1.0 - (3 / 5) ** 1)
        assert ns["_at"]("pass", 2) == pytest.approx(1.0 - (3 / 5) * (2 / 4))
        assert ns["_at"]("pass", 5) == pytest.approx(1.0)
        assert ns["_at"]("pass", 6) == pytest.approx(1.0)
        assert ns["_at"]("avg", 3) == pytest.approx(g.avg)
        assert ns["_at"]("best", 3) == pytest.approx(g.best)
        assert ns["_at"]("worst", 3) == pytest.approx(g.worst)

    def test_unknown_at_metric_raises(self):
        g = AttemptGroup(task_id="t3", metric="reward", attempts=[_ref(0, 1.0, True)])
        with pytest.raises(FilterError):
            g._at("median", 1)
        with pytest.raises(FilterError):
            g.filter_namespace()["_at"]("median", 1)


class TestIndexAndLoadMessages:
    def test_index_episodes_handles_missing_and_invalid_paths(self, tmp_path):
        missing = tmp_path / "does_not_exist"
        assert _index_episodes(missing) == {}

        regular_file = tmp_path / "not_a_dir"
        regular_file.write_text("x", encoding="utf-8")
        assert _index_episodes(regular_file) == {}

    def test_index_episodes_filters_non_matching_and_non_json(self, tmp_path):
        ep_dir = tmp_path / "episodes"
        ep_dir.mkdir()
        (ep_dir / "episode_000003_t7.json").write_text("{}", encoding="utf-8")
        (ep_dir / "episode_000004_t2.txt").write_text("{}", encoding="utf-8")
        (ep_dir / "metadata.json").write_text("{}", encoding="utf-8")
        (ep_dir / "subdir_episode_000001_t0.json").mkdir()

        idx = _index_episodes(ep_dir)
        assert set(idx.keys()) == {3}
        path_str, tid = idx[3]
        assert isinstance(path_str, str)
        assert Path(path_str) == ep_dir / "episode_000003_t7.json"
        assert tid == "t7"

    def test_load_messages_accepts_str_and_path_and_handles_errors(self, tmp_path):
        ep_file = tmp_path / "episode_000000_t0.json"
        ep_file.write_text(
            json.dumps(
                {
                    "trajectories": [
                        {
                            "name": "default",
                            "steps": [
                                {
                                    "chat_completions": [
                                        {"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": "hello"},
                                    ]
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        for path_val in (ep_file, str(ep_file)):
            msgs = _load_messages(_ref(0, 1.0, True, episode_path=path_val), None)
            assert msgs == [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]

        # Missing, None, directory, and malformed JSON all return None cleanly
        assert _load_messages(_ref(0, 0.0, False, episode_path=None), None) is None
        assert _load_messages(_ref(0, 0.0, False, episode_path=""), None) is None
        assert _load_messages(_ref(0, 0.0, False, episode_path=tmp_path / "missing.json"), None) is None
        assert _load_messages(_ref(0, 0.0, False, episode_path=tmp_path), None) is None

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not-json", encoding="utf-8")
        assert _load_messages(_ref(0, 0.0, False, episode_path=bad_json), None) is None


class TestMessageCleaningAndHashing:
    def test_clean_message_edge_cases(self):
        assert _clean_message("not-a-dict") is None
        assert _clean_message({"role": "", "content": "x"}) is None
        assert _clean_message({"role": "assistant", "content": "   \n\t  "}) is None
        assert _clean_message({"role": "assistant", "content": []}) is None
        assert _clean_message({"role": "assistant", "content": None, "tool_calls": []}) is None

        kept_tc = _clean_message(
            {
                "role": "assistant",
                "content": "   ",
                "tool_calls": [{"id": "1"}],
                "tool_call_id": "call_1",
                "name": "search",
            }
        )
        assert kept_tc == {
            "role": "assistant",
            "content": "   ",
            "tool_calls": [{"id": "1"}],
            "tool_call_id": "call_1",
            "name": "search",
        }

        assert _clean_message({"role": "user", "content": None, "name": None}) is None
        kept_none_tc = _clean_message({"role": "assistant", "content": None, "name": None, "tool_calls": [{"id": "1"}]})
        assert kept_none_tc == {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}

        kept_tc_only = _clean_message({"role": "assistant", "tool_calls": [{"id": "2"}]})
        assert kept_tc_only == {"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]}

        kept_list = _clean_message({"role": "user", "content": [{"type": "text", "text": "hi"}]})
        assert kept_list == {"role": "user", "content": [{"type": "text", "text": "hi"}]}

        kept_num = _clean_message({"role": "user", "content": 42})
        assert kept_num == {"role": "user", "content": "42"}

    def test_content_len_matches_reference(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [1, 2, 3]},
            {"role": "assistant", "content": None},
            {"role": "user"},
            {"role": "assistant", "content": 12345},
        ]
        expected = sum(len(m["content"]) if isinstance(m.get("content"), str) else len(str(m.get("content"))) for m in messages)
        assert _content_len(messages) == expected

    def test_assistant_signature_bit_for_bit_identical(self):
        cases = [
            [],
            [{"role": "user", "content": "only user"}],
            [{"role": "assistant", "content": ""}],
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "step 1 — αβγ"},
                {"role": "tool", "content": "obs"},
                {"role": "assistant", "content": "step 2"},
                {"role": "assistant", "content": ["list", "content"]},
                {"role": "assistant"},
            ],
        ]
        for msgs in cases:
            parts = [str(m.get("content", "")) for m in msgs if m.get("role") == "assistant"]
            expected = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()
            assert _assistant_signature(msgs) == expected


class TestCurateEndToEndOptimizedPaths:
    def test_multi_run_at_k_shortest_and_dedup(self, tmp_path):
        for r_idx in range(2):
            run_dir = tmp_path / f"run_{r_idx}"
            ep_dir = run_dir / "episodes"
            ep_dir.mkdir(parents=True)
            items = []
            for t_idx in range(4):
                for att in range(4):
                    is_corr = (t_idx == 0) or (t_idx == 1 and (att == 0 or (r_idx == 1 and att == 1))) or (t_idx == 2 and att < 2)
                    reward = 1.0 if is_corr else 0.0
                    eval_idx = t_idx * 4 + att
                    items.append(EvalItem(idx=t_idx, attempt=att, reward=reward, is_correct=is_corr, signals={"accuracy": reward}))
                    # Identical short answer on t_idx==2 att 0/1 to exercise dedup + shortest tie-break
                    ans = "short ok" if (t_idx == 2 and att < 2) else f"run {r_idx} task {t_idx} att {att} " + ("x" * (att + 1) * 5)
                    ep = {
                        "trajectories": [
                            {
                                "name": "default",
                                "steps": [
                                    {
                                        "chat_completions": [
                                            {"role": "user", "content": f"task {t_idx}"},
                                            {"role": "assistant", "content": ans},
                                        ]
                                    }
                                ],
                            }
                        ]
                    }
                    (ep_dir / f"episode_{eval_idx:06d}_t{t_idx}.json").write_text(json.dumps(ep))
            res = EvalResult.from_items("bench", "m", "a", items, attempts=4)
            res.save(str(run_dir / "results.json"))

        rows, stats = curate(
            [tmp_path / "run_0", tmp_path / "run_1"],
            CurationConfig(filter_expr="pass@2 >= 0.5 and avg@4 >= 0.25", select="shortest", max_per_task=None, dedup=True),
        )
        assert stats.tasks_total == 4
        assert stats.tasks_kept == 3
        assert stats.rows_deduped >= 1
        assert stats.rows_emitted == len(rows)
        assert {r["task_id"] for r in rows} == {"t0", "t1", "t2"}
        t2_rows = [r for r in rows if r["task_id"] == "t2"]
        assert len(t2_rows) == 1
        assert t2_rows[0]["messages"][-1]["content"] == "short ok"
