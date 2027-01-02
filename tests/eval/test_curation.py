"""Tests for rllm.eval.curation — eval trajectories → SFT rows."""

import json

import pytest

from rllm.cli.dataset import _split_train_val
from rllm.eval.curation import CurationConfig, CurationError, _assistant_signature, curate
from rllm.eval.episode_store import EvalEpisodeStore
from rllm.eval.results import EvalItem, EvalResult
from rllm.types import Episode, Step, Trajectory


def _episode(user: str, assistant: str, name: str = "default") -> dict:
    return _episode_messages(
        [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        name=name,
    )


def _episode_messages(messages: list[dict], name: str = "default") -> dict:
    return {
        "trajectories": [
            {
                "name": name,
                "steps": [{"chat_completions": messages}],
            }
        ]
    }


def _write_message_run(run_dir, *, attempts, rollouts, dataset_name: str = "bench"):
    """Build a run dir with arbitrary chat_completions message lists.

    ``rollouts`` is a list of (task_idx, attempt, score, is_correct, messages).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = run_dir / "episodes"
    episodes_dir.mkdir()

    items = []
    for task_idx, attempt, score, is_correct, messages in rollouts:
        items.append(EvalItem(idx=task_idx, attempt=attempt, reward=score, is_correct=is_correct, signals={"accuracy": score}))
        eval_idx = task_idx * attempts + attempt
        (episodes_dir / f"episode_{eval_idx:06d}_t{task_idx}.json").write_text(json.dumps(_episode_messages(messages)))

    result = EvalResult.from_items(dataset_name, "model", "agent", items, attempts=attempts)
    result.save(str(run_dir / "results.json"))
    return run_dir


def _write_run(run_dir, *, attempts, rollouts, dataset_name: str = "bench"):
    """Build a run dir in the on-disk eval format.

    ``rollouts`` is a list of (task_idx, attempt, is_correct, assistant_text).
    """
    msg_rollouts = [
        (
            task_idx,
            attempt,
            1.0 if is_correct else 0.0,
            is_correct,
            [{"role": "user", "content": f"question {task_idx}"}, {"role": "assistant", "content": assistant}],
        )
        for task_idx, attempt, is_correct, assistant in rollouts
    ]
    return _write_message_run(run_dir, attempts=attempts, rollouts=msg_rollouts, dataset_name=dataset_name)


@pytest.fixture
def run_dir(tmp_path):
    # t0: both wrong (avg=0, unsolved); t1: 1/2 (avg=0.5); t2: 2/2 (avg=1.0)
    return _write_run(
        tmp_path / "run1",
        attempts=2,
        rollouts=[
            (0, 0, False, "wrong a"),
            (0, 1, False, "wrong b"),
            (1, 0, True, "t1 correct"),
            (1, 1, False, "t1 wrong"),
            (2, 0, True, "t2 correct short"),
            (2, 1, True, "t2 correct much longer answer"),
        ],
    )


def test_default_solved_correct(run_dir):
    rows, stats = curate([run_dir], CurationConfig())  # filter=solved, select=correct
    assert stats.tasks_total == 3
    assert stats.tasks_kept == 2  # t1, t2 (t0 unsolved)
    # t1 → 1 correct, t2 → 2 correct
    assert stats.rows_emitted == 3
    task_ids = sorted(r["task_id"] for r in rows)
    assert task_ids == ["t1", "t2", "t2"]
    for r in rows:
        assert r["messages"][0]["role"] == "user"
        assert r["messages"][-1]["role"] == "assistant"
        assert r["source_run"] == "run1"


def test_difficulty_band_filter(run_dir):
    rows, stats = curate([run_dir], CurationConfig(filter_expr="0 < avg < 1"))
    assert stats.tasks_kept == 1  # only t1
    assert {r["task_id"] for r in rows} == {"t1"}


def test_select_best_caps_one_per_task(run_dir):
    rows, _ = curate([run_dir], CurationConfig(select="best"))
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r)
    assert all(len(v) == 1 for v in by_task.values())


def test_max_per_task(run_dir):
    rows, _ = curate([run_dir], CurationConfig(max_per_task=1))
    assert len(rows) == 2  # one each from t1, t2


def test_select_shortest(run_dir):
    rows, _ = curate([run_dir], CurationConfig(filter_expr="avg == 1", select="shortest", max_per_task=1))
    # only t2 has avg==1; shortest of its two correct answers
    assert len(rows) == 1
    assert rows[0]["messages"][-1]["content"] == "t2 correct short"


def test_select_all_includes_failures(run_dir):
    rows, _ = curate([run_dir], CurationConfig(filter_expr="solved", select="all"))
    # t1 (2 attempts) + t2 (2 attempts) = 4, including the t1 failure
    assert len(rows) == 4
    contents = {r["messages"][-1]["content"] for r in rows}
    assert "t1 wrong" in contents


def test_pass_at_k_filter(run_dir):
    # pass@2 == 1.0 for any task with >=1 success
    rows, stats = curate([run_dir], CurationConfig(filter_expr="pass@2 >= 1"))
    assert stats.tasks_kept == 2


def test_dedup(tmp_path):
    rd = _write_run(
        tmp_path / "dup",
        attempts=2,
        rollouts=[
            (0, 0, True, "identical answer"),
            (0, 1, True, "identical answer"),
        ],
    )
    rows, stats = curate([rd], CurationConfig(dedup=True))
    assert stats.rows_deduped == 1
    assert len(rows) == 1


def test_multi_run_pooling(tmp_path):
    # Same task t0 across two runs: each has 1/1 correct -> pooled n=2, n_correct=2.
    r1 = _write_run(tmp_path / "a", attempts=1, rollouts=[(0, 0, True, "ans from run a")])
    r2 = _write_run(tmp_path / "b", attempts=1, rollouts=[(0, 0, True, "ans from run b")])
    rows, stats = curate([r1, r2], CurationConfig())
    assert stats.tasks_total == 1  # pooled by task_id "t0"
    assert stats.attempts_total == 2
    assert len(rows) == 2  # both correct trajectories kept


def test_metric_reward_with_min_reward(tmp_path):
    rd = _write_run(
        tmp_path / "m",
        attempts=2,
        rollouts=[
            (0, 0, True, "good"),
            (0, 1, False, "bad"),
        ],
    )
    # metric=reward, keep tasks with avg>0, select trajectories with reward>=1.0
    rows, _ = curate([rd], CurationConfig(metric="reward", filter_expr="avg > 0", min_reward=1.0))
    assert len(rows) == 1
    assert rows[0]["messages"][-1]["content"] == "good"


def test_skips_missing_messages(tmp_path):
    rd = tmp_path / "empty"
    rd.mkdir()
    (rd / "episodes").mkdir()
    # correct item but no episode file written -> skipped
    items = [EvalItem(idx=0, attempt=0, reward=1.0, is_correct=True, signals={})]
    EvalResult.from_items("b", "m", "a", items, attempts=1).save(str(rd / "results.json"))
    rows, stats = curate([rd], CurationConfig())
    assert rows == []
    assert stats.rows_skipped_no_messages == 1


def test_unknown_run_dir_raises(tmp_path):
    with pytest.raises(CurationError):
        curate([tmp_path / "does-not-exist"], CurationConfig())


def test_named_trajectory(tmp_path):
    rd = tmp_path / "named"
    rd.mkdir()
    (rd / "episodes").mkdir()
    items = [EvalItem(idx=0, attempt=0, reward=1.0, is_correct=True, signals={})]
    EvalResult.from_items("b", "m", "a", items, attempts=1).save(str(rd / "results.json"))
    ep = _episode("q", "from named traj", name="planner")
    (rd / "episodes" / "episode_000000_t0.json").write_text(json.dumps(ep))

    # default (first trajectory) finds it
    rows, _ = curate([rd], CurationConfig())
    assert len(rows) == 1
    # explicit matching name finds it
    rows, _ = curate([rd], CurationConfig(trajectory="planner"))
    assert len(rows) == 1
    # non-matching name -> skipped
    rows, stats = curate([rd], CurationConfig(trajectory="nope"))
    assert rows == []


def test_dedup_scoped_per_task_preserves_distinct_tasks_with_same_answer(tmp_path):
    rd = _write_run(
        tmp_path / "mcq",
        attempts=2,
        rollouts=[
            (0, 0, True, "A"),
            (0, 1, True, "A"),  # duplicate within t0 -> deduped
            (1, 0, True, "A"),  # distinct task t1 with same short answer -> kept
            (2, 0, True, "A"),  # distinct task t2 with same short answer -> kept
        ],
    )
    rows, stats = curate([rd], CurationConfig(dedup=True))
    assert stats.rows_deduped == 1
    assert sorted(r["task_id"] for r in rows) == ["t0", "t1", "t2"]


def test_dedup_pools_identical_answers_for_same_task_across_runs(tmp_path):
    r1 = _write_run(tmp_path / "run_a", attempts=1, rollouts=[(0, 0, True, "same"), (1, 0, True, "same")])
    r2 = _write_run(tmp_path / "run_b", attempts=1, rollouts=[(0, 0, True, "same"), (1, 0, True, "other")])
    rows, stats = curate([r1, r2], CurationConfig(dedup=True))
    assert stats.rows_deduped == 1
    assert sorted((r["task_id"], r["messages"][-1]["content"]) for r in rows) == [
        ("t0", "same"),
        ("t1", "other"),
        ("t1", "same"),
    ]


def test_dedup_distinguishes_tool_calling_trajectories_and_ignores_call_ids(tmp_path):
    call_read_1 = [{"id": "call_aaa", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]
    call_read_2 = [{"id": "call_zzz", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]
    call_read_other_arg = [{"id": "call_ccc", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}]
    call_bash = [{"id": "call_bbb", "type": "function", "function": {"name": "run_bash", "arguments": '{"cmd": "pytest"}'}}]

    rd = _write_message_run(
        tmp_path / "tools",
        attempts=4,
        rollouts=[
            (
                0,
                0,
                1.0,
                True,
                [
                    {"role": "user", "content": "fix bug"},
                    {"role": "assistant", "content": "", "tool_calls": call_read_1},
                    {"role": "tool", "tool_call_id": "call_aaa", "content": "ok"},
                    {"role": "assistant", "content": "fixed"},
                ],
            ),
            # Same intermediate tool call (different server call id) + same final text -> deduped
            (
                0,
                1,
                1.0,
                True,
                [
                    {"role": "user", "content": "fix bug"},
                    {"role": "assistant", "content": "", "tool_calls": call_read_2},
                    {"role": "tool", "tool_call_id": "call_zzz", "content": "ok"},
                    {"role": "assistant", "content": "fixed"},
                ],
            ),
            # Same tool name + same final text, different arguments -> kept
            (
                0,
                2,
                1.0,
                True,
                [
                    {"role": "user", "content": "fix bug"},
                    {"role": "assistant", "content": "", "tool_calls": call_read_other_arg},
                    {"role": "tool", "tool_call_id": "call_ccc", "content": "ok"},
                    {"role": "assistant", "content": "fixed"},
                ],
            ),
            # Different tool name + same final text -> kept
            (
                0,
                3,
                1.0,
                True,
                [
                    {"role": "user", "content": "fix bug"},
                    {"role": "assistant", "content": "", "tool_calls": call_bash},
                    {"role": "tool", "tool_call_id": "call_bbb", "content": "ok"},
                    {"role": "assistant", "content": "fixed"},
                ],
            ),
        ],
    )
    rows, stats = curate([rd], CurationConfig(dedup=True))
    assert stats.rows_deduped == 1
    assert len(rows) == 3
    # Emitted messages must retain original server call IDs (no in-place mutation).
    assert rows[0]["messages"][1]["tool_calls"][0]["id"] == "call_aaa"
    tool_calls_kept = [(r["messages"][1]["tool_calls"][0]["function"]["name"], r["messages"][1]["tool_calls"][0]["function"]["arguments"]) for r in rows]
    assert tool_calls_kept == [
        ("read_file", '{"path": "a.py"}'),
        ("read_file", '{"path": "b.py"}'),
        ("run_bash", '{"cmd": "pytest"}'),
    ]


def test_dedup_preserves_nested_id_in_tool_call_arguments_and_assistant_name(tmp_path):
    rd = _write_message_run(
        tmp_path / "simple_tools",
        attempts=4,
        rollouts=[
            # Simplified ToolCall.to_dict() format: nested "id" inside arguments must NOT be stripped
            (0, 0, 1.0, True, [{"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": [{"name": "get_user", "arguments": {"id": 1}}]}]),
            (0, 1, 1.0, True, [{"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": [{"name": "get_user", "arguments": {"id": 2}}]}]),
            # Distinct assistant names stay separate even with identical content
            (0, 2, 1.0, True, [{"role": "user", "content": "u"}, {"role": "assistant", "name": "planner", "content": "go"}]),
            (0, 3, 1.0, True, [{"role": "user", "content": "u"}, {"role": "assistant", "name": "coder", "content": "go"}]),
        ],
    )
    rows, stats = curate([rd], CurationConfig(dedup=True))
    assert stats.rows_deduped == 0
    assert len(rows) == 4


def test_dedup_normalizes_empty_tool_calls_and_avoids_delimiter_or_type_collisions(tmp_path):
    multimodal = [{"type": "text", "text": "hi"}]
    multimodal_reordered = [{"text": "hi", "type": "text"}]
    rd = _write_message_run(
        tmp_path / "edge",
        attempts=7,
        rollouts=[
            # Omitted tool_calls vs empty list [] are equivalent
            (0, 0, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "done"}]),
            (0, 1, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "done", "tool_calls": []}]),
            # Single-turn with NUL byte must not collide with 2-turn assistant sequence
            (0, 2, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a\x00b"}]),
            (
                0,
                3,
                1.0,
                True,
                [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "a"},
                    {"role": "user", "content": "next"},
                    {"role": "assistant", "content": "b"},
                ],
            ),
            # Multimodal list content matches reordered dict keys, but must NOT collide with stringified list
            (0, 4, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": multimodal}]),
            (0, 5, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": multimodal_reordered}]),
            (0, 6, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": str(multimodal)}]),
        ],
    )
    rows, stats = curate([rd], CurationConfig(dedup=True))
    assert stats.rows_deduped == 2
    assert [r["attempt"] for r in rows] == [0, 2, 3, 4, 6]

    # Direct signature normalization: content=None == "", name="" == omitted, unpaired surrogates safe
    assert _assistant_signature([{"role": "assistant", "content": None}]) == _assistant_signature([{"role": "assistant", "content": ""}])
    assert _assistant_signature([{"role": "assistant", "content": "x", "name": ""}]) == _assistant_signature([{"role": "assistant", "content": "x"}])
    assert len(_assistant_signature([{"role": "assistant", "content": "bad\ud800surrogate"}])) == 64


def test_dedup_applies_before_max_per_task_for_best_n_and_shortest(tmp_path):
    # Score order (1.0, 1.0, 0.9, 0.8) differs from length order ("dup" < "brief" < "very long high score answer")
    # so best-n and shortest must emit distinct second rows while both skipping the duplicate.
    rd = _write_message_run(
        tmp_path / "cap",
        attempts=4,
        rollouts=[
            (0, 0, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "dup"}]),
            (0, 1, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "dup"}]),
            (0, 2, 0.9, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "very long high score answer"}]),
            (0, 3, 0.8, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "brief"}]),
        ],
    )
    best_rows, best_stats = curate([rd], CurationConfig(metric="reward", select="best-n", max_per_task=2, dedup=True))
    assert best_stats.rows_deduped == 1
    assert [r["messages"][-1]["content"] for r in best_rows] == ["dup", "very long high score answer"]

    short_rows, short_stats = curate([rd], CurationConfig(metric="reward", select="shortest", max_per_task=2, dedup=True))
    assert short_stats.rows_deduped == 1
    assert [r["messages"][-1]["content"] for r in short_rows] == ["dup", "brief"]


def test_dedup_with_select_all_select_best_and_missing_messages(tmp_path):
    rd = _write_message_run(
        tmp_path / "modes",
        attempts=3,
        rollouts=[
            (0, 0, 1.0, True, [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "ans"}]),
            (0, 1, 0.0, False, [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "ans"}]),
            (0, 2, 0.0, False, [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "wrong"}]),
            (1, 0, 1.0, True, [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "ans"}]),
            (1, 1, 0.0, False, [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "wrong"}]),
        ],
    )
    # select="all" + dedup=True keeps higher-scoring attempt over duplicate failure within t0,
    # while keeping identical failure on t1.
    all_rows, all_stats = curate([rd], CurationConfig(metric="reward", select="all", dedup=True))
    assert all_stats.rows_deduped == 1
    assert len(all_rows) == 4
    t0_ans = [r for r in all_rows if r["task_id"] == "t0" and r["messages"][-1]["content"] == "ans"]
    assert len(t0_ans) == 1 and t0_ans[0]["score"] == 1.0

    # select="best" + dedup=True keeps both tasks even when their best answers match.
    best_rows, best_stats = curate([rd], CurationConfig(select="best", dedup=True))
    assert best_stats.rows_deduped == 0
    assert sorted(r["task_id"] for r in best_rows) == ["t0", "t1"]

    # Empty trajectory on attempt 0 + "a" on attempt 1 + duplicate "a" on attempt 2 + distinct "b" on attempt 3 with max_per_task=2
    rd_miss = _write_message_run(
        tmp_path / "miss",
        attempts=4,
        rollouts=[
            (0, 1, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]),
            (0, 2, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]),
            (0, 3, 1.0, True, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "b"}]),
        ],
    )
    # Write an empty trajectory for attempt 0 so _load_messages returns None (skipped, does not consume max_per_task).
    (rd_miss / "episodes" / "episode_000000_t0.json").write_text(json.dumps({"trajectories": []}))
    res = EvalResult.load(str(rd_miss / "results.json"))
    res.items.insert(0, EvalItem(idx=0, attempt=0, reward=1.0, is_correct=True, signals={"accuracy": 1.0}))
    res.save(str(rd_miss / "results.json"))
    miss_rows, miss_stats = curate([rd_miss], CurationConfig(max_per_task=2, dedup=True))
    assert miss_stats.rows_skipped_no_messages == 1
    assert miss_stats.rows_deduped == 1
    assert [r["messages"][-1]["content"] for r in miss_rows] == ["a", "b"]


def test_episode_store_and_legacy_attempt_suffixed_runs_dedup_properly(tmp_path):
    # 1. Real EvalEpisodeStore.write() with dict episode.task + id="<task_id>:<rollout_idx>"
    store_dir = tmp_path / "real_store"
    store = EvalEpisodeStore(store_dir)
    items = []
    for attempt in range(2):
        ep = Episode(
            id=f"regex-log:{attempt}",
            task={"question": "parse logs"},
            is_correct=True,
            trajectories=[
                Trajectory(
                    name="default",
                    reward=1.0,
                    steps=[
                        Step(
                            chat_completions=[
                                {"role": "user", "content": "parse logs"},
                                {"role": "assistant", "content": "done"},
                            ]
                        )
                    ],
                )
            ],
        )
        p = store.write(attempt, ep)
        assert p.name == f"episode_{attempt:06d}_regex-log.json"
        items.append(EvalItem(idx=0, attempt=attempt, reward=1.0, is_correct=True, signals={"accuracy": 1.0}))
    EvalResult.from_items("bench", "model", "agent", items, attempts=2).save(str(store_dir / "results.json"))
    rows, stats = curate([store_dir], CurationConfig(dedup=True))
    assert stats.tasks_total == 1
    assert stats.rows_deduped == 1
    assert len(rows) == 1

    # 2. Legacy on-disk multi-attempt run with _<attempt> filename suffix still groups & dedups
    legacy_dir = tmp_path / "legacy_run"
    (legacy_dir / "episodes").mkdir(parents=True)
    for attempt in range(2):
        (legacy_dir / "episodes" / f"episode_{attempt:06d}_regex-log_{attempt}.json").write_text(json.dumps(_episode("parse logs", "done")))
    EvalResult.from_items("bench", "model", "agent", items, attempts=2).save(str(legacy_dir / "results.json"))
    legacy_rows, legacy_stats = curate([legacy_dir], CurationConfig(dedup=True))
    assert legacy_stats.tasks_total == 1
    assert legacy_stats.rows_deduped == 1
    assert len(legacy_rows) == 1
    assert legacy_rows[0]["task_id"] == "regex-log"

    # 3. Real task IDs ending in "_0" and non-numeric colon episode IDs must not be stripped/collapsed
    literal_dir = tmp_path / "literal_zero"
    literal_store = EvalEpisodeStore(literal_dir)
    for attempt in range(2):
        ep = Episode(
            id=f"prob_0:{attempt}",
            task={"question": "q"},
            is_correct=True,
            trajectories=[Trajectory(name="default", reward=1.0, steps=[Step(chat_completions=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "ok"}])])],
        )
        p = literal_store.write(attempt, ep)
        assert p.name == f"episode_{attempt:06d}_prob_0.json"
    EvalResult.from_items("bench", "model", "agent", items, attempts=2).save(str(literal_dir / "results.json"))
    lit_rows, lit_stats = curate([literal_dir], CurationConfig(dedup=True))
    assert lit_stats.rows_deduped == 1
    assert lit_rows[0]["task_id"] == "prob_0"

    assert literal_store.episode_path(0, Episode(id="suite:task_a")).name == "episode_000000_suite_task_a.json"
    assert literal_store.episode_path(1, Episode(id="suite:task_b")).name == "episode_000001_suite_task_b.json"


def test_dedup_and_split_train_val_do_not_collide_same_task_id_across_benchmarks(tmp_path):
    r_gsm = _write_run(tmp_path / "gsm8k", attempts=1, rollouts=[(0, 0, True, "42")], dataset_name="gsm8k")
    r_math = _write_run(tmp_path / "math500", attempts=1, rollouts=[(0, 0, True, "42")], dataset_name="math500")
    rows, stats = curate([r_gsm, r_math], CurationConfig(dedup=True))
    assert stats.tasks_total == 2
    assert stats.rows_deduped == 0
    assert sorted(r["source_run"] for r in rows) == ["gsm8k", "math500"]
    assert sorted(r["source_dataset"] for r in rows) == ["gsm8k", "math500"]

    # _split_train_val must treat ("gsm8k", "t0") and ("math500", "t0") as distinct tasks
    train_rows, val_rows = _split_train_val(rows, val_fraction=0.5, seed=0)
    assert len(train_rows) == 1
    assert len(val_rows) == 1

    # Same-benchmark multi-run pooling keeps sibling attempts in the same split (no leakage)
    r_a = _write_run(tmp_path / "run_a", attempts=1, rollouts=[(0, 0, True, "a0"), (1, 0, True, "a1")], dataset_name="gsm8k")
    r_b = _write_run(tmp_path / "run_b", attempts=1, rollouts=[(0, 0, True, "b0"), (1, 0, True, "b1")], dataset_name="gsm8k")
    pooled_rows, _ = curate([r_a, r_b], CurationConfig(dedup=True))
    p_train, p_val = _split_train_val(pooled_rows, val_fraction=0.5, seed=0)
    assert len(p_train) == 2 and len(p_val) == 2
    assert {r["task_id"] for r in p_train}.isdisjoint({r["task_id"] for r in p_val})
