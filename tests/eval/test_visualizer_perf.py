"""Equivalence, edge-case, and HTTP route tests for rllm.eval.visualizer optimizations."""

from __future__ import annotations

import json
import os
import random
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

from rllm.eval.visualizer import (
    _build_episode_index,
    _make_handler,
    _parse_run_timestamp,
    _preview,
    _render_html,
    _scan_runs,
)


def _ref_preview(value, limit: int = 140) -> str:
    if value is None:
        return ""
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    s = " ".join(s.split())
    return s[: limit - 1] + "…" if len(s) > limit else s


class TestPreviewEquivalence:
    def test_preview_non_string_and_none(self):
        assert _preview(None) == ""
        assert _preview({"a": 1, "b": [2, 3]}) == '{"a": 1, "b": [2, 3]}'
        assert _preview(12345) == "12345"
        assert _preview({1, 2}) == _ref_preview({1, 2})

    def test_preview_boundary_and_long_inputs(self):
        cases = [
            "",
            "   \t\n\r  ",
            "a" * 140,
            "a" * 140 + "   ",
            "a" * 140 + " b",
            "a" * 141,
            "   " + "a" * 140 + "   ",
            "   " + "a" * 140 + " b",
            "x" * 5000,
            "x" * 5000 + "\n",
            "\u00a0" + "x" * 500,
            "a" * 140 + "\u00a0",
            "a" * 140 + "\u00a0b",
            "  leading   whitespace\t\n" + ("token   " * 500),
        ]
        for s in cases:
            for lim in (1, 2, 10, 139, 140, 141):
                assert _preview(s, lim) == _ref_preview(s, lim)

    def test_preview_randomized_fuzz(self):
        rng = random.Random(2027)
        alphabet = ["a", "b", " ", "  ", "\t", "\n", "\r", "\x0b", "\x0c", "\u00a0", "\u2003", "中", "…"]
        for _ in range(5000):
            lim = rng.choice([1, 2, 3, 5, 15, 140])
            length = rng.randint(0, lim + 40)
            s = "".join(rng.choice(alphabet) for _ in range(length))
            assert _preview(s, lim) == _ref_preview(s, lim)


class TestScanRunsAndIndex:
    def test_scan_runs_missing_and_non_dir(self, tmp_path):
        assert _scan_runs(tmp_path / "missing") == []
        f = tmp_path / "file.txt"
        f.write_text("hi", encoding="utf-8")
        assert _scan_runs(f) == []

    def test_scan_runs_modern_legacy_incomplete_and_noise(self, tmp_path):
        # Modern run with results.json + meta.json + noise files
        r1 = tmp_path / "math_eval_20270101_120000"
        (r1 / "episodes").mkdir(parents=True)
        (r1 / "episodes" / "episode_000000_t0.json").write_text("{}", encoding="utf-8")
        (r1 / "episodes" / "episode_000001_t1.json").write_text("{}", encoding="utf-8")
        (r1 / "episodes" / "ignore.json").write_text("{}", encoding="utf-8")
        (r1 / "episodes" / "episode_000002_t2.txt").write_text("x", encoding="utf-8")
        (r1 / "meta.json").write_text(json.dumps({"split": "test", "benchmark": "fallback"}), encoding="utf-8")
        (r1 / "results.json").write_text(
            json.dumps({"dataset_name": "math", "model": "m1", "agent": "a1", "score": 0.5, "correct": 1, "total": 2, "errors": 0}),
            encoding="utf-8",
        )

        # Legacy run (sibling <run_id>.json, no results.json, timestamp from mtime)
        r2 = tmp_path / "legacy_run"
        (r2 / "episodes").mkdir(parents=True)
        (r2 / "episodes" / "episode_000000_t0.json").write_text("{}", encoding="utf-8")
        os.utime(r2, (1700000000, 1700000000))
        (tmp_path / "legacy_run.json").write_text(
            json.dumps({"dataset_name": "legacy_ds", "model": "m2", "agent": "a2", "score": 1.0, "correct": 1, "total": 1, "errors": 0}),
            encoding="utf-8",
        )

        # Incomplete run (episodes dir exists, no results.json, malformed meta.json)
        r3 = tmp_path / "incomplete_20270102_080000"
        (r3 / "episodes").mkdir(parents=True)
        (r3 / "meta.json").write_text("{corrupt", encoding="utf-8")

        # Non-run directory (no episodes/ subdir) and plain file -> ignored
        (tmp_path / "not_a_run").mkdir()
        (tmp_path / "plain.json").write_text("{}", encoding="utf-8")

        runs = _scan_runs(tmp_path)
        assert [r["id"] for r in runs] == ["incomplete_20270102_080000", "math_eval_20270101_120000", "legacy_run"]

        by_id = {r["id"]: r for r in runs}
        assert by_id["math_eval_20270101_120000"]["n_episodes"] == 2
        assert by_id["math_eval_20270101_120000"]["split"] == "test"
        assert by_id["math_eval_20270101_120000"]["timestamp"] == "20270101_120000"
        assert by_id["math_eval_20270101_120000"]["created_at"] == "2027-01-01T12:00:00+00:00"
        assert by_id["math_eval_20270101_120000"]["status"] == "completed"

        assert by_id["legacy_run"]["n_episodes"] == 1
        assert by_id["legacy_run"]["benchmark"] == "legacy_ds"
        assert by_id["legacy_run"]["status"] == "completed"

        assert by_id["incomplete_20270102_080000"]["n_episodes"] == 0
        assert by_id["incomplete_20270102_080000"]["status"] == "incomplete"
        assert by_id["incomplete_20270102_080000"]["benchmark"] == "—"

    def test_build_episode_index_matches_semantics(self, tmp_path):
        assert _build_episode_index(tmp_path / "missing") == []

        ep_dir = tmp_path / "episodes"
        ep_dir.mkdir()
        (ep_dir / "episode_000000_t0.json").write_text(
            json.dumps(
                {
                    "eval_idx": 0,
                    "is_correct": True,
                    "termination_reason": "env_done",
                    "task": {"id": "t0", "instruction": "  " + "word " * 100},
                    "trajectories": [
                        {"steps": [{}, {}, {}], "reward": 1.0},
                        {"steps": [{}], "reward": 0.5},
                        {"steps": None, "reward": None},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (ep_dir / "episode_000001_t1.json").write_text(
            json.dumps({"eval_idx": 1, "is_correct": False, "task": "non-dict-task", "trajectories": []}),
            encoding="utf-8",
        )
        (ep_dir / "episode_000002_bad.json").write_text("{broken", encoding="utf-8")
        (ep_dir / "other.json").write_text("{}", encoding="utf-8")

        idx = _build_episode_index(ep_dir)
        assert len(idx) == 2
        assert idx[0]["filename"] == "episode_000000_t0.json"
        assert idx[0]["task_id"] == "t0"
        assert idx[0]["n_trajectories"] == 3
        assert idx[0]["n_steps"] == 4
        assert idx[0]["reward"] == pytest.approx(0.75)
        assert idx[0]["instruction_preview"] == _ref_preview("  " + "word " * 100)

        assert idx[1]["filename"] == "episode_000001_t1.json"
        assert idx[1]["task_id"] is None
        assert idx[1]["n_trajectories"] == 0
        assert idx[1]["n_steps"] == 0
        assert idx[1]["reward"] is None
        assert idx[1]["instruction_preview"] == ""


class TestVisualizerHttpRoutes:
    def test_http_endpoints_and_security(self, tmp_path):
        run_dir = tmp_path / "run_20270101_000000"
        ep_dir = run_dir / "episodes"
        ep_dir.mkdir(parents=True)
        ep_payload = {"eval_idx": 0, "is_correct": True, "task": {"id": "t0", "instruction": "hello   world"}, "trajectories": [{"steps": [{}], "reward": 1.0}]}
        (ep_dir / "episode_000000_t0.json").write_text(json.dumps(ep_payload), encoding="utf-8")

        handler_cls = _make_handler(tmp_path, lambda: _render_html(tmp_path, _scan_runs(tmp_path), "run_20270101_000000"))
        server = HTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/") as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                assert "rLLM Episode Viewer" in html
                assert "run_20270101_000000" in html

            with urllib.request.urlopen(f"{base}/api/runs") as resp:
                assert resp.status == 200
                runs = json.loads(resp.read().decode("utf-8"))
                assert len(runs) == 1
                assert runs[0]["n_episodes"] == 1

            with urllib.request.urlopen(f"{base}/api/runs/run_20270101_000000/index") as resp:
                assert resp.status == 200
                idx = json.loads(resp.read().decode("utf-8"))
                assert len(idx) == 1
                assert idx[0]["task_id"] == "t0"

            with urllib.request.urlopen(f"{base}/api/runs/run_20270101_000000/episodes/episode_000000_t0.json") as resp:
                assert resp.status == 200
                ep = json.loads(resp.read().decode("utf-8"))
                assert ep["eval_idx"] == 0

            for bad_url, expected_code in [
                ("/api/runs/bad$id/index", 400),
                ("/api/runs/run_20270101_000000/episodes/evil.txt", 400),
                ("/api/runs/run_20270101_000000/episodes/episode_999.json", 404),
                ("/api/runs/missing_run/index", 404),
                ("/nonexistent", 404),
            ]:
                with pytest.raises(urllib.error.HTTPError) as exc_info:
                    urllib.request.urlopen(f"{base}{bad_url}")
                assert exc_info.value.code == expected_code
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_parse_run_timestamp(self):
        assert _parse_run_timestamp("bench_20270102_153045") == "2027-01-02T15:30:45+00:00"
        assert _parse_run_timestamp("bench_20279999_999999") is None
        assert _parse_run_timestamp("no_timestamp") is None
