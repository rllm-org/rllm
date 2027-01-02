"""Curate eval trajectories into SFT datasets.

Reads one or more ``rllm eval`` run directories, groups the per-rollout results
by task (pooling attempts across runs), filters tasks by an aggregate-metric
expression (see :mod:`rllm.eval.filter_dsl`), selects which trajectories to keep
per surviving task, and emits ``{"messages": [...]}`` rows ready for
:meth:`rllm.data.DatasetRegistry.register_dataset`.

This is the engine behind ``rllm dataset from-eval``. It is pure and
GPU-free — everything works off the JSON a run dir already contains:

    <run_dir>/
        results.json                       # EvalResult: per-rollout items + attempts
        episodes/episode_NNNNNN_<task>.json # full Episode (trajectories → steps → chat_completions)

Filtering and reward/correctness-based selection run off the lightweight
``results.json`` items; only the chosen episodes are deserialized.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from rllm import paths
from rllm.eval.filter_dsl import FilterError, compile_filter
from rllm.eval.results import EvalResult, _pass_at_k

# Per-task trajectory selection strategies.
SELECT_STRATEGIES = ("correct", "best", "best-n", "shortest", "all")

# episode_000123_<task_id>.json
_EP_RE = re.compile(r"^episode_(\d+)_(.*)\.json$")


class CurationError(Exception):
    """Raised for unresolvable run dirs or invalid curation configuration."""


# ---------------------------------------------------------------------------
# Config / stats
# ---------------------------------------------------------------------------


@dataclass
class CurationConfig:
    """Knobs for :func:`curate`. Mirrors the ``rllm dataset from-eval`` flags."""

    metric: str = "is_correct"  # what avg/best/worst aggregate: is_correct | reward | <signal name>
    filter_expr: str = "solved"  # task-level boolean over aggregates (filter_dsl)
    select: str = "correct"  # correct | best | best-n | shortest | all
    max_per_task: int | None = None
    min_reward: float | None = None  # passing predicate; None → use is_correct
    dedup: bool = False  # drop duplicate assistant solutions per task
    trajectory: str | None = None  # named trajectory to extract; None → first

    def validate(self) -> None:
        if self.select not in SELECT_STRATEGIES:
            raise CurationError(f"Unknown --select {self.select!r}. Choose from: {', '.join(SELECT_STRATEGIES)}.")
        if self.max_per_task is not None and self.max_per_task < 1:
            raise CurationError("--max-per-task must be >= 1.")
        if self.select == "best-n" and self.max_per_task is None:
            raise CurationError("--select best-n requires --max-per-task N.")


@dataclass
class CurationStats:
    """Summary of a curation pass, for reporting / ``--dry-run``."""

    runs: int = 0
    tasks_total: int = 0
    tasks_kept: int = 0
    attempts_total: int = 0
    rows_emitted: int = 0
    rows_skipped_no_messages: int = 0
    rows_deduped: int = 0


# ---------------------------------------------------------------------------
# Internal data model
# ---------------------------------------------------------------------------


@dataclass
class _AttemptRef:
    run_id: str
    eval_idx: int
    attempt: int
    score: float  # value of the chosen metric for this attempt
    is_correct: bool
    reward: float
    signals: dict
    error: str | None
    episode_path: Path | None


@dataclass
class AttemptGroup:
    """One task's pooled attempts, with the aggregates the filter DSL reads."""

    task_id: str
    metric: str
    dataset_name: str = ""
    attempts: list[_AttemptRef] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.attempts)

    @property
    def n_correct(self) -> int:
        return sum(1 for a in self.attempts if a.is_correct)

    @property
    def solved(self) -> bool:
        return self.n_correct > 0

    @property
    def _scores(self) -> list[float]:
        return [a.score for a in self.attempts]

    @property
    def avg(self) -> float:
        return mean(self._scores) if self.attempts else 0.0

    @property
    def best(self) -> float:
        return max(self._scores) if self.attempts else 0.0

    @property
    def worst(self) -> float:
        return min(self._scores) if self.attempts else 0.0

    def _at(self, name: str, k: int) -> float:
        """Accessor for ``name@k`` filter forms."""
        if name == "pass":
            return _pass_at_k([(self.n, self.n_correct)], k)
        if name == "avg":  # avg is k-invariant; @k is cosmetic
            return self.avg
        if name == "best":
            return self.best
        if name == "worst":
            return self.worst
        raise FilterError(f"Unknown metric {name!r} in '{name}@{k}'. Use pass@k, avg@k, best@k, or worst@k.")

    def filter_namespace(self) -> dict:
        return {
            "avg": self.avg,
            "best": self.best,
            "worst": self.worst,
            "solved": self.solved,
            "n": self.n,
            "n_correct": self.n_correct,
            "_at": self._at,
        }


@dataclass
class _RunData:
    run_id: str
    run_dir: Path
    dataset_name: str
    attempts: int
    items: list  # list[EvalItem]
    episodes: dict[int, tuple[Path, str]]  # eval_idx -> (path, task_id)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _resolve_run_dir(ref: str | Path) -> Path:
    """Resolve a run reference to a directory containing ``results.json``.

    Accepts a path to a run dir, or a bare ``run_id`` under
    ``~/.rllm/eval_results/``.
    """
    p = Path(ref).expanduser()
    if (p / "results.json").is_file():
        return p
    cand = Path(paths.eval_results_dir()) / str(ref)
    if (cand / "results.json").is_file():
        return cand
    raise CurationError(f"No eval run found at {ref!r} (looked for results.json in {p} and {cand}).")


def _index_episodes(episodes_dir: Path) -> dict[int, tuple[Path, str]]:
    out: dict[int, tuple[Path, str]] = {}
    if not episodes_dir.is_dir():
        return out
    for f in episodes_dir.iterdir():
        m = _EP_RE.match(f.name)
        if m:
            out[int(m.group(1))] = (f, m.group(2))
    return out


def _load_run(ref: str | Path) -> _RunData:
    run_dir = _resolve_run_dir(ref)
    result = EvalResult.load(str(run_dir / "results.json"))
    attempts = max(1, int(result.attempts or 1))
    episodes = _index_episodes(run_dir / "episodes")
    return _RunData(
        run_id=run_dir.name,
        run_dir=run_dir,
        dataset_name=result.dataset_name,
        attempts=attempts,
        items=list(result.items),
        episodes=episodes,
    )


def _metric_value(item, metric: str) -> float:
    if metric in ("is_correct", "correct"):
        return 1.0 if item.is_correct else 0.0
    if metric == "reward":
        return float(item.reward or 0.0)
    return float((item.signals or {}).get(metric, 0.0))


def _resolve_legacy_attempt_task_ids(run: _RunData) -> dict[int, str]:
    """Recover base task_ids for legacy runs whose episode filenames carry ``_<attempt>``.

    Older runs sanitized ``episode.id`` (``<task_id>:<attempt>``) into
    ``episode_NNNNNN_<task_id>_<attempt>.json``. We only strip when ``attempts > 1``
    and at least two distinct attempts of the same ``item.idx`` end with their own
    ``_<attempt>`` suffix and share the same non-empty prefix, avoiding false
    stripping on tasks legitimately ending in ``_0``.
    """
    if run.attempts <= 1:
        return {}

    by_idx: dict[int, dict[int, str]] = {}
    for item in run.items:
        eval_idx = item.idx * run.attempts + item.attempt
        ep = run.episodes.get(eval_idx)
        if ep is not None:
            by_idx.setdefault(item.idx, {})[item.attempt] = ep[1]

    resolved: dict[int, str] = {}
    for task_idx, by_attempt in by_idx.items():
        if len(by_attempt) < 2:
            continue
        prefixes: set[str] = set()
        for attempt, stem in by_attempt.items():
            suffix = f"_{attempt}"
            if not stem.endswith(suffix) or len(stem) <= len(suffix):
                prefixes.clear()
                break
            prefixes.add(stem[: -len(suffix)])
        if len(prefixes) == 1:
            resolved[task_idx] = next(iter(prefixes))
    return resolved


def _build_groups(runs: list[_RunData], metric: str) -> list[AttemptGroup]:
    """Group every rollout by stable (dataset, task_id), pooling across runs."""
    groups: dict[tuple[str, str], AttemptGroup] = {}
    for run in runs:
        base_task_ids = _resolve_legacy_attempt_task_ids(run)
        for item in run.items:
            # The runner expands task `idx` into `attempts` adjacent rollouts,
            # so the on-disk episode index is idx*attempts + attempt.
            eval_idx = item.idx * run.attempts + item.attempt
            ep = run.episodes.get(eval_idx)
            path = ep[0] if ep else None
            key = base_task_ids.get(item.idx, ep[1]) if ep is not None else f"{run.run_id}:t{item.idx}"
            ref = _AttemptRef(
                run_id=run.run_id,
                eval_idx=eval_idx,
                attempt=item.attempt,
                score=_metric_value(item, metric),
                is_correct=bool(item.is_correct),
                reward=float(item.reward or 0.0),
                signals=dict(item.signals or {}),
                error=item.error,
                episode_path=path,
            )
            groups.setdefault((run.dataset_name, key), AttemptGroup(task_id=key, metric=metric, dataset_name=run.dataset_name)).attempts.append(ref)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Message extraction
# ---------------------------------------------------------------------------


def _clean_message(m: dict) -> dict | None:
    """Normalize one chat-completion message; drop empties (no content/tool_calls)."""
    if not isinstance(m, dict):
        return None
    role = m.get("role")
    if not role:
        return None
    content = m.get("content")
    if isinstance(content, str | list):
        norm = content
    elif content is None:
        norm = ""
    else:
        norm = str(content)
    out = {"role": role, "content": norm}
    for k in ("tool_calls", "tool_call_id", "name"):
        if m.get(k) is not None:
            out[k] = m[k]
    has_text = bool(norm.strip()) if isinstance(norm, str) else bool(norm)
    if not (has_text or out.get("tool_calls")):
        return None
    return out


def _episode_to_messages(episode: dict, trajectory_name: str | None) -> list[dict] | None:
    """Extract the conversation from an episode's chosen trajectory.

    Uses the last step that carries ``chat_completions`` (the full conversation),
    matching how eval scores trajectories. Returns ``None`` if no usable
    (>=2-turn) conversation is found.
    """
    trajs = episode.get("trajectories") or []
    if not trajs:
        return None
    traj = None
    if trajectory_name:
        for t in trajs:
            if t.get("name") == trajectory_name:
                traj = t
                break
        if traj is None:
            return None
    else:
        traj = trajs[0]
    steps = traj.get("steps") or []
    for step in reversed(steps):
        cc = step.get("chat_completions")
        if cc:
            clean = [c for c in (_clean_message(m) for m in cc) if c is not None]
            if len(clean) >= 2:
                return clean
    return None


def _load_messages(ref: _AttemptRef, trajectory_name: str | None) -> list[dict] | None:
    if ref.episode_path is None or not ref.episode_path.is_file():
        return None
    try:
        with open(ref.episode_path, encoding="utf-8") as f:
            episode = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return _episode_to_messages(episode, trajectory_name)


def _content_len(messages: list[dict]) -> int:
    return sum(len(m["content"]) if isinstance(m.get("content"), str) else len(str(m.get("content"))) for m in messages)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _passes(ref: _AttemptRef, min_reward: float | None) -> bool:
    if min_reward is not None:
        return ref.score >= min_reward
    return ref.is_correct


def _ranked_candidates(group: AttemptGroup, config: CurationConfig) -> list[_AttemptRef]:
    """Passing attempts for a task, ordered best-first (by score, then attempt)."""
    if config.select == "all":
        cands = list(group.attempts)
    else:
        cands = [a for a in group.attempts if _passes(a, config.min_reward)]
    cands.sort(key=lambda a: (a.score, -a.attempt), reverse=True)
    return cands


def _make_row(ref: _AttemptRef, group: AttemptGroup, messages: list[dict]) -> dict:
    return {
        "messages": messages,
        "source_run": ref.run_id,
        "source_dataset": group.dataset_name,
        "task_id": group.task_id,
        "attempt": ref.attempt,
        "score": ref.score,
        "reward": ref.reward,
    }


def _normalize_tool_calls(tool_calls: object) -> object:
    """Strip top-level server-assigned call IDs; keep raw arguments as emitted."""
    if not isinstance(tool_calls, list):
        return tool_calls
    return [{k: v for k, v in tc.items() if k != "id"} if isinstance(tc, dict) else tc for tc in tool_calls]


def _assistant_signature(messages: list[dict]) -> str:
    """Hash all assistant turns (content, tool calls, name) into a canonical digest."""
    turns: list[dict] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        turn: dict = {"content": "" if content is None else content}
        tool_calls = m.get("tool_calls")
        if tool_calls:
            turn["tool_calls"] = _normalize_tool_calls(tool_calls)
        if m.get("name"):
            turn["name"] = m["name"]
        turns.append(turn)
    payload = json.dumps(turns, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _iter_loaded(cands: list[_AttemptRef], trajectory: str | None, stats: CurationStats) -> Iterator[tuple[_AttemptRef, list[dict]]]:
    for ref in cands:
        messages = _load_messages(ref, trajectory)
        if messages is None:
            stats.rows_skipped_no_messages += 1
            continue
        yield ref, messages


def _select_group_rows(group: AttemptGroup, config: CurationConfig, stats: CurationStats) -> list[dict]:
    """Select (and optionally deduplicate) rows for a single task group."""
    cands = _ranked_candidates(group, config)
    limit = 1 if config.select == "best" else config.max_per_task
    stream: Iterable[tuple[_AttemptRef, list[dict]]] = _iter_loaded(cands, config.trajectory, stats)
    if config.select == "shortest":
        stream = sorted(stream, key=lambda pair: _content_len(pair[1]))

    seen: set[str] = set()
    kept: list[dict] = []
    for ref, messages in stream:
        if config.dedup:
            sig = _assistant_signature(messages)
            if sig in seen:
                stats.rows_deduped += 1
                continue
            seen.add(sig)
        kept.append(_make_row(ref, group, messages))
        # Check cap after appending so lazy _iter_loaded does not deserialize past limit.
        if limit is not None and len(kept) >= limit:
            break
    return kept


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def curate(run_dirs: list[str | Path], config: CurationConfig | None = None) -> tuple[list[dict], CurationStats]:
    """Curate eval trajectories into SFT ``{"messages": ...}`` rows.

    Args:
        run_dirs: run ids (under ``~/.rllm/eval_results``) or paths to run dirs.
        config: curation knobs; defaults to "keep any solved task, take correct trajectories".

    Returns:
        ``(rows, stats)`` — ``rows`` is ready for ``DatasetRegistry.register_dataset``.
    """
    config = config or CurationConfig()
    config.validate()
    if not run_dirs:
        raise CurationError("No eval runs provided.")

    flt = compile_filter(config.filter_expr)
    runs = [_load_run(r) for r in run_dirs]
    groups = _build_groups(runs, config.metric)

    stats = CurationStats(runs=len(runs), tasks_total=len(groups), attempts_total=sum(g.n for g in groups))
    rows: list[dict] = []

    for group in groups:
        if not flt.evaluate(group.filter_namespace()):
            continue
        stats.tasks_kept += 1
        rows.extend(_select_group_rows(group, config, stats))

    stats.rows_emitted = len(rows)
    return rows, stats
