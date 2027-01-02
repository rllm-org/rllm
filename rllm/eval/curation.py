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
import os
import re
from dataclasses import dataclass, field
from operator import itemgetter
from pathlib import Path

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
    dedup: bool = False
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


@dataclass(slots=True)
class _AttemptRef:
    run_id: str
    eval_idx: int
    attempt: int
    score: float  # value of the chosen metric for this attempt
    is_correct: bool
    reward: float
    signals: dict
    error: str | None
    episode_path: str | Path | None


@dataclass
class AttemptGroup:
    """One task's pooled attempts, with the aggregates the filter DSL reads."""

    task_id: str
    metric: str
    attempts: list[_AttemptRef] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.attempts)

    @property
    def n_correct(self) -> int:
        n_corr = 0
        for a in self.attempts:
            if a.is_correct:
                n_corr += 1
        return n_corr

    @property
    def solved(self) -> bool:
        return any(a.is_correct for a in self.attempts)

    @property
    def _scores(self) -> list[float]:
        return [a.score for a in self.attempts]

    @property
    def avg(self) -> float:
        attempts = self.attempts
        n = len(attempts)
        if n == 0:
            return 0.0
        total = 0.0
        for a in attempts:
            total += a.score
        return total / n

    @property
    def best(self) -> float:
        attempts = self.attempts
        if not attempts:
            return 0.0
        best_val = attempts[0].score
        for a in attempts[1:]:
            if a.score > best_val:
                best_val = a.score
        return best_val

    @property
    def worst(self) -> float:
        attempts = self.attempts
        if not attempts:
            return 0.0
        worst_val = attempts[0].score
        for a in attempts[1:]:
            if a.score < worst_val:
                worst_val = a.score
        return worst_val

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
        attempts = self.attempts
        n = len(attempts)
        if n == 0:
            avg_val = 0.0
            best_val = 0.0
            worst_val = 0.0
            n_corr = 0
        else:
            total = 0.0
            n_corr = 0
            best_val = attempts[0].score
            worst_val = best_val
            for a in attempts:
                s = a.score
                total += s
                if s > best_val:
                    best_val = s
                elif s < worst_val:
                    worst_val = s
                if a.is_correct:
                    n_corr += 1
            avg_val = total / n

        def _at_cached(name: str, k: int) -> float:
            if name == "pass":
                return _pass_at_k([(n, n_corr)], k)
            if name == "avg":
                return avg_val
            if name == "best":
                return best_val
            if name == "worst":
                return worst_val
            raise FilterError(f"Unknown metric {name!r} in '{name}@{k}'. Use pass@k, avg@k, best@k, or worst@k.")

        return {
            "avg": avg_val,
            "best": best_val,
            "worst": worst_val,
            "solved": n_corr > 0,
            "n": n,
            "n_correct": n_corr,
            "_at": _at_cached,
        }


@dataclass
class _RunData:
    run_id: str
    run_dir: Path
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


def _index_episodes(episodes_dir: Path) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    try:
        with os.scandir(episodes_dir) as it:
            match = _EP_RE.match
            for entry in it:
                name = entry.name
                if name.endswith(".json"):
                    m = match(name)
                    if m is not None:
                        out[int(m.group(1))] = (entry.path, m.group(2))
    except (FileNotFoundError, NotADirectoryError, OSError):
        return out
    return out


def _load_run(ref: str | Path) -> _RunData:
    run_dir = _resolve_run_dir(ref)
    result = EvalResult.load(str(run_dir / "results.json"))
    attempts = max(1, int(result.attempts or 1))
    episodes = _index_episodes(run_dir / "episodes")
    return _RunData(run_id=run_dir.name, run_dir=run_dir, attempts=attempts, items=list(result.items), episodes=episodes)


def _metric_value(item, metric: str) -> float:
    if metric in ("is_correct", "correct"):
        return 1.0 if item.is_correct else 0.0
    if metric == "reward":
        return float(item.reward or 0.0)
    return float((item.signals or {}).get(metric, 0.0))


def _build_groups(runs: list[_RunData], metric: str) -> list[AttemptGroup]:
    """Group every rollout by stable task id, pooling across runs."""
    groups: dict[str, AttemptGroup] = {}
    for run in runs:
        for item in run.items:
            # The runner expands task `idx` into `attempts` adjacent rollouts,
            # so the on-disk episode index is idx*attempts + attempt.
            eval_idx = item.idx * run.attempts + item.attempt
            ep = run.episodes.get(eval_idx)
            path = ep[0] if ep else None
            task_id = ep[1] if ep else None
            key = task_id if task_id is not None else f"{run.run_id}:t{item.idx}"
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
            group = groups.get(key)
            if group is None:
                group = AttemptGroup(task_id=key, metric=metric)
                groups[key] = group
            group.attempts.append(ref)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Message extraction
# ---------------------------------------------------------------------------


def _clean_message(m: dict) -> dict | None:
    """Normalize one chat-completion message; drop empties (no content/tool_calls)."""
    if type(m) is not dict and not isinstance(m, dict):
        return None
    if len(m) == 2:
        try:
            role = m["role"]
            content = m["content"]
        except KeyError:
            pass
        else:
            if not role:
                return None
            ct = type(content)
            if ct is str:
                return {"role": role, "content": content} if (content and not content.isspace()) else None
            if ct is list:
                return {"role": role, "content": content} if content else None
            if content is None:
                return None
            norm = str(content)
            return {"role": role, "content": norm} if (norm and not norm.isspace()) else None
    get = m.get
    role = get("role")
    if not role:
        return None
    content = get("content")
    ct = type(content)
    if ct is str or ct is list:
        norm = content
    elif content is None:
        norm = ""
        ct = str
    else:
        norm = str(content)
        ct = str
    tc = get("tool_calls")
    has_text = (bool(norm) and not norm.isspace()) if ct is str else bool(norm)
    if not (has_text or tc):
        return None
    out: dict = {"role": role, "content": norm}
    if tc is not None:
        out["tool_calls"] = tc
    tcid = get("tool_call_id")
    if tcid is not None:
        out["tool_call_id"] = tcid
    name = get("name")
    if name is not None:
        out["name"] = name
    return out


def _episode_to_messages(episode: dict, trajectory_name: str | None) -> list[dict] | None:
    """Extract the conversation from an episode's chosen trajectory.

    Uses the last step that carries ``chat_completions`` (the full conversation),
    matching how eval scores trajectories. Returns ``None`` if no usable
    (>=2-turn) conversation is found.
    """
    trajs = episode.get("trajectories")
    if not trajs:
        return None
    if trajectory_name:
        traj = None
        for t in trajs:
            if t.get("name") == trajectory_name:
                traj = t
                break
        if traj is None:
            return None
    else:
        traj = trajs[0]
    steps = traj.get("steps")
    if not steps:
        return None
    clean_msg = _clean_message
    for step in reversed(steps):
        cc = step.get("chat_completions")
        if cc:
            clean = [c for m in cc if (c := clean_msg(m)) is not None]
            if len(clean) >= 2:
                return clean
    return None


def _load_messages(ref: _AttemptRef, trajectory_name: str | None) -> list[dict] | None:
    path = ref.episode_path
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            episode = json.loads(f.read())
    except (OSError, json.JSONDecodeError):
        return None
    return _episode_to_messages(episode, trajectory_name)


def _content_len(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        c = m.get("content")
        total += len(c) if type(c) is str else len(str(c))
    return total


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
        "task_id": group.task_id,
        "attempt": ref.attempt,
        "score": ref.score,
        "reward": ref.reward,
    }


def _assistant_signature(messages: list[dict]) -> str:
    h = hashlib.sha256()
    first = True
    for m in messages:
        if m.get("role") == "assistant":
            if first:
                first = False
            else:
                h.update(b"\x00")
            c = m.get("content", "")
            h.update(c.encode("utf-8") if type(c) is str else str(c).encode("utf-8"))
    return h.hexdigest()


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
        cands = _ranked_candidates(group, config)

        if config.select == "shortest":
            loaded = []
            for ref in cands:
                messages = _load_messages(ref, config.trajectory)
                if messages is None:
                    stats.rows_skipped_no_messages += 1
                    continue
                loaded.append((ref, messages, _content_len(messages)))
            loaded.sort(key=itemgetter(2))
            if config.max_per_task is not None:
                loaded = loaded[: config.max_per_task]
            rows.extend(_make_row(ref, group, messages) for ref, messages, _ in loaded)
        else:
            limit = 1 if config.select == "best" else config.max_per_task
            taken = 0
            for ref in cands:
                if limit is not None and taken >= limit:
                    break
                messages = _load_messages(ref, config.trajectory)
                if messages is None:
                    stats.rows_skipped_no_messages += 1
                    continue
                rows.append(_make_row(ref, group, messages))
                taken += 1

    if config.dedup:
        seen: set[str] = set()
        deduped: list[dict] = []
        for row in rows:
            key = _assistant_signature(row["messages"])
            if key in seen:
                stats.rows_deduped += 1
                continue
            seen.add(key)
            deduped.append(row)
        rows = deduped

    stats.rows_emitted = len(rows)
    return rows, stats
