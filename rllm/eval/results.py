"""Eval results: data classes for storing and reporting evaluation outcomes."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from rllm import paths


@dataclass
class EvalItem:
    """Result for a single rollout. ``idx`` is the task index; with multiple
    attempts per task (pass@k) sibling rollouts share an ``idx`` and are told
    apart by ``attempt``."""

    idx: int
    reward: float
    is_correct: bool
    error: str | None = None
    signals: dict[str, float] = field(default_factory=dict)
    attempt: int = 0


def _pass_at_k(per_task_counts: list[tuple[int, int]], k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021) over ``(n_attempts, n_correct)`` pairs.

    Per task: ``1 - C(n-c, k)/C(n, k)``, the probability that a random size-k
    subset of the n attempts contains at least one success. Tasks with fewer
    than ``k`` attempts fall back to their empirical any-pass rate.
    """
    total = 0.0
    count = 0
    for n, c in per_task_counts:
        count += 1
        if c <= 0:
            continue
        if k <= 0:
            if n - c < k:
                total += 1.0
            continue
        if n < k or n - c < k:
            total += 1.0
            continue
        if k <= c:
            steps = k
            d = c
        else:
            steps = c
            d = k
        p = d / n
        for j in range(1, steps):
            p += (1.0 - p) * d / (n - j)
        total += p
    return total / count if count else 0.0


def _pass_at_k_all(per_task_counts: list[tuple[int, int]], max_k: int) -> dict[int, float]:
    """Compute unbiased pass@k for all ``k = 1..max_k`` in a single pass.

    Advances the cancellation-free recurrence ``p_k = p_{k-1} + (1 - p_{k-1}) * c / (n - k + 1)``
    across ``k <= n - c``, accumulates the constant ``1.0`` tail ``k > n - c`` via a difference
    array, and aggregates identical ``(n, c)`` counts when many tasks share ``n``.
    """
    num_tasks = len(per_task_counts)
    if num_tasks == 0 or max_k <= 0:
        return {}

    by_n: dict[int, list[int]] = {}
    for n, c in per_task_counts:
        if c > 0:
            by_n.setdefault(n, []).append(c)

    totals = [0.0] * (max_k + 1)
    ones_diff = [0.0] * (max_k + 2)

    for n, cs in by_n.items():
        if len(cs) >= 8 or (len(cs) > 1 and len(cs) > n):
            freq: dict[int, int] = {}
            for c in cs:
                freq[c] = freq.get(c, 0) + 1
            weighted = list(freq.items())
        else:
            weighted = [(c, 1) for c in cs]

        for c, w in weighted:
            active_end = n - c
            end = active_end if active_end < max_k else max_k
            if end > 0:
                p = c / n
                totals[1] += p * w
                if end > 1:
                    for j in range(1, end):
                        p += (1.0 - p) * c / (n - j)
                        totals[j + 1] += p * w
            tail_start = end + 1
            if tail_start <= max_k:
                ones_diff[tail_start] += w

    result: dict[int, float] = {}
    running_ones = 0.0
    for k in range(1, max_k + 1):
        running_ones += ones_diff[k]
        result[k] = (totals[k] + running_ones) / num_tasks
    return result


@dataclass
class EvalResult:
    """Aggregated evaluation results for a benchmark run."""

    dataset_name: str
    model: str
    agent: str
    score: float
    total: int
    correct: int
    errors: int
    items: list[EvalItem] = field(default_factory=list)
    signal_averages: dict[str, float] = field(default_factory=dict)
    timestamp: str = ""
    attempts: int = 1
    pass_at: dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_items(cls, dataset_name: str, model: str, agent: str, items: list[EvalItem], attempts: int = 1) -> EvalResult:
        """Create an EvalResult from a list of EvalItems.

        ``score``/``correct``/``total`` are always per-rollout (with equal
        attempts everywhere, ``score`` equals unbiased pass@1). When
        ``attempts > 1``, ``pass_at[k]`` is additionally computed for
        ``k = 1..attempts`` by grouping items on their task ``idx``.
        """
        total = len(items)
        correct = 0
        errors = 0
        task_totals: dict[int, int] = {}
        task_correct: dict[int, int] = {}
        signal_sums: dict[str, float] = {}
        signal_counts: dict[str, int] = {}
        track_attempts = attempts > 1 and total > 0
        for item in items:
            is_correct = item.is_correct
            if is_correct:
                correct += 1
            if item.error is not None:
                errors += 1
            if track_attempts:
                idx = item.idx
                task_totals[idx] = task_totals.get(idx, 0) + 1
                if is_correct:
                    task_correct[idx] = task_correct.get(idx, 0) + 1
            if item.signals:
                for name, value in item.signals.items():
                    signal_sums[name] = signal_sums.get(name, 0.0) + value
                    signal_counts[name] = signal_counts.get(name, 0) + 1

        score = correct / total if total > 0 else 0.0
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")

        pass_at: dict[int, float] = _pass_at_k_all([(n, task_correct.get(idx, 0)) for idx, n in task_totals.items()], attempts) if track_attempts else {}
        signal_averages = {name: signal_sums[name] / signal_counts[name] for name in signal_sums}

        return cls(
            dataset_name=dataset_name,
            model=model,
            agent=agent,
            score=score,
            total=total,
            correct=correct,
            errors=errors,
            items=items,
            signal_averages=signal_averages,
            timestamp=timestamp,
            attempts=attempts,
            pass_at=pass_at,
        )

    def summary_table(self) -> str:
        """Format a human-readable summary table."""
        pct = f"{self.score * 100:.1f}%"
        lines = [
            "",
            "Results:",
            f"  Accuracy:  {pct} ({self.correct}/{self.total})",
            f"  Errors:    {self.errors}",
        ]
        for k, v in sorted(self.pass_at.items()):
            lines.append(f"  pass@{k}:    {v * 100:.1f}%")
        return "\n".join(lines)

    def save(self, path: str | None = None) -> str:
        """Save results to a JSON file.

        Args:
            path: Optional output path. Defaults to ~/.rllm/eval_results/<dataset>_<model>_<timestamp>.json.

        Returns:
            The path the results were saved to.
        """
        if path is None:
            results_dir = paths.eval_results_dir()
            os.makedirs(results_dir, exist_ok=True)
            # Sanitize names for filename
            model_safe = self.model.replace("/", "_").replace("\\", "_")
            dataset_safe = self.dataset_name.replace("/", "_").replace("\\", "_")
            path = os.path.join(results_dir, f"{dataset_safe}_{model_safe}_{self.timestamp}.json")

        data = {
            "dataset_name": self.dataset_name,
            "model": self.model,
            "agent": self.agent,
            "score": self.score,
            "total": self.total,
            "correct": self.correct,
            "errors": self.errors,
            "timestamp": self.timestamp,
            "signal_averages": self.signal_averages,
            "attempts": self.attempts,
            "pass_at": {str(k): v for k, v in self.pass_at.items()},
            "items": [{"idx": item.idx, "attempt": item.attempt, "reward": item.reward, "is_correct": item.is_correct, "error": item.error, "signals": item.signals} for item in self.items],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return path

    @classmethod
    def load(cls, path: str) -> EvalResult:
        """Load results from a JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        items = [
            EvalItem(idx=item["idx"], reward=item["reward"], is_correct=item["is_correct"], error=item.get("error"), signals=item.get("signals", {}), attempt=item.get("attempt", 0))
            for item in data["items"]
        ]

        return cls(
            dataset_name=data["dataset_name"],
            model=data["model"],
            agent=data["agent"],
            score=data["score"],
            total=data["total"],
            correct=data["correct"],
            errors=data["errors"],
            items=items,
            signal_averages=data.get("signal_averages", {}),
            timestamp=data.get("timestamp", ""),
            attempts=data.get("attempts", 1),
            pass_at={int(k): v for k, v in data.get("pass_at", {}).items()},
        )
