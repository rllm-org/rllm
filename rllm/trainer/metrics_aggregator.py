"""MetricsAggregator for async training.

Accumulates metric observations from multiple sources (buffer, training loop,
coordinator) and reduces them with per-key aggregation rules at flush time.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Keys that should be summed rather than averaged.
_SUM_KEYS: frozenset[str] = frozenset(
    {
        "groups/num_trajs_before_filter",
        "groups/num_trajs_after_filter",
        "groups/num_groups",
        "groups/dropped_min_trajs",
        "groups/dropped_zero_adv",
    }
)

# Prefixes where "last value" is the correct reduction.
_LAST_PREFIXES: tuple[str, ...] = (
    "time/",
    "train/",
    "progress/",
    "async/",
)

# Prefixes where "mean" is the correct reduction.
_MEAN_PREFIXES: tuple[str, ...] = ("episode/",)

_NUMERIC_TYPES = (int, float, np.number)
_FLOAT = float
_INT = int
_MAX_TAG = object()
_MIN_TAG = object()

_OP_MEAN = 1
_OP_SUM = 2
_OP_MAX = 3
_OP_MIN = 4
_OP_LAST = 5


@lru_cache(maxsize=4096)
def _infer_op(key: str) -> int:
    if key in _SUM_KEYS:
        return _OP_SUM
    if key.startswith(_LAST_PREFIXES):
        return _OP_LAST
    if key.startswith(_MEAN_PREFIXES):
        return _OP_MEAN
    if "/max" in key:
        return _OP_MAX
    if "/min" in key:
        return _OP_MIN
    return _OP_MEAN


@lru_cache(maxsize=4096)
def _infer_rule(key: str) -> str:
    """Infer aggregation rule from metric key name.

    Resolution order:
    1. Explicit sum keys
    2. Prefix-based rules (last or mean)
    3. Keyword-based rules (/max, /min, /mean, /avg, /std, /fraction)
    4. Default: mean
    """
    if key in _SUM_KEYS:
        return "sum"

    if key.startswith(_LAST_PREFIXES):
        return "last"

    if key.startswith(_MEAN_PREFIXES):
        return "mean"

    # Keyword inference from the key name
    if "/max" in key:
        return "max"
    if "/min" in key:
        return "min"
    if "/mean" in key or "/avg" in key:
        return "mean"
    if "/std" in key or "/fraction" in key:
        return "mean"

    return "mean"


def _reduce(rule: str, values: list[float]) -> float:
    if rule == "mean":
        return sum(values) / len(values)
    if rule == "sum":
        return sum(values)
    if rule == "max":
        return max(values)
    if rule == "min":
        return min(values)
    if rule == "last":
        return values[-1]
    return sum(values) / len(values)


class MetricsAggregator:
    """Accumulates metric observations and flushes as an aggregated plain dict.

    Usage::

        agg = MetricsAggregator()

        # record from various sources
        agg.record("episode/queue_wait", 0.3)
        agg.record("episode/queue_wait", 0.5)
        agg.record_dict(transform_metrics)

        # at log time
        plain_dict = agg.flush()  # reduces, clears, returns dict
    """

    def __init__(self) -> None:
        # Single O(1) 2-element slot [value, tag] per metric key:
        #   mean: [total, count]   (tag is int >= 1)
        #   sum:  [total, 0]       (tag == 0)
        #   last: [value, None]    (tag is None)
        #   max:  [value, _MAX_TAG]
        #   min:  [value, _MIN_TAG]
        self._acc: dict[str, list] = {}

    def record(self, key: str, value: float) -> None:
        """Record a single metric observation."""
        fv = value if type(value) is _FLOAT else _FLOAT(value)
        try:
            acc = self._acc[key]
        except KeyError:
            self._init_slot(key, fv)
            return
        tag = acc[1]
        if tag is None:
            acc[0] = fv
        elif tag is _MAX_TAG:
            if fv > acc[0]:
                acc[0] = fv
        elif tag is _MIN_TAG:
            if fv < acc[0]:
                acc[0] = fv
        elif tag:
            acc[0] += fv
            acc[1] = tag + 1
        else:
            acc[0] += fv

    def record_dict(self, metrics: dict) -> None:
        """Record all numeric values from a dict, coercing types."""
        acc_map = self._acc
        num_types = _NUMERIC_TYPES
        init_slot = self._init_slot
        _float = _FLOAT
        _int = _INT
        max_tag = _MAX_TAG
        min_tag = _MIN_TAG

        for k, v in metrics.items():
            t = type(v)
            if t is _float:
                fv = v
            elif t is _int or isinstance(v, num_types):
                fv = _float(v)
            else:
                continue

            try:
                acc = acc_map[k]
            except KeyError:
                init_slot(k, fv)
                continue
            tag = acc[1]
            if tag is None:
                acc[0] = fv
            elif tag is max_tag:
                if fv > acc[0]:
                    acc[0] = fv
            elif tag is min_tag:
                if fv < acc[0]:
                    acc[0] = fv
            elif tag:
                acc[0] += fv
                acc[1] = tag + 1
            else:
                acc[0] += fv

    def _init_slot(self, key: str, first: float) -> None:
        op = _infer_op(key)
        if op == _OP_MEAN:
            self._acc[key] = [first, 1]
        elif op == _OP_LAST:
            self._acc[key] = [first, None]
        elif op == _OP_SUM:
            self._acc[key] = [first, 0]
        elif op == _OP_MAX:
            self._acc[key] = [first, _MAX_TAG]
        else:
            self._acc[key] = [first, _MIN_TAG]

    def flush(self) -> dict[str, float]:
        """Reduce all accumulated values and return a plain dict. Clears state."""
        result = {}
        _int = _INT
        for key, acc in self._acc.items():
            tag = acc[1]
            if type(tag) is _int:
                result[key] = acc[0] / tag if tag else acc[0]
            else:
                result[key] = acc[0]
        self._acc.clear()
        return result
