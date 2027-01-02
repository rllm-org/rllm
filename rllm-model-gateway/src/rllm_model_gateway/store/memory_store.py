"""In-memory trace store for testing and embedded usage."""

import array
import time
from collections import defaultdict
from typing import Any

# Token-id / logprob lists dominate trace memory. As Python list[int]/list[float]
# each element costs ~32-36 B (an 8 B pointer plus a boxed int/float object) since
# vocab ids exceed CPython's small-int intern cap (256). Packed into array.array
# they cost 4-8 B/element with no per-item object — ~9x smaller for ids, ~4x for
# logprobs — and collapse N objects into 1, cutting GC pressure. We pack on store
# and unpack on read so the external dict contract (plain lists) is unchanged.
_INT_ARRAY_FIELDS = ("prompt_token_ids", "completion_token_ids")
_FLOAT_ARRAY_FIELDS = ("logprobs",)
_PACK_SPEC = (("prompt_token_ids", "i"), ("completion_token_ids", "i"), ("logprobs", "d"))
_PACKED_FIELDS = (*_INT_ARRAY_FIELDS, *_FLOAT_ARRAY_FIELDS)


def _pack(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` with large id/logprob lists packed into ``array.array``.

    The dict is copied lazily (only if something is packed) so the caller's
    original lists can be released; any non-numeric/out-of-range content is left
    untouched, so this never changes what a reader sees after :func:`_unpack`.
    """
    out: dict[str, Any] | None = None
    for name, typecode in _PACK_SPEC:
        value = data.get(name)
        if type(value) is not list or not value:
            continue
        try:
            packed = array.array(typecode, value)
        except (TypeError, ValueError, OverflowError):
            continue  # non-numeric / out-of-range: keep the original list
        if out is None:
            out = dict(data)
        out[name] = packed
    return out if out is not None else data


def _unpack(data: dict[str, Any]) -> dict[str, Any]:
    """Inverse of :func:`_pack` — restore packed arrays to plain lists."""
    out: dict[str, Any] | None = None
    for name in _PACKED_FIELDS:
        value = data.get(name)
        if isinstance(value, array.array):
            if out is None:
                out = dict(data)
            out[name] = value.tolist()
    return out if out is not None else data


class MemoryTraceStore:
    """Ephemeral in-memory store.  Useful for tests and short-lived processes."""

    def __init__(self) -> None:
        # trace_id -> data dict
        self._traces: dict[str, dict[str, Any]] = {}
        # trace_id -> created_at
        self._timestamps: dict[str, float] = {}
        # session_id -> dict[trace_id, None]  (insertion-ordered O(1) membership)
        self._session_index: dict[str, dict[str, None]] = defaultdict(dict)
        # trace_id -> number of sessions referencing it
        self._trace_ref_count: dict[str, int] = {}

    async def store_trace(self, trace_id: str, session_id: str, data: dict[str, Any]) -> None:
        now = time.time()
        self._traces[trace_id] = _pack(data)
        timestamps = self._timestamps
        if trace_id not in timestamps:
            timestamps[trace_id] = now
        idx = self._session_index[session_id]
        prev_len = len(idx)
        idx[trace_id] = None
        if len(idx) > prev_len:
            ref_counts = self._trace_ref_count
            ref_counts[trace_id] = ref_counts.get(trace_id, 0) + 1

    async def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        data = self._traces.get(trace_id)
        return _unpack(data) if data is not None else None

    async def get_session_traces(
        self,
        session_id: str,
        since: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        ids = self._session_index.get(session_id)
        if not ids or (limit is not None and limit <= 0):
            return []
        traces = self._traces
        if since is None:
            if limit is None:
                return [_unpack(traces[tid]) for tid in ids if tid in traces]
            results: list[dict[str, Any]] = []
            for tid in ids:
                data = traces.get(tid)
                if data is not None:
                    results.append(_unpack(data))
                    if len(results) >= limit:
                        break
            return results
        results = []
        timestamps = self._timestamps
        for tid in ids:
            if timestamps.get(tid, 0.0) < since:
                continue
            data = traces.get(tid)
            if data is not None:
                results.append(_unpack(data))
                if limit is not None and len(results) >= limit:
                    break
        return results

    async def delete_session(self, session_id: str) -> int:
        ids = self._session_index.pop(session_id, None)
        if not ids:
            return 0
        deleted = 0
        traces = self._traces
        timestamps = self._timestamps
        ref_counts = self._trace_ref_count
        for tid in ids:
            remaining = ref_counts.get(tid, 0) - 1
            if remaining > 0:
                ref_counts[tid] = remaining
            else:
                ref_counts.pop(tid, None)
                traces.pop(tid, None)
                timestamps.pop(tid, None)
                deleted += 1
        return deleted

    async def list_sessions(
        self,
        since: float | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for sid, tids in self._session_index.items():
            if not tids:
                continue
            timestamps = [self._timestamps[t] for t in tids if t in self._timestamps]
            if not timestamps:
                continue
            first_at = min(timestamps)
            if since is not None and first_at < since:
                continue
            results.append(
                {
                    "session_id": sid,
                    "trace_count": len(tids),
                    "first_trace_at": first_at,
                    "last_trace_at": max(timestamps),
                }
            )
        results.sort(key=lambda r: r["first_trace_at"], reverse=True)
        if limit is not None:
            results = results[:limit]
        return results

    async def flush(self) -> None:
        """No-op for in-memory store."""

    async def close(self) -> None:
        """No-op for in-memory store."""
