"""Per-session cumulative token state for drift-free multi-turn RL training.

Prevents tokenization drift (decode→re-encode producing different token IDs)
by maintaining raw token ID sequences across turns and using /v1/completions
with pre-tokenized prompts instead of re-tokenizing from text each turn.

The cross-turn "bridge" (end-of-assistant-turn + new user/tool messages +
start-of-next-generation) is delegated to the ``renderers`` package
(https://github.com/PrimeIntellect-ai/renderers), whose per-model
``bridge_to_next_turn`` guarantees the returned sequence starts byte-for-byte
with ``previous_prompt + previous_completion`` — exactly the prefix-extension
invariant the training-side merger relies on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

_PURE_TAG = object()
_BOOL_TAG = object()
_FLOAT_TAG = object()
_DICT_TAG = object()
_LIST_TAG = object()
_RAW_TAG = object()
_NAN_SENTINEL = object()


def _messages_fingerprint(messages: list[dict[str, Any]]) -> str:
    """Compute a stable fingerprint for a message list prefix.

    Uses JSON serialization + SHA-256 to detect any content/role changes.
    """
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _try_clone_str_none(obj: Any) -> tuple[bool, Any]:
    """Deep-clone containers whose leaves are exclusively ``str`` or ``None``.

    Because Python ``str`` and ``None`` never compare equal to ``bool``, ``int``,
    or ``float``, comparing a fresh JSON-decoded object against such an immutable
    snapshot via native C ``dict``/``list`` equality is exact with respect to
    canonical ``json.dumps(..., sort_keys=True)`` while avoiding all string
    escaping, copying, UTF-8 encoding, and SHA-256 hashing.
    """
    t = type(obj)
    if t is str or obj is None:
        return True, obj
    if t is dict:
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if type(k) is not str:
                return False, None
            vt = type(v)
            if vt is str or v is None:
                out[k] = v
            else:
                ok, cv = _try_clone_str_none(v)
                if not ok:
                    return False, None
                out[k] = cv
        return True, out
    if t is list:
        out_list: list[Any] = []
        for item in obj:
            it = type(item)
            if it is str or item is None:
                out_list.append(item)
            else:
                ok, cv = _try_clone_str_none(item)
                if not ok:
                    return False, None
                out_list.append(cv)
        return True, out_list
    return False, None


def _freeze_value(obj: Any) -> Any:
    """Build an immutable canonical snapshot immune to in-place caller mutation."""
    t = type(obj)
    if t is str or t is int or obj is None:
        return obj
    if t is dict:
        if not obj:
            return (_PURE_TAG, {})
        ok, cloned = _try_clone_str_none(obj)
        if ok:
            return (_PURE_TAG, cloned)
        try:
            if len(obj) == 1:
                k, v = next(iter(obj.items()))
                if type(k) is str:
                    return (_DICT_TAG, ((k, _freeze_value(v)),))
            return (_DICT_TAG, tuple((k, _freeze_value(obj[k])) for k in sorted(obj)))
        except TypeError:
            pass
    elif t is list:
        ok, cloned = _try_clone_str_none(obj)
        if ok:
            return (_PURE_TAG, cloned)
        return (_LIST_TAG, tuple(_freeze_value(x) for x in obj))
    if t is bool:
        return (_BOOL_TAG, obj)
    if t is float:
        if obj != obj:
            return _NAN_SENTINEL
        return (_FLOAT_TAG, obj)
    return (_RAW_TAG, json.dumps(obj, sort_keys=True, ensure_ascii=False))


def _matches_frozen(obj: Any, frozen: Any) -> bool:
    """Zero-allocation comparison against a canonical snapshot from :func:`_freeze_value`."""
    t = type(obj)
    if t is str:
        return type(frozen) is str and (obj is frozen or obj == frozen)
    if t is dict:
        if type(frozen) is tuple and len(frozen) == 2:
            tag = frozen[0]
            if tag is _PURE_TAG:
                return obj == frozen[1]
            if tag is _DICT_TAG:
                items = frozen[1]
                if len(obj) != len(items):
                    return False
                for k, fv in items:
                    try:
                        val = obj[k]
                    except KeyError:
                        return False
                    if not _matches_frozen(val, fv):
                        return False
                return True
        return False
    if t is list:
        if type(frozen) is tuple and len(frozen) == 2:
            tag = frozen[0]
            if tag is _PURE_TAG:
                return obj == frozen[1]
            if tag is _LIST_TAG:
                items = frozen[1]
                if len(obj) != len(items):
                    return False
                for item, fv in zip(obj, items, strict=False):
                    if not _matches_frozen(item, fv):
                        return False
                return True
        return False
    if t is int:
        return type(frozen) is int and obj == frozen
    if obj is None:
        return frozen is None
    if t is bool:
        return type(frozen) is tuple and len(frozen) == 2 and frozen[0] is _BOOL_TAG and frozen[1] is obj
    if t is float:
        if obj != obj:
            return frozen is _NAN_SENTINEL
        if type(frozen) is tuple and len(frozen) == 2 and frozen[0] is _FLOAT_TAG:
            fv = frozen[1]
            return obj == fv and (obj != 0.0 or math.copysign(1.0, obj) == math.copysign(1.0, fv))
        return False
    if type(frozen) is tuple and len(frozen) == 2 and frozen[0] is _RAW_TAG:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False) == frozen[1]
    return False


def _unfreeze_value(frozen: Any) -> Any:
    """Reconstruct a JSON-serializable Python value from a frozen snapshot."""
    if type(frozen) is tuple and len(frozen) == 2:
        tag = frozen[0]
        if tag is _PURE_TAG:
            return frozen[1]
        if tag is _BOOL_TAG or tag is _FLOAT_TAG:
            return frozen[1]
        if tag is _DICT_TAG:
            return {k: _unfreeze_value(v) for k, v in frozen[1]}
        if tag is _LIST_TAG:
            return [_unfreeze_value(v) for v in frozen[1]]
        if tag is _RAW_TAG:
            return json.loads(frozen[1])
    if frozen is _NAN_SENTINEL:
        return float("nan")
    return frozen


def extract_new_messages(messages: list[dict[str, Any]], prev_message_count: int) -> list[dict[str, Any]]:
    """Return the messages added since the last processed turn, minus assistants.

    The agent sends a cumulative message list. We already processed
    ``prev_message_count`` messages. The genuinely new messages are
    ``messages[prev_message_count:]`` — but the first of these is typically the
    assistant turn the model just sampled, which is already captured as
    completion token IDs. ``bridge_to_next_turn`` refuses assistant content
    (re-tokenizing sampled tokens would corrupt training), so we drop every
    assistant message from the slice.

    Returns an empty list if there are no new non-assistant messages.
    """
    if len(messages) <= prev_message_count:
        return []
    new = messages[prev_message_count:]
    return [m for m in new if m.get("role") != "assistant"]


class TokenAccumulator:
    """Maintains per-session cumulative token state for drift-free generation.

    Tracks the exact token IDs of the most recent turn so the next turn's
    prompt can be built by ``renderers.bridge_to_next_turn`` (concatenation +
    new-message rendering) rather than re-tokenization from text.

    Detects non-cumulative message list changes (prefix divergence) and
    automatically resets, so the training-side merger sees a segment break.
    """

    def __init__(self, renderer: Any) -> None:
        self.renderer = renderer
        self.prev_prompt_ids: list[int] = []
        self.prev_completion_ids: list[int] = []
        self.turn_count: int = 0
        self.message_count: int = 0
        self._prefix_snapshots: list[Any] = []
        self._has_prefix: bool = False
        self._cached_fingerprint: str | None = None

    @property
    def _prefix_fingerprint(self) -> str:
        """Lazy SHA-256 fingerprint of the tracked prefix (computed only on demand)."""
        if not self._has_prefix:
            return ""
        if self._cached_fingerprint is None:
            self._cached_fingerprint = _messages_fingerprint([_unfreeze_value(s) for s in self._prefix_snapshots])
        return self._cached_fingerprint

    @property
    def cumulative_ids(self) -> list[int]:
        """Full token sequence through the most recent completion.

        After turn N this is ``prev_prompt_ids + prev_completion_ids`` — the
        prompt the last turn was sampled from plus the tokens it produced.
        """
        return self.prev_prompt_ids + self.prev_completion_ids

    def should_rewrite(self) -> bool:
        """Return True if this session should use /v1/completions rewriting."""
        return self.turn_count > 0

    def _matches_prefix(self, messages: list[Any], count: int) -> bool:
        saved = self._prefix_snapshots
        if len(saved) < count:
            return False
        for i in range(count):
            msg = messages[i]
            frozen = saved[i]
            if type(frozen) is tuple:
                tag = frozen[0]
                if tag is _PURE_TAG:
                    if type(msg) is not dict or msg != frozen[1]:
                        return False
                    continue
                if tag is _DICT_TAG:
                    if type(msg) is not dict:
                        return False
                    items = frozen[1]
                    if len(msg) != len(items):
                        return False
                    for k, fv in items:
                        try:
                            val = msg[k]
                        except KeyError:
                            return False
                        if not _matches_frozen(val, fv):
                            return False
                    continue
            if not _matches_frozen(msg, frozen):
                return False
        return True

    def is_cumulative(self, messages: list[dict[str, Any]]) -> bool:
        """Check if *messages* is a cumulative extension of the tracked prefix.

        Returns True if the first `message_count` messages in the new list
        match the snapshot of the messages we already processed.
        Returns False (and the caller should reset) if:
          - The new list has fewer messages than what we've processed.
          - The prefix (first `message_count` msgs) differs from what we saw.
        """
        if self.turn_count == 0:
            return True
        n = self.message_count
        if len(messages) <= n:
            return False
        return self._matches_prefix(messages, n)

    def reset(self) -> None:
        """Clear all accumulated state, restarting this session's history."""
        logger.info(
            "Resetting TokenAccumulator (was at turn %d, %d messages)",
            self.turn_count,
            self.message_count,
        )
        self.prev_prompt_ids = []
        self.prev_completion_ids = []
        self.turn_count = 0
        self.message_count = 0
        self._prefix_snapshots = []
        self._has_prefix = False
        self._cached_fingerprint = None

    def ingest_turn(self, prompt_token_ids: list[int], completion_token_ids: list[int]) -> None:
        """Record the token IDs from a completed turn.

        ``prompt_token_ids`` is the full prompt the turn was sampled from (turn
        1: the chat-rendered prompt; later turns: the bridge output we built).
        ``completion_token_ids`` is what the model produced. Together they form
        ``previous_prompt`` / ``previous_completion`` for the next bridge call.
        """
        self.prev_prompt_ids = list(prompt_token_ids)
        self.prev_completion_ids = list(completion_token_ids)
        self.turn_count += 1

    def update_prefix(self, messages: list[dict[str, Any]]) -> None:
        """Snapshot the current message list as the verified prefix."""
        old = self.message_count
        if old > 0 and len(messages) >= old and self._matches_prefix(messages, old):
            self._prefix_snapshots.extend(_freeze_value(m) for m in messages[old:])
        else:
            self._prefix_snapshots = [_freeze_value(m) for m in messages]
        self.message_count = len(messages)
        self._has_prefix = True
        self._cached_fingerprint = None

    def build_next_prompt(
        self,
        new_messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int] | None:
        """Construct the full prompt token IDs for the next turn.

        Delegates to ``renderers.bridge_to_next_turn``, which extends the prior
        ``prev_prompt_ids + prev_completion_ids`` with the rendered new messages
        plus the next generation prompt. Returns the full token-ID sequence, or
        ``None`` if the renderer cannot prove the prefix-extension contract (in
        which case the caller falls back to the normal chat path).
        """
        rendered = self.renderer.bridge_to_next_turn(
            self.prev_prompt_ids,
            self.prev_completion_ids,
            new_messages,
            tools=tools,
        )
        if rendered is None:
            return None
        return list(rendered.token_ids)
