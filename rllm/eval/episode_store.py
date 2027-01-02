"""Per-file Episode storage for eval runs.

When ``rllm eval`` runs with ``--save-episodes`` (the default), each
:class:`~rllm.types.Episode` is written to its own JSON file under::

    <run_dir>/
        meta.json                  # dataset, model, agent, timestamp
        episodes/
            episode_000000_<task_id>.json
            episode_000001_<task_id>.json
            ...

The aggregate :class:`~rllm.eval.results.EvalResult` JSON sits next to
``run_dir`` (same parent directory, same ``<dataset>_<model>_<timestamp>``
basename) so the two are paired by name.

The store is consumed by :mod:`rllm.eval.visualizer` for read-back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rllm.types import Episode

_ASCII_SANITIZE_TABLE = str.maketrans({i: (chr(i) if chr(i).isalnum() or chr(i) in "-_." else "_") for i in range(128)})
_UNSAFE_CHAR_RE: Any = None

_JSON_TYPES_READY = False
_DC_IS_DATACLASS: Any = None
_DC_FIELDS: Any = None
_NP_MOD: Any = None
_NP_TYPES: tuple[type, ...] | None = None


def _init_json_types() -> None:
    global _JSON_TYPES_READY, _DC_IS_DATACLASS, _DC_FIELDS, _NP_MOD, _NP_TYPES
    from dataclasses import fields as dc_fields
    from dataclasses import is_dataclass as dc_is_dataclass

    _DC_IS_DATACLASS = dc_is_dataclass
    _DC_FIELDS = dc_fields
    try:
        import numpy as np

        _NP_MOD = np
        _NP_TYPES = (np.ndarray, np.integer, np.floating, np.bool_)
    except ImportError:
        _NP_MOD = None
        _NP_TYPES = None
    _JSON_TYPES_READY = True


def _sanitize(s: str) -> str:
    """Make ``s`` safe to use as a single path component."""
    global _UNSAFE_CHAR_RE
    text = s if type(s) is str else str(s)
    if not text:
        return "_"
    if text.isascii():
        return text.translate(_ASCII_SANITIZE_TABLE)
    if _UNSAFE_CHAR_RE is None:
        import re

        _UNSAFE_CHAR_RE = re.compile(r"[^\w.-]")
    return _UNSAFE_CHAR_RE.sub("_", text)


def _json_default(obj: Any) -> Any:
    """Fallback encoder for objects Pydantic's json mode leaves opaque.

    Mirrors :meth:`rllm.utils.tracking.UILogger._json_serializer` for numpy
    types but additionally expands dataclasses (notably :class:`Task`) into
    dicts so the visualizer can render structured fields like
    ``task.instruction`` rather than a single ``repr`` string.
    """
    if not _JSON_TYPES_READY:
        _init_json_types()
    if isinstance(obj, Path):
        return str(obj)
    np_types = _NP_TYPES
    if np_types is not None and isinstance(obj, np_types):
        if isinstance(obj, _NP_MOD.ndarray):
            return obj.tolist()
        if isinstance(obj, _NP_MOD.integer):
            return int(obj)
        if isinstance(obj, _NP_MOD.floating):
            return float(obj)
        return bool(obj)
    if _DC_IS_DATACLASS(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in _DC_FIELDS(obj)}
    return str(obj)


def _serialize_episode(idx: int, episode: Episode) -> str:
    """Serialize ``episode`` with ``eval_idx`` stamped via Pydantic's Rust JSON encoder."""
    payload = episode.model_dump_json(indent=2, fallback=_json_default)
    end = payload.rfind("}")
    if end == -1:
        return payload
    prefix = payload[:end].rstrip()
    if prefix == "{":
        return f'{{\n  "eval_idx": {idx}\n}}'
    return f'{prefix},\n  "eval_idx": {idx}\n}}'


class EvalEpisodeStore:
    """Writes one JSON file per :class:`Episode` under ``<run_dir>/episodes/``."""

    META_FILENAME = "meta.json"
    EPISODES_SUBDIR = "episodes"

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).expanduser()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # ``episodes/`` is created lazily on the first ``write()`` call so
        # callers that only need ``write_meta()`` (e.g. ``--no-save-episodes``)
        # don't leave an empty subdirectory behind.
        self.episodes_dir = self.run_dir / self.EPISODES_SUBDIR

    def write_meta(self, meta: dict[str, Any]) -> Path:
        """Write run-level metadata to ``<run_dir>/meta.json``."""
        path = self.run_dir / self.META_FILENAME
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=_json_default)
        return path

    def episode_path(self, idx: int, episode: Episode) -> Path:
        """Compute the file path for ``episode`` at index ``idx``."""
        task = episode.task
        task_id = getattr(task, "id", None) if task is not None else None
        if task_id is None:
            task_id = episode.id
        return self.episodes_dir / f"episode_{idx:06d}_{_sanitize(task_id)}.json"

    _episodes_dir_ready: bool = False

    def write(self, idx: int, episode: Episode) -> Path:
        """Serialize ``episode`` to its own JSON file and return the path."""
        if not self._episodes_dir_ready:
            self.episodes_dir.mkdir(parents=True, exist_ok=True)
            self._episodes_dir_ready = True
        path = self.episode_path(idx, episode)
        payload = _serialize_episode(idx, episode)
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
        return path
