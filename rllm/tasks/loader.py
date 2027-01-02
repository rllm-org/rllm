"""BenchmarkLoader: load a local benchmark directory into ``list[Task]``.

After PR 2, both task-per-directory and rows-with-shared-verifier shapes
return the new :class:`rllm.types.Task` abstraction. The CLI then runs
each task through :class:`rllm.engine.agentflow_engine.AgentFlowEngine`
(driven by :class:`rllm.hooks.SandboxTaskHooks` at eval time) — same code
path for both.

Three on-disk shapes recognised:

1. ``dataset.toml`` present, ``data/<split>.jsonl`` exists → simple/data
   (rows-with-shared-verifier). Each row becomes one Task; dataset_dir
   is the directory itself, ``sub_dir`` is ``None``.

2. ``dataset.toml`` present + sub-directories with ``task.toml`` (or
   ``[[tasks]]`` listed in ``dataset.toml``) → sandbox style. Each
   sub-directory becomes one Task with ``sub_dir`` set.

3. Single ``task.toml`` at the root, or auto-discovered sub-directories
   with ``task.toml`` (no ``dataset.toml``) → still produces Tasks.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import tomllib

from rllm.tasks.dataset_config import DatasetConfig, load_dataset_config
from rllm.types import Task

logger = logging.getLogger(__name__)

_VLM_IMAGE_DATA_URI_CACHE_SIZE = int(os.environ.get("RLLM_VLM_IMAGE_CACHE_SIZE", "256"))
_PLACEHOLDER_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_CHOICE_LETTERS: tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(26))
_COMMON_IMAGE_MIMES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


@dataclass
class BenchmarkResult:
    """What the loader returns to the CLI.

    The Runner figures out the verifier from each Task, so we don't need
    to return an Evaluator separately. ``harness_name`` is the suggested
    harness for the AgentFlow (CLI may override with ``--agent``).
    """

    tasks: list[Task]
    name: str
    split: str = "test"
    harness_name: str | None = None
    sandbox_backend: str | None = None
    description: str = ""
    category: str = ""

    # Convenience for CLI display & legacy paths
    metadata: dict = field(default_factory=dict)


class BenchmarkLoader:
    """Detect and load local benchmark directories."""

    @staticmethod
    def is_local_benchmark(benchmark: str) -> bool:
        """Check if *benchmark* is a local path containing tasks."""
        if not os.path.exists(benchmark):
            return False
        p = Path(benchmark).resolve()
        if not p.is_dir():
            return False
        if (p / "dataset.toml").exists():
            return True
        if (p / "task.toml").exists():
            return True
        return any((d / "task.toml").exists() for d in p.iterdir() if d.is_dir())

    @staticmethod
    def load(
        benchmark_path: str,
        sandbox_backend: str | None = None,
        harness_name: str | None = None,
    ) -> BenchmarkResult:
        """Load a local benchmark directory."""
        path = Path(benchmark_path).resolve()

        if (path / "dataset.toml").exists():
            config = load_dataset_config(path / "dataset.toml")
            if config.type == "simple" or _has_data_file(path, config):
                return _load_data_dataset(path, config, sandbox_backend, harness_name)
            return _load_sandbox_dataset(path, config, sandbox_backend, harness_name)

        if (path / "task.toml").exists():
            return _load_single_task(path, sandbox_backend, harness_name)

        return _load_auto_discover(path, sandbox_backend, harness_name)


# ---------------------------------------------------------------------------
# Data dataset (rows-with-shared-verifier; gsm8k-style)
# ---------------------------------------------------------------------------


def _has_data_file(path: Path, config: DatasetConfig) -> bool:
    if config.data:
        return (path / config.data).exists()
    return (path / "data").is_dir()


def _load_data_dataset(
    path: Path,
    config: DatasetConfig,
    sandbox_backend: str | None,
    harness_name: str | None,
) -> BenchmarkResult:
    """Materialised-style dataset: jsonl rows + shared verifier."""
    data_file = _resolve_data_file(path, config)

    instruction_field, metadata_fields, category = _read_dataset_header(path)
    render_row = _compile_instruction_renderer(path, instruction_field)
    is_vlm = category == "vlm"

    tasks: list[Task] = []
    for idx, row in enumerate(_iter_jsonl(data_file)):
        text = render_row(row)
        if is_vlm:
            instruction: str | list[dict] = _build_multimodal_instruction(text, row, path)
        else:
            instruction = text
        task_metadata = _build_metadata(row, metadata_fields)

        # Harbor-sourced rows carry a ``task_path`` pointing at the real
        # on-disk task dir (under ~/.cache/harbor/tasks/<digest>/<name>/).
        # Root the Task there so ``task.task_dir`` resolves to the dir
        # that actually contains ``solution/``, ``environment/``,
        # ``tests/``, and the per-task ``task.toml``. Without this,
        # harnesses like oracle (which reads ``solution/solve.sh``) and
        # the auto-detected ``tests/test.sh`` verifier both look at the
        # rllm dataset root and find nothing.
        row_task_path = row.get("task_path")
        if row_task_path:
            task_dataset_dir = Path(row_task_path)
            task_metadata = _merge_task_toml_metadata(task_dataset_dir, task_metadata)
        else:
            task_dataset_dir = path

        raw_id = row.get("id", idx)
        task_id = raw_id if type(raw_id) is str else str(raw_id)
        tasks.append(
            Task(
                id=task_id,
                instruction=instruction,
                metadata=task_metadata,
                dataset_dir=task_dataset_dir,
                sub_dir=None,
            )
        )

    return BenchmarkResult(
        tasks=tasks,
        name=config.name,
        split=config.split,
        harness_name=harness_name or config.default_agent or _default_harness_for(tasks),
        sandbox_backend=sandbox_backend,
        description=config.description,
        category=category or "custom",
    )


def _parse_dockerfile_image_workdir(dockerfile: Path) -> tuple[str | None, str | None]:
    """Return ``(base_image, workdir)`` from a Dockerfile's last ``FROM`` (``AS``
    alias / platform flags stripped) and last ``WORKDIR``. Either is ``None`` if
    absent/unreadable. Lets backends that pull a named image (rather than
    building the Dockerfile) still get a harbor task's image + cwd.
    """
    if not dockerfile.exists():
        return None, None
    base_image: str | None = None
    workdir: str | None = None
    try:
        for raw_line in dockerfile.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("FROM "):
                base_image = line[5:].strip().split()[0]  # drop "AS <alias>" / flags
            elif upper.startswith("WORKDIR "):
                workdir = line[8:].strip()
    except OSError:
        return None, None
    return base_image, workdir


def _merge_task_toml_metadata(task_dir: Path, base: dict) -> dict:
    """Merge per-task ``task.toml`` metadata into *base*.

    Same lifting logic as :func:`_load_task_from_dir` (workdir,
    env_vars, agent_user, verifier_user, verifier_timeout,
    agent_timeout, setup_commands, plus the full toml under its
    section keys), but additive on top of an existing metadata dict.
    Used by the row-with-task_path path so harbor-sourced rows pick
    up per-task config without losing fields the materialiser put on
    the row.
    """
    config_path = task_dir / "task.toml"
    if not config_path.exists():
        return base
    try:
        raw = tomllib.loads(config_path.read_text())
    except Exception:
        return base
    merged = {**base, **raw}
    env_section = dict(raw.get("environment", {}) or {})
    # Harbor tasks declare image + workdir in environment/Dockerfile, not
    # task.toml. Surface both as fallbacks so a non-docker backend (which pulls
    # a named image rather than building the Dockerfile) still gets them; docker
    # backends rebuild the Dockerfile in _resolve_image and ignore these.
    base_image, dockerfile_workdir = _parse_dockerfile_image_workdir(task_dir / "environment" / "Dockerfile")
    if base_image and not env_section.get("docker_image"):
        env_section["docker_image"] = base_image
    if env_section:
        merged["environment"] = env_section
    # Set workdir only when declared (task.toml or Dockerfile WORKDIR); else
    # leave cwd alone so the image's WORKDIR wins — swesmith-style tasks expect
    # /testbed and break if forced into /workspace.
    declared_workdir = env_section.get("workdir") or merged.get("workdir") or dockerfile_workdir
    if declared_workdir is not None:
        merged["workdir"] = declared_workdir
    merged["env_vars"] = env_section.get("env", {}) or merged.get("env_vars", {}) or {}
    merged["agent_user"] = raw.get("agent", {}).get("user", merged.get("agent_user"))
    merged["verifier_user"] = raw.get("verifier", {}).get("user", merged.get("verifier_user"))
    merged["verifier_timeout"] = raw.get("verifier", {}).get("timeout_sec", merged.get("verifier_timeout", 600.0))
    merged["agent_timeout"] = raw.get("agent", {}).get("timeout_sec", merged.get("agent_timeout", 600.0))
    rllm_section = raw.get("rllm", {}) or {}
    merged["setup_commands"] = rllm_section.get("setup_commands", merged.get("setup_commands", [])) or []
    return merged


def _resolve_data_file(path: Path, config: DatasetConfig) -> Path:
    if config.data:
        return path / config.data
    # Default: data/<split>.jsonl
    candidate = path / "data" / f"{config.split}.jsonl"
    if candidate.exists():
        return candidate
    # Fallback: any .jsonl in data/
    data_dir = path / "data"
    if data_dir.is_dir():
        for f in sorted(data_dir.glob("*.jsonl")):
            return f
    raise FileNotFoundError(f"No data file found in {path}")


def _iter_jsonl(path: Path) -> Iterator[dict]:
    loads = json.loads
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line or line.isspace():
                continue
            try:
                yield loads(line)
            except json.JSONDecodeError:
                stripped = line.strip()
                if stripped:
                    yield loads(stripped)


def _load_jsonl(path: Path) -> list[dict]:
    return list(_iter_jsonl(path))


def _read_dataset_header(path: Path) -> tuple[str | None, list[str] | None, str | None]:
    """Read instruction_field, metadata_fields, and category from dataset.toml in a single read."""
    cfg = path / "dataset.toml"
    if not cfg.exists():
        return None, None, None
    ds = tomllib.loads(cfg.read_text()).get("dataset", {})
    return ds.get("instruction_field"), ds.get("metadata_fields"), ds.get("category")


def _read_dataset_meta(path: Path) -> tuple[str | None, list[str] | None]:
    """Read instruction_field and metadata_fields from dataset.toml."""
    instruction_field, metadata_fields, _ = _read_dataset_header(path)
    return instruction_field, metadata_fields


def _read_dataset_category(path: Path) -> str | None:
    """Read the ``category`` field from dataset.toml (e.g. ``"vlm"``)."""
    _, _, category = _read_dataset_header(path)
    return category


@dataclass(frozen=True)
class _ImageRef:
    path: Path
    mime: str


class _LazyMultimodalInstruction(list):
    """List-compatible OpenAI content blocks with lazy image data URI encoding."""

    def __init__(self, text: str, image_refs: list[_ImageRef]):
        super().__init__()
        self._text = text
        self._image_refs = image_refs

    def _materialize(self) -> list[dict]:
        blocks: list[dict] = [{"type": "text", "text": self._text}]
        for ref in self._image_refs:
            try:
                url = _image_file_to_data_uri(str(ref.path.resolve()), ref.mime)
            except OSError:
                logger.warning("Skipping missing/unreadable VLM image: %s", ref.path)
                continue
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        return blocks

    def __iter__(self) -> Iterator[dict]:
        return iter(self._materialize())

    def __len__(self) -> int:
        return 1 + len(self._image_refs)

    def __getitem__(self, index):
        return self._materialize()[index]

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        refs = [str(ref.path) for ref in self._image_refs]
        return f"_LazyMultimodalInstruction(text={self._text!r}, images={refs!r})"

    def __eq__(self, other) -> bool:
        return self._materialize() == other

    def copy(self) -> list[dict]:
        return self._materialize()


@lru_cache(maxsize=_VLM_IMAGE_DATA_URI_CACHE_SIZE)
def _image_file_to_data_uri(path: str, mime: str) -> str:
    import base64

    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _build_multimodal_instruction(text: str, row: dict, bench_dir: Path) -> list[dict]:
    """Construct OpenAI-format multimodal content blocks for VLM tasks.

    Picks up image paths from any row column (single string or list of
    strings) that points at a file under ``bench_dir/images/``. Image files
    are encoded lazily when the content list is consumed, avoiding eager
    base64 copies for every loaded task.
    """
    image_refs: list[_ImageRef] = []
    seen: set[str] = set()
    common_mimes = _COMMON_IMAGE_MIMES
    for value in row.values():
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, list):
            candidates = [v for v in value if isinstance(v, str)]
        else:
            continue
        for cand in candidates:
            if not cand.startswith("images/"):
                continue
            if cand in seen:
                continue
            file_path = bench_dir / cand
            if not file_path.is_file():
                continue
            seen.add(cand)
            ext = file_path.suffix.lower()
            mime = common_mimes.get(ext)
            if mime is None:
                mime, _ = mimetypes.guess_type(file_path.name)
                if mime is None:
                    mime = "image/png"
            image_refs.append(_ImageRef(path=file_path, mime=mime))
    return _LazyMultimodalInstruction(text, image_refs)


def _format_template_value(value: object) -> str:
    if type(value) is str:
        return value
    if isinstance(value, list):
        return _format_choices(value)
    return str(value)


def _compile_instruction_renderer(path: Path, instruction_field: str | None) -> Callable[[dict], str]:
    """Read ``instruction.md.tpl`` once and compile a per-row renderer closure."""
    tpl_path = path / "instruction.md.tpl"
    if tpl_path.exists():
        tpl = tpl_path.read_text()
        try:
            literals: list[str] = []
            fields: list[str] = []
            pos = 0
            for match in _PLACEHOLDER_RE.finditer(tpl):
                literals.append(tpl[pos : match.start()])
                fields.append(match.group(1))
                pos = match.end()
            literals.append(tpl[pos:])
            lit_tuple = tuple(literals)
            field_tuple = tuple(fields)
            n_fields = len(field_tuple)

            if n_fields == 0:
                const_text = lit_tuple[0]
                return lambda _row: const_text

            if n_fields == 1:
                l0, l1 = lit_tuple
                f0 = field_tuple[0]

                def _render_one(row: dict) -> str:
                    val = row.get(f0, "")
                    t = type(val)
                    formatted = val if t is str else (_format_choices(val) if isinstance(val, list) else str(val))
                    return l0 + formatted + l1

                return _render_one

            if n_fields == 2:
                l0, l1, l2 = lit_tuple
                f0, f1 = field_tuple

                def _render_two(row: dict) -> str:
                    v0 = row.get(f0, "")
                    v1 = row.get(f1, "")
                    t0 = type(v0)
                    t1 = type(v1)
                    s0 = v0 if t0 is str else (_format_choices(v0) if isinstance(v0, list) else str(v0))
                    s1 = v1 if t1 is str else (_format_choices(v1) if isinstance(v1, list) else str(v1))
                    return l0 + s0 + l1 + s1 + l2

                return _render_two

            def _render_many(row: dict) -> str:
                parts = [lit_tuple[0]]
                for i in range(n_fields):
                    parts.append(_format_template_value(row.get(field_tuple[i], "")))
                    parts.append(lit_tuple[i + 1])
                return "".join(parts)

            return _render_many
        except Exception:
            pass

    if instruction_field:

        def _render_field(row: dict) -> str:
            if instruction_field in row:
                val = row[instruction_field]
                return val if type(val) is str else str(val)
            if "question" in row:
                val = row["question"]
            else:
                val = row.get("instruction", "")
            return val if type(val) is str else str(val)

        return _render_field

    def _render_default(row: dict) -> str:
        if "question" in row:
            val = row["question"]
        else:
            val = row.get("instruction", "")
        return val if type(val) is str else str(val)

    return _render_default


def _render_instruction(path: Path, row: dict, instruction_field: str | None) -> str:
    """Render the instruction for a row.

    Priority: ``instruction.md.tpl`` template > ``instruction_field`` > full row text.
    """
    tpl_path = path / "instruction.md.tpl"
    if tpl_path.exists():
        tpl = tpl_path.read_text()
        try:
            return _render_simple_template(tpl, row)
        except Exception:
            pass
    if instruction_field and instruction_field in row:
        return str(row[instruction_field])
    return str(row.get("question", row.get("instruction", "")))


def _render_simple_template(tpl: str, row: dict) -> str:
    """Render ``{{field}}`` placeholders. Missing fields → empty string.

    List-valued fields (e.g. MCQ ``choices``) are formatted as a
    lettered block: ``(A) ...\n(B) ...\n...``.
    """
    return _PLACEHOLDER_RE.sub(lambda match: _format_template_value(row.get(match.group(1), "")), tpl)


def _format_choices(items: list) -> str:
    """Format a list as a lettered MCQ block: ``(A) ...\n(B) ...``."""
    letters = _CHOICE_LETTERS
    return "\n".join([f"({letters[i] if i < 26 else chr(65 + i)}) {item}" for i, item in enumerate(items)])


def _build_metadata(row: dict, metadata_fields: list[str] | None) -> dict:
    """If metadata_fields is set, restrict to those keys; else pass full row."""
    if metadata_fields:
        return {k: row.get(k) for k in metadata_fields}
    return dict(row)


# ---------------------------------------------------------------------------
# Sandbox dataset (task-per-directory)
# ---------------------------------------------------------------------------


def _default_harness_for(tasks: list[Task]) -> str:
    """Pick a sane default harness given the loaded tasks.

    A task is "sandbox-style" when it (or its dataset dir) ships an
    ``environment/`` directory — i.e. it expects a container plus a shell
    verifier. Those tasks need a harness that can act inside the sandbox;
    ``react`` (one-shot LLM call, no sandbox) would silently produce empty
    output and let the verifier score the missing submission. Default to
    ``opencode`` instead.
    """
    checked: set[Path] = set()
    for task in tasks:
        if task.sub_dir:
            task_dir = task.task_dir
            if task_dir not in checked:
                checked.add(task_dir)
                if (task_dir / "environment").is_dir():
                    return "opencode"
        ds_dir = task.dataset_dir
        if ds_dir not in checked:
            checked.add(ds_dir)
            if (ds_dir / "environment").is_dir():
                return "opencode"
    return "react"


def _load_sandbox_dataset(
    path: Path,
    config: DatasetConfig,
    sandbox_backend: str | None,
    harness_name: str | None,
) -> BenchmarkResult:
    """Sandbox dataset: directory of task directories."""
    if config.tasks:
        task_dirs = [(path / ref.path).resolve() for ref in config.tasks]
    else:
        task_dirs = _discover_task_dirs(path)
    if not task_dirs:
        raise FileNotFoundError(f"No task directories found in {path}")

    tasks = [_load_task_from_dir(td, dataset_dir=path) for td in task_dirs]
    return BenchmarkResult(
        tasks=tasks,
        name=config.name,
        split=config.split,
        harness_name=harness_name or config.default_agent or _default_harness_for(tasks),
        sandbox_backend=sandbox_backend or config.default_sandbox,
        description=config.description,
        category="agentic",
    )


def _load_single_task(
    path: Path,
    sandbox_backend: str | None,
    harness_name: str | None,
) -> BenchmarkResult:
    """Single task directory at the root."""
    task = _load_task_from_dir(path, dataset_dir=path, sub_dir=None)
    return BenchmarkResult(
        tasks=[task],
        name=task.id,
        split="test",
        harness_name=harness_name or _default_harness_for([task]),
        sandbox_backend=sandbox_backend,
        description=task.metadata.get("task", {}).get("description", "") if isinstance(task.metadata.get("task"), dict) else "",
        category="agentic",
    )


def _load_auto_discover(
    path: Path,
    sandbox_backend: str | None,
    harness_name: str | None,
) -> BenchmarkResult:
    """Auto-discover subdirectories with task.toml."""
    task_dirs = _discover_task_dirs(path)
    if not task_dirs:
        raise FileNotFoundError(f"No task directories (with task.toml) found in {path}")
    tasks = [_load_task_from_dir(td, dataset_dir=path) for td in task_dirs]
    return BenchmarkResult(
        tasks=tasks,
        name=path.name,
        split="test",
        harness_name=harness_name or _default_harness_for(tasks),
        sandbox_backend=sandbox_backend,
        description=f"Auto-discovered tasks from {path.name}",
        category="agentic",
    )


def _load_task_from_dir(
    task_dir: Path,
    dataset_dir: Path,
    sub_dir: Path | None | type = ...,
) -> Task:
    """Load a Harbor-style task directory into the new ``rllm.types.Task``.

    The whole task.toml goes into ``metadata``. Convenience keys (workdir,
    agent_user, verifier_user, verifier_timeout, etc.) are also lifted to
    top-level keys so :mod:`rllm.eval._resolution` can find them directly.
    """
    config_path = task_dir / "task.toml"
    if config_path.exists():
        raw = tomllib.loads(config_path.read_text())
    else:
        raw = {}

    instruction_path = task_dir / "instruction.md"
    instruction = instruction_path.read_text() if instruction_path.exists() else ""

    name = raw.get("task", {}).get("name", task_dir.name)

    # Lift commonly-used config into top-level metadata for the Runner
    metadata: dict = dict(raw)
    env_section = dict(raw.get("environment", {}) or {})
    # Same Dockerfile lifting as _merge_task_toml_metadata (the row path):
    # FROM fills a missing docker_image so non-docker backends pull the right
    # image; WORKDIR fills a missing workdir. Explicit task.toml values win.
    dockerfile = task_dir / "environment" / "Dockerfile"
    if not dockerfile.exists():
        dockerfile = dataset_dir / "environment" / "Dockerfile"
    base_image, dockerfile_workdir = _parse_dockerfile_image_workdir(dockerfile)
    if base_image and not env_section.get("docker_image"):
        env_section["docker_image"] = base_image
    if env_section:
        metadata["environment"] = env_section
    # Only set workdir when declared (task.toml or Dockerfile WORKDIR) — see
    # _merge_task_toml_metadata for the rationale (never force /workspace).
    declared_workdir = env_section.get("workdir") or dockerfile_workdir
    if declared_workdir is not None:
        metadata["workdir"] = declared_workdir
    metadata["env_vars"] = env_section.get("env", {}) or {}
    metadata["agent_user"] = raw.get("agent", {}).get("user")
    metadata["verifier_user"] = raw.get("verifier", {}).get("user")
    metadata["verifier_timeout"] = raw.get("verifier", {}).get("timeout_sec", 600.0)
    metadata["agent_timeout"] = raw.get("agent", {}).get("timeout_sec", 600.0)
    rllm_section = raw.get("rllm", {}) or {}
    metadata["setup_commands"] = rllm_section.get("setup_commands", []) or []

    if sub_dir is ...:
        try:
            sub_dir = task_dir.relative_to(dataset_dir) if task_dir != dataset_dir else None
        except ValueError:
            sub_dir = None

    return Task(
        id=name,
        instruction=instruction,
        metadata=metadata,
        dataset_dir=dataset_dir,
        sub_dir=sub_dir,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _discover_task_dirs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / "task.toml").exists())
