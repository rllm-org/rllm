"""Tests for BenchmarkLoader template compilation, I/O deduplication, and edge cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rllm.tasks.loader import (
    BenchmarkLoader,
    _build_multimodal_instruction,
    _compile_instruction_renderer,
    _default_harness_for,
    _format_choices,
    _iter_jsonl,
    _read_dataset_category,
    _read_dataset_header,
    _read_dataset_meta,
    _render_instruction,
    _render_simple_template,
)
from rllm.types import Task


def _write_dataset(root: Path, rows: list[dict], *, toml_text: str, tpl_text: str | None = None) -> Path:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "dataset.toml").write_text(toml_text, encoding="utf-8")
    if tpl_text is not None:
        (root / "instruction.md.tpl").write_text(tpl_text, encoding="utf-8")
    with (root / "data" / "test.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return root


@pytest.mark.parametrize(
    ("tpl", "rows"),
    [
        ("Static instruction with no placeholders.", [{"id": "1", "question": "ignored"}]),
        (
            "Solve: {{ question }} -> done.",
            [{"id": "1", "question": "2+2"}, {"id": "2"}, {"id": "3", "question": None}, {"id": "4", "question": ["x", "y"]}],
        ),
        (
            "Q: {{question}}\n{{choices}}\nEnd.",
            [
                {"id": "1", "question": "Pick one", "choices": ["Alpha", "Beta", "Gamma", "Delta"]},
                {"id": "2", "question": "Empty", "choices": []},
                {"id": "3", "question": "Missing choices"},
            ],
        ),
        (
            "{{a}} | {{ b }} | {{c_1}} | {{a}}",
            [{"a": 1, "b": "mid", "c_1": True}, {"a": ["p", "q"], "b": None, "c_1": 3.5}],
        ),
        (
            "Nested {{ outer {{ inner }} tail",
            [{"outer": "O", "inner": "I"}],
        ),
    ],
)
def test_compiled_renderer_matches_simple_template(tmp_path: Path, tpl: str, rows: list[dict]) -> None:
    (tmp_path / "instruction.md.tpl").write_text(tpl, encoding="utf-8")
    renderer = _compile_instruction_renderer(tmp_path, "question")
    for row in rows:
        expected = _render_simple_template(tpl, row)
        assert renderer(row) == expected
        assert _render_instruction(tmp_path, row, "question") == expected


def test_compiled_renderer_fallbacks_without_template(tmp_path: Path) -> None:
    rows = [
        {"id": "1", "question": "q1", "instruction": "inst1", "prompt": "p1"},
        {"id": "2", "instruction": "inst2", "prompt": "p2"},
        {"id": "3", "prompt": "p3"},
        {"id": "4", "question": None, "instruction": "inst4"},
    ]

    r_field = _compile_instruction_renderer(tmp_path, "prompt")
    for row in rows:
        assert r_field(row) == _render_instruction(tmp_path, row, "prompt")

    r_none = _compile_instruction_renderer(tmp_path, None)
    for row in rows:
        assert r_none(row) == _render_instruction(tmp_path, row, None)


def test_format_choices_matches_original_for_small_and_large_lists() -> None:
    for size in (0, 1, 4, 26, 30):
        items = [f"opt_{i}" for i in range(size)]
        expected = "\n".join([f"({chr(ord('A') + i)}) {item}" for i, item in enumerate(items)])
        assert _format_choices(items) == expected


def test_iter_jsonl_handles_blank_unicode_whitespace_and_malformed(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    p.write_text(
        '{"id": 1}\n\n   \t\r\n\u00a0{"id": 2}\n{"id": 3}\r\n',
        encoding="utf-8",
    )
    assert list(_iter_jsonl(p)) == [{"id": 1}, {"id": 2}, {"id": 3}]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"ok": 1}\nnot-json\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        list(_iter_jsonl(bad))


def test_load_data_dataset_reads_toml_and_template_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml_text = '[dataset]\nname = "demo"\nsplit = "test"\ninstruction_field = "question"\nmetadata_fields = ["answer"]\n'
    tpl_text = "Problem: {{question}}\n{{choices}}"
    rows = [{"id": str(i), "question": f"Q{i}", "choices": ["yes", "no"], "answer": str(i)} for i in range(50)]
    bench_dir = _write_dataset(tmp_path / "demo", rows, toml_text=toml_text, tpl_text=tpl_text)

    read_counts: dict[str, int] = {}
    orig_read_text = Path.read_text

    def counting_read_text(self: Path, *args, **kwargs):
        key = self.name
        read_counts[key] = read_counts.get(key, 0) + 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)

    res = BenchmarkLoader.load(str(bench_dir))
    assert len(res.tasks) == 50
    assert res.tasks[0].instruction == "Problem: Q0\n(A) yes\n(B) no"
    assert res.tasks[49].id == "49"
    assert res.tasks[49].metadata == {"answer": "49"}
    # 1 read from load_dataset_config + 1 consolidated read in _read_dataset_header (down from 3)
    assert read_counts["dataset.toml"] == 2
    # 1 read hoisted out of the per-row loop (down from 50)
    assert read_counts["instruction.md.tpl"] == 1


def test_read_dataset_header_and_wrappers(tmp_path: Path) -> None:
    assert _read_dataset_header(tmp_path) == (None, None, None)
    assert _read_dataset_meta(tmp_path) == (None, None)
    assert _read_dataset_category(tmp_path) is None

    (tmp_path / "dataset.toml").write_text(
        '[dataset]\ninstruction_field = "q"\nmetadata_fields = ["a"]\ncategory = "mcq"\n',
        encoding="utf-8",
    )
    assert _read_dataset_header(tmp_path) == ("q", ["a"], "mcq")
    assert _read_dataset_meta(tmp_path) == ("q", ["a"])
    assert _read_dataset_category(tmp_path) == "mcq"


def test_build_multimodal_instruction_common_and_uncommon_extensions(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "a.png").write_bytes(b"\x89PNG")
    (img_dir / "b.tiff").write_bytes(b"II*")
    (img_dir / "a.png").write_bytes(b"\x89PNG")

    row = {"images": ["images/a.png", "images/b.tiff", "images/a.png", "images/missing.png"]}
    inst = _build_multimodal_instruction("Describe", row, tmp_path)
    assert len(inst) == 3
    assert inst[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert inst[2]["image_url"]["url"].startswith("data:image/tiff;base64,")


def test_default_harness_for_deduplicates_directory_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    is_dir_calls = 0
    orig_is_dir = Path.is_dir

    def counting_is_dir(self: Path) -> bool:
        nonlocal is_dir_calls
        if self.name == "environment":
            is_dir_calls += 1
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", counting_is_dir)

    tasks = [Task(id=str(i), instruction="q", dataset_dir=tmp_path) for i in range(50)]
    assert _default_harness_for(tasks) == "react"
    assert is_dir_calls == 1

    assert _default_harness_for([]) == "react"

    sub = tmp_path / "sub_task"
    (sub / "environment").mkdir(parents=True)
    assert _default_harness_for([Task(id="s", instruction="q", dataset_dir=tmp_path, sub_dir=Path("sub_task"))]) == "opencode"

    ds2 = tmp_path / "ds2"
    ds2.mkdir()
    (ds2 / "environment").mkdir()
    mixed = [
        Task(id="0", instruction="q", dataset_dir=tmp_path),
        Task(id="1", instruction="q", dataset_dir=ds2),
    ]
    assert _default_harness_for(mixed) == "opencode"
