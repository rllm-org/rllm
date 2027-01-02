"""Equivalence and edge-case tests for Dataset and StatefulTaskDataLoader optimizations."""

from __future__ import annotations

import random

import pytest

from rllm.data import Dataset, StatefulTaskDataLoader
from rllm.data.dataset import DatasetRegistry


def _make_rows(n: int) -> list[dict]:
    return [{"id": i, "text": f"row_{i}", "score": float(i)} for i in range(n)]


def test_repeat_preserves_adjacent_distinct_copies_and_errors() -> None:
    ds = Dataset(_make_rows(4), name="demo", split="train")
    with pytest.raises(ValueError, match="positive"):
        ds.repeat(0)
    with pytest.raises(ValueError, match="positive"):
        ds.repeat(-2)

    r1 = ds.repeat(1)
    assert r1.name == "demo" and r1.split == "train"
    assert r1.data == ds.data
    assert all(a is not b for a, b in zip(r1.data, ds.data, strict=True))

    r3 = ds.repeat(3)
    assert len(r3) == 12
    assert [row["id"] for row in r3.data] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    for i in range(4):
        a, b, c = r3.data[3 * i], r3.data[3 * i + 1], r3.data[3 * i + 2]
        assert a is not b and b is not c and a is not ds.data[i]
    r3.data[0]["text"] = "mutated"
    assert r3.data[1]["text"] == "row_0"
    assert ds.data[0]["text"] == "row_0"

    assert Dataset([], name="empty", split="test").repeat(3).data == []


def test_shuffle_matches_reference_index_permutation() -> None:
    ds = Dataset(_make_rows(100), name="demo", split="train")

    for seed in (0, 7, 42, 999):
        indices = list(range(len(ds)))
        random.Random(seed).shuffle(indices)
        expected = [ds.data[i] for i in indices]
        got = ds.shuffle(seed=seed)
        assert got.data == expected
        assert got.name == "demo" and got.split == "train"

    # Global RNG parity when seed is None
    indices = list(range(len(ds)))
    random.seed(12345)
    random.shuffle(indices)
    expected_global = [ds.data[i] for i in indices]

    random.seed(12345)
    got_global = ds.shuffle()
    assert got_global.data == expected_global


def test_select_range_positive_negative_steps_and_bounds() -> None:
    for n in (0, 1, 2, 5, 11):
        ds = Dataset(_make_rows(n))
        for step in (-7, -3, -2, -1, 1, 2, 3, 7):
            for start in (-12, -3, -1, 0, 1, 4, 10):
                for stop in (-12, -3, -1, 0, 1, 4, 10):
                    r = range(start, stop, step)
                    expected = [ds.data[i] for i in r if 0 <= i < n]
                    assert ds.select(r).data == expected, f"Mismatch for n={n}, range({start}, {stop}, {step})"

    ds = Dataset(_make_rows(5))
    assert ds.select([-2, -1, 0, 2, 4, 5, 100, 1]).data == [ds.data[0], ds.data[2], ds.data[4], ds.data[1]]
    assert ds.select([]).data == []


def test_load_arrow_ipc_roundtrip_binary_and_empty(tmp_path) -> None:
    rows = [
        {"id": 0, "text": "a", "blob": b"\x89PNG\x00"},
        {"id": 1, "text": "b", "blob": b"\xff\xfe"},
    ]
    arrow_path = str(tmp_path / "sample.arrow")
    DatasetRegistry._save_arrow_ipc(rows, arrow_path)
    assert DatasetRegistry._load_arrow_ipc(arrow_path) == rows

    empty_path = str(tmp_path / "empty.arrow")
    DatasetRegistry._save_arrow_ipc([], empty_path)
    assert DatasetRegistry._load_arrow_ipc(empty_path) == []


def test_stateful_dataloader_matches_reference_and_supports_subclasses() -> None:
    ds = Dataset(_make_rows(23), name="train_ds", split="train")
    bs = 5

    # Full 3-epoch determinism & exact order parity
    dl = StatefulTaskDataLoader(ds, batch_size=bs, shuffle=True, seed=17, drop_last=True)
    got_epochs = []
    for _ in range(3):
        got_epochs.append(list(dl))

    dl_ref = StatefulTaskDataLoader(ds, batch_size=bs, shuffle=True, seed=17, drop_last=True)
    for epoch in range(3):
        order = list(range(len(ds)))
        random.Random(17 + epoch).shuffle(order)
        expected_batches = [[ds[i] for i in order[pos : pos + bs]] for pos in range(0, len(ds) - bs + 1, bs)]
        assert got_epochs[epoch] == expected_batches
        assert list(dl_ref) == expected_batches

    # Mid-epoch checkpoint & resume parity (drop_last=False)
    dl_a = StatefulTaskDataLoader(ds, batch_size=4, shuffle=True, seed=5, drop_last=False)
    it = iter(dl_a)
    b0 = next(it)
    b1 = next(it)
    saved = dl_a.state_dict()
    rest_a = list(it)

    dl_b = StatefulTaskDataLoader(ds, batch_size=4, shuffle=True, seed=99, drop_last=False)
    dl_b.load_state_dict(saved)
    rest_b = list(dl_b)
    assert [b0, b1] + rest_a == [b0, b1] + rest_b

    # Custom Dataset subclass overriding __getitem__ uses fallback path
    class _ScaledDataset(Dataset):
        def __getitem__(self, idx: int) -> dict:
            row = dict(self.data[idx])
            row["scaled"] = True
            return row

    sub_ds = _ScaledDataset(_make_rows(6))
    sub_dl = StatefulTaskDataLoader(sub_ds, batch_size=2, shuffle=True, seed=3, drop_last=True)
    batches = list(sub_dl)
    assert len(batches) == 3
    assert all(row["scaled"] is True for batch in batches for row in batch)
