"""Regression and scale tests for SqliteTraceStore."""

from __future__ import annotations

import pytest
import pytest_asyncio
from rllm_model_gateway.store.sqlite_store import SqliteTraceStore


@pytest_asyncio.fixture
async def store(tmp_path):
    db_path = str(tmp_path / "traces.db")
    s = SqliteTraceStore(db_path=db_path)
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_delete_session_exceeding_sqlite_variable_limit(store: SqliteTraceStore) -> None:
    """Deleting >32,766 unique traces in one session must not hit SQLITE_MAX_VARIABLE_NUMBER."""
    n_total = 35_000
    n_shared = 100
    n_unique = n_total - n_shared

    conn = await store._get_conn()
    await conn.executemany(
        "INSERT INTO traces (trace_id, data, created_at) VALUES (?, ?, ?)",
        [(f"t_{i}", '{"i": 1}', float(i)) for i in range(n_total)],
    )
    await conn.executemany(
        "INSERT INTO trace_sessions (trace_id, session_id, created_at) VALUES (?, ?, ?)",
        [(f"t_{i}", "large_sess", float(i)) for i in range(n_total)],
    )
    await conn.executemany(
        "INSERT INTO trace_sessions (trace_id, session_id, created_at) VALUES (?, ?, ?)",
        [(f"t_{i}", "other_sess", float(i)) for i in range(n_shared)],
    )
    await conn.commit()

    deleted = await store.delete_session("large_sess")
    assert deleted == n_unique

    # Shared traces remain accessible from other_sess, while large_sess is empty.
    other_traces = await store.get_session_traces("other_sess")
    assert len(other_traces) == n_shared
    assert await store.get_session_traces("large_sess") == []
    assert await store.get_trace("t_0") is not None
    assert await store.get_trace(f"t_{n_shared}") is None


@pytest.mark.asyncio
async def test_delete_session_shared_traces_and_idempotency(store: SqliteTraceStore) -> None:
    await store.store_trace("u1", "s1", {"v": 1})
    await store.store_trace("shared", "s1", {"v": "shared"})
    await store.store_trace("shared", "s2", {"v": "shared"})
    await store.store_trace("u2", "s2", {"v": 2})

    assert await store.delete_session("s1") == 1
    assert await store.get_trace("u1") is None
    assert await store.get_trace("shared") == {"v": "shared"}
    assert await store.get_session_traces("s1") == []
    assert [t["v"] for t in await store.get_session_traces("s2")] == ["shared", 2]

    # Deleting s2 now removes both u2 and previously-shared trace.
    assert await store.delete_session("s2") == 2
    assert await store.get_trace("shared") is None
    assert await store.get_trace("u2") is None
    assert await store.delete_session("nonexistent") == 0


@pytest.mark.asyncio
async def test_store_trace_overwrite_preserves_created_at_and_shares_timestamp(store: SqliteTraceStore) -> None:
    await store.store_trace("t1", "s1", {"step": 1})
    await store.store_trace("t2", "s1", {"step": 2})

    # Capture original created_at for t1
    conn = await store._get_conn()
    async with conn.execute("SELECT created_at FROM traces WHERE trace_id = ?", ("t1",)) as cur:
        t1_created = (await cur.fetchone())[0]

    # Overwrite t1 and share it into s2
    await store.store_trace("t1", "s1", {"step": 10})
    await store.store_trace("t1", "s2", {"step": 10})

    async with conn.execute("SELECT created_at FROM traces WHERE trace_id = ?", ("t1",)) as cur:
        assert (await cur.fetchone())[0] == t1_created
    async with conn.execute("SELECT created_at FROM trace_sessions WHERE trace_id = ? AND session_id = ?", ("t1", "s2")) as cur:
        assert (await cur.fetchone())[0] == t1_created

    assert await store.get_trace("t1") == {"step": 10}
    assert await store.get_session_traces("s2") == [{"step": 10}]


@pytest.mark.asyncio
async def test_get_session_traces_non_positive_limit_and_row_factory(store: SqliteTraceStore) -> None:
    await store.store_trace("t1", "s1", {"k": "v"})
    conn = await store._get_conn()
    assert conn.row_factory is None

    assert await store.get_session_traces("s1", limit=0) == []
    assert await store.get_session_traces("s1", limit=-5) == []
    assert await store.get_session_traces("s1") == [{"k": "v"}]
    assert await store.get_trace("t1") == {"k": "v"}
    assert await store.get_trace("missing") is None
    assert conn.row_factory is None
