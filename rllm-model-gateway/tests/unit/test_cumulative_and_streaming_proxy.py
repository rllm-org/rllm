"""Regression tests for cumulative streaming trace capture, accumulator error safety,
local streaming accumulator ingestion, and router count cleanup on stream errors.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi import Request
from fastapi.responses import JSONResponse
from rllm_model_gateway import GatewayConfig, create_app

from tests.helpers.mock_vllm import MockVLLMServer


class _MockRendered:
    def __init__(self, token_ids: list[int]):
        self.token_ids = token_ids


class _MockRenderer:
    def bridge_to_next_turn(self, prev_prompt_ids, prev_completion_ids, new_messages, *, tools=None):
        if not new_messages or any(m.get("role") == "assistant" for m in new_messages):
            return None
        return _MockRendered(list(prev_prompt_ids) + list(prev_completion_ids) + [99, 100])


@pytest.fixture
def mock_vllm_with_failure():
    server = MockVLLMServer(port=0)
    server.start()
    server.app.state.should_fail_completions = False
    for route in server.app.routes:
        if getattr(route, "path", None) == "/v1/completions":
            orig_ep = route.endpoint

            async def _wrapped(request: Request, _orig_ep=orig_ep):
                if server.app.state.should_fail_completions:
                    return JSONResponse(status_code=500, content={"error": "simulated failure"})
                return await _orig_ep(request)

            route.endpoint = _wrapped
            route.dependant.call = _wrapped
            break
    yield server
    server.stop()


def _make_app(upstream_url: str, *, local_handler=None):
    workers = [] if local_handler is not None else [{"url": f"{upstream_url}/v1", "worker_id": "w0"}]
    config = GatewayConfig(
        store_worker="memory",
        workers=workers,
        health_check_interval=999,
        sync_traces=True,
        cumulative_token_mode=False,
    )
    app = create_app(config, local_handler=local_handler)
    app.state.proxy.renderer = _MockRenderer()
    app.state.proxy.cumulative_token_mode = True
    return app


@pytest.mark.asyncio
async def test_cumulative_streaming_preserves_trace_content_and_strips_unrequested_logprobs(
    mock_vllm_with_failure: MockVLLMServer,
):
    app = _make_app(mock_vllm_with_failure.url)
    await app.state.proxy.start()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            turn1 = await client.post(
                "/sessions/cum-s1/v1/chat/completions",
                json={"model": "mock-model", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert turn1.status_code == 200

            turn2 = await client.post(
                "/sessions/cum-s1/v1/chat/completions",
                json={
                    "model": "mock-model",
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hello from mock!"},
                        {"role": "user", "content": "Follow up"},
                    ],
                    "stream": True,
                },
            )
            assert turn2.status_code == 200

            sse_chunks = [json.loads(line[6:]) for line in turn2.text.splitlines() if line.startswith("data: ") and line.strip() != "data: [DONE]"]
            streamed_choices = [c for ch in sse_chunks for c in (ch.get("choices") or [])]
            assert streamed_choices
            assert all("logprobs" not in c for c in streamed_choices)

            traces = (await client.get("/sessions/cum-s1/traces")).json()
            assert len(traces) == 2
            assert traces[1]["response_message"]["role"] == "assistant"
            assert traces[1]["response_message"]["content"] == "Hello from mock!"
            assert traces[1]["prompt_token_ids"][:8] == [1, 2, 3, 4, 5, 10, 11, 12]
            assert traces[1]["completion_token_ids"] == [10, 11, 12]
            assert traces[1]["logprobs"] == [-0.5, -0.3, -0.1]
    finally:
        await app.state.proxy.stop()


@pytest.mark.asyncio
async def test_cumulative_streaming_preserves_logprobs_when_requested(
    mock_vllm_with_failure: MockVLLMServer,
):
    app = _make_app(mock_vllm_with_failure.url)
    await app.state.proxy.start()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            await client.post(
                "/sessions/cum-lp/v1/chat/completions",
                json={"model": "mock-model", "messages": [{"role": "user", "content": "Hello"}], "logprobs": True},
            )
            turn2 = await client.post(
                "/sessions/cum-lp/v1/chat/completions",
                json={
                    "model": "mock-model",
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hello from mock!"},
                        {"role": "user", "content": "More"},
                    ],
                    "logprobs": True,
                    "stream": True,
                },
            )
            assert turn2.status_code == 200
            sse_chunks = [json.loads(line[6:]) for line in turn2.text.splitlines() if line.startswith("data: ") and line.strip() != "data: [DONE]"]
            lp_chunks = [c["logprobs"] for ch in sse_chunks for c in (ch.get("choices") or []) if c.get("logprobs") is not None]
            assert lp_chunks
    finally:
        await app.state.proxy.stop()


@pytest.mark.asyncio
async def test_cumulative_non_streaming_error_does_not_corrupt_accumulator(
    mock_vllm_with_failure: MockVLLMServer,
):
    app = _make_app(mock_vllm_with_failure.url)
    await app.state.proxy.start()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post(
                "/sessions/cum-err/v1/chat/completions",
                json={"model": "mock-model", "messages": [{"role": "user", "content": "Hello"}]},
            )
            assert r1.status_code == 200

            acc = app.state.proxy._accumulators["cum-err"]
            prev_prompt = list(acc.prev_prompt_ids)
            prev_completion = list(acc.prev_completion_ids)
            prev_msg_count = acc.message_count

            mock_vllm_with_failure.app.state.should_fail_completions = True
            r2 = await client.post(
                "/sessions/cum-err/v1/chat/completions",
                json={
                    "model": "mock-model",
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hello from mock!"},
                        {"role": "user", "content": "Follow up"},
                    ],
                },
            )
            assert r2.status_code == 500
            assert acc.prev_prompt_ids == prev_prompt
            assert acc.prev_completion_ids == prev_completion
            assert acc.message_count == prev_msg_count
    finally:
        await app.state.proxy.stop()


@pytest.mark.asyncio
async def test_local_streaming_ingests_turn0_for_cumulative_mode():
    async def local_handler(request_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 0,
            "model": "local-model",
            "prompt_token_ids": [1, 2, 3],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi"},
                    "finish_reason": "stop",
                    "token_ids": [4, 5],
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    app = _make_app("", local_handler=local_handler)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post(
                "/sessions/local-s1/v1/chat/completions",
                json={"model": "local-model", "messages": [{"role": "user", "content": "Hello"}], "stream": True},
            )
            assert r1.status_code == 200
            acc = app.state.proxy._accumulators["local-s1"]
            assert acc.turn_count == 1
            assert acc.prev_prompt_ids == [1, 2, 3]
            assert acc.prev_completion_ids == [4, 5]
            assert acc.cumulative_ids == [1, 2, 3, 4, 5]
            assert acc.message_count == 1
            assert acc.is_cumulative(
                [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                    {"role": "user", "content": "Again"},
                ]
            )
    finally:
        await app.state.proxy.stop()


@pytest.mark.asyncio
async def test_streaming_releases_worker_on_non_retried_error_and_cancellation(
    mock_vllm_with_failure: MockVLLMServer,
    monkeypatch: pytest.MonkeyPatch,
):
    app = _make_app(mock_vllm_with_failure.url)
    await app.state.proxy.start()
    router = app.state.router
    worker_url = router.workers[0].url
    orig_stream = app.state.proxy._http.stream

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1. Non-retried exception during stream setup
            def fail_protocol(*args, **kwargs):
                raise httpx.LocalProtocolError("bad protocol")

            app.state.proxy._http.stream = fail_protocol
            with pytest.raises(httpx.LocalProtocolError):
                await client.post(
                    "/sessions/s-err1/v1/chat/completions",
                    json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
            assert router.active_counts[worker_url] == 0

            # 2. Non-retried exception during cumulative stream setup
            await client.post(
                "/sessions/s-err2/v1/chat/completions",
                json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert router.active_counts[worker_url] == 0

            app.state.proxy._http.stream = fail_protocol
            with pytest.raises(httpx.LocalProtocolError):
                await client.post(
                    "/sessions/s-err2/v1/chat/completions",
                    json={
                        "model": "mock-model",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "Hello from mock!"},
                            {"role": "user", "content": "next"},
                        ],
                        "stream": True,
                    },
                )
            assert router.active_counts[worker_url] == 0

            # 3. Cancellation during retry stream setup closes retry client and releases worker count
            import asyncio

            class _FailingRetryContext:
                async def __aenter__(self):
                    raise asyncio.CancelledError()

                async def __aexit__(self, *args):
                    return False

            class _FirstFailContext:
                async def __aenter__(self):
                    raise httpx.ConnectError("stale")

                async def __aexit__(self, *args):
                    return False

            closed = False

            class _TrackingRetryClient(httpx.AsyncClient):
                def stream(self, *args, **kwargs):
                    return _FailingRetryContext()

                async def aclose(self) -> None:
                    nonlocal closed
                    closed = True
                    await super().aclose()

            def fail_first(*args, **kwargs):
                return _FirstFailContext()

            app.state.proxy._http.stream = fail_first
            with monkeypatch.context() as mp:
                mp.setattr("rllm_model_gateway.proxy.httpx.AsyncClient", _TrackingRetryClient)
                with pytest.raises(asyncio.CancelledError):
                    await client.post(
                        "/sessions/s-cancel/v1/chat/completions",
                        json={"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    )
            assert closed is True
            assert router.active_counts[worker_url] == 0
    finally:
        app.state.proxy._http.stream = orig_stream
        await app.state.proxy.stop()
