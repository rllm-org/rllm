"""Tests for SearchApiSearchTool. No network: requests go to an httpx.MockTransport."""

import asyncio
import json
import threading
import time

import httpx
import pytest

from rllm.tools import SearchApiSearchTool, tool_registry
from rllm.tools.multi_tool import MultiTool

API_KEY = "test-secret-key"
IMAGE = "data:image/png;base64,iVBORw0KGgo="
GOTO = "https://www.google.com/goto?url=CAESdAHE"


def row(n: int = 1, **extra) -> dict:
    return {"position": n, "title": f"Title {n}", "link": f"https://example{n}.com/page", "domain": f"example{n}.com", "snippet": f"Snippet {n}", **extra}


def found(*rows) -> dict:
    return {"search_metadata": {"status": "Success"}, "organic_results": list(rows)}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", API_KEY)


@pytest.fixture
def make_tool():
    def _make(reply, **kwargs) -> SearchApiSearchTool:
        def handler(request: httpx.Request) -> httpx.Response:
            result = reply(request) if callable(reply) else reply
            return result if isinstance(result, httpx.Response) else httpx.Response(200, json=result)

        tool = SearchApiSearchTool(**kwargs)
        tool.client.close()
        tool.client = httpx.Client(transport=httpx.MockTransport(handler))
        return tool

    return _make


def test_is_registered_and_keeps_the_google_tool():
    assert isinstance(tool_registry.instantiate("searchapi-search"), SearchApiSearchTool)
    assert "google_search" in tool_registry
    assert MultiTool(tool_map={"web": SearchApiSearchTool}).json[0]["function"]["name"] == "web"


def test_request_and_output(make_tool):
    requests = []

    def reply(request):
        requests.append(request)
        return found(row(1, date="Dec 1, 2026"), row(2))

    result = make_tool(reply, timeout=12)(query="python & rust")

    assert result.error is None
    assert result.output == [
        {"title": "Title 1", "link": "https://example1.com/page", "snippet": "Snippet 1", "date": "Dec 1, 2026"},
        {"title": "Title 2", "link": "https://example2.com/page", "snippet": "Snippet 2"},
    ]
    (request,) = requests
    assert (request.method, request.url.host, request.url.path) == ("GET", "www.searchapi.io", "/api/v1/search")
    assert dict(request.url.params) == {"engine": "google", "q": "python & rust"}
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert request.extensions["timeout"]["read"] == 12


def test_reference_count_limits_the_results(make_tool):
    result = make_tool(found(*(row(n) for n in range(1, 11))), reference_count=3)(query="q")
    assert [r["title"] for r in result.output] == ["Title 1", "Title 2", "Title 3"]


def test_image_data_never_reaches_the_model(make_tool):
    data = found(row(favicon=IMAGE, thumbnail=IMAGE, images=[IMAGE], sitelinks={"inline": [{"title": "x", "thumbnail": IMAGE}]}), row(2, link=IMAGE))
    data["knowledge_graph"] = {"image": IMAGE}

    result = make_tool(data)(query="q")

    assert result.output == [{"title": "Title 1", "link": "https://example1.com/page", "snippet": "Snippet 1"}]
    assert "data:image" not in str(result) and "data:image" not in json.dumps(result.to_dict())


@pytest.mark.parametrize(
    ("extra", "title"),
    [
        ({"link": GOTO, "domain": "www.bbc.com"}, "Title 1 (bbc.com)"),
        ({"link": GOTO, "domain": None}, "Title 1"),
        ({"link": "https://www.google.com/maps", "domain": "www.google.com"}, "Title 1"),
        ({"link": "https://other.com/goto?url=x", "domain": "other.com"}, "Title 1"),
    ],
)
def test_redirect_links_name_the_site(make_tool, extra, title):
    (result,) = make_tool(found(row(**extra)))(query="q").output
    assert result["title"] == title
    assert result["link"] == extra["link"]


def test_incomplete_rows(make_tool):
    rows = [None, {"title": "No link"}, {"link": "https://[bad"}, {"link": "javascript:alert(1)"}, {"link": "https://example.com/a"}]
    assert make_tool(found(*rows))(query="q").output == [{"title": "https://example.com/a", "link": "https://example.com/a", "snippet": ""}]


@pytest.mark.parametrize(
    "data",
    [
        {"search_metadata": {"status": "Success"}, "error": "Google didn't return any results."},
        {"search_metadata": {"status": "Success"}},
        found(),
    ],
)
def test_no_results_is_not_an_error(make_tool, data):
    result = make_tool(data)(query="q")
    assert (result.output, result.error) == ([], None)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (httpx.Response(401, json={"error": "Invalid API key."}), "HTTP 401: Invalid API key."),
        (httpx.Response(429, json={"error": "Too many requests."}), "HTTP 429: Too many requests."),
        (httpx.Response(502, text="<html>down</html>"), "HTTP 502: Bad Gateway"),
        ({"search_metadata": {"status": "Error"}, "error": "Something failed."}, "Something failed."),
        ({"search_metadata": {"status": "Processing"}}, "unexpected response"),
        ({}, "unexpected response"),
        (["not", "a", "dict"], "unexpected response"),
        ({"search_metadata": {"status": "Success"}, "organic_results": "x"}, "unexpected response"),
        (httpx.Response(200, text="not json"), "unexpected response"),
        (found({"title": "No link"}), "without usable links"),
    ],
)
def test_failures_are_reported(make_tool, reply, message):
    result = make_tool(reply)(query="q")
    assert result.output is None
    assert message in result.error
    assert API_KEY not in result.error


def test_timeout_is_reported(make_tool):
    def reply(request):
        raise httpx.ReadTimeout("timed out", request=request)

    assert make_tool(reply)(query="q").error == "ReadTimeout - timed out"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_key_sends_no_request(make_tool, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("SEARCHAPI_API_KEY")
    else:
        monkeypatch.setenv("SEARCHAPI_API_KEY", value)

    result = make_tool(lambda request: pytest.fail("a request was sent"))(query="q")
    assert result.error == "ValueError - SEARCHAPI_API_KEY is not set"


def test_whitespace_around_the_key_is_removed(make_tool, monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", f"{API_KEY}\n")
    assert make_tool(found(row()))(query="q").error is None


def test_async_calls_run_at_the_same_time_and_keep_their_results(make_tool):
    barrier = threading.Barrier(4, timeout=5)

    def reply(request):
        barrier.wait()  # Fails unless four requests are in flight together.
        time.sleep(0.01)
        return found(row(title=request.url.params["q"]))

    tool = make_tool(reply)

    async def run():
        return await asyncio.gather(*(tool(query=f"q{i}", use_async=True) for i in range(4)))

    results = asyncio.run(run())
    assert [r.output[0]["title"] for r in results] == ["q0", "q1", "q2", "q3"]
