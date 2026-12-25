import json
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from urllib.parse import parse_qs, quote, quote_plus, urlencode, urlsplit

import pytest

from rllm.tools import SerpApiSearchTool, tool_registry
from rllm.tools.web_tools import serpapi_tool

API_KEY = "private /+&test-key"
SECRET_FORMS = (API_KEY, quote(API_KEY, safe=""), quote_plus(API_KEY))
ERROR_DETAILS = " ".join(SECRET_FORMS)


@pytest.fixture
def serve_serpapi(monkeypatch):
    @contextmanager
    def serve(payload, status=200, reason=None, headers=None):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                requests.append((self.command, url.path, parse_qs(url.query)))
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status, reason)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            # Keep real HTTP serialization and parsing, but send the request to loopback without TLS.
            def connect(host, *, timeout):
                assert host == "serpapi.com"
                return HTTPConnection("127.0.0.1", server.server_port, timeout=timeout)

            monkeypatch.setattr(serpapi_tool, "HTTPSConnection", connect)
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                yield requests
            finally:
                server.shutdown()
                thread.join()

    return serve


def test_search_from_registry(monkeypatch, serve_serpapi):
    monkeypatch.setenv("SERPAPI_API_KEY", API_KEY)
    query = "rLLM tools & agents?"
    payload = {
        "organic_results": [
            {"title": "No link"},
            {"title": "rLLM", "link": "https://rllm-project.com/", "snippet": "Reinforcement learning for language agents", "date": "2026-12-25", "displayed_link": "rllm-project.com"},
            {"link": "https://rllm-project.com/docs"},
            {"link": "https://example.com/outside-the-limit"},
        ],
    }
    tool = tool_registry.instantiate("serpapi_search", reference_count=2)
    assert tool is not None
    schema = tool.json["function"]
    assert schema["parameters"]["required"] == ["query"]
    assert all(secret not in json.dumps(tool.json) for secret in SECRET_FORMS)

    with serve_serpapi(payload) as requests:
        result = tool(query=query)
        assert requests == [("GET", "/search", {"engine": ["google"], "q": [query], "num": ["2"], "source": ["rllm"], "api_key": [API_KEY]})]

    assert result.name == schema["name"]
    assert result.error is None
    assert result.output == [
        {"title": "rLLM", "url": "https://rllm-project.com/", "snippet": "Reinforcement learning for language agents", "date": "2026-12-25", "displayed_link": "rllm-project.com"},
        {"title": "", "url": "https://rllm-project.com/docs", "snippet": ""},
    ]


def test_custom_engine_and_constructor_key(monkeypatch, serve_serpapi):
    monkeypatch.setenv("SERPAPI_API_KEY", "unused-environment-key")
    tool = SerpApiSearchTool(engine="search_index", api_key=API_KEY)
    with serve_serpapi({"organic_results": [{"link": "https://example.com/"}]}) as requests:
        result = tool("language agents")
        assert requests[0][2]["engine"] == ["search_index"]
        assert requests[0][2]["api_key"] == [API_KEY]
    assert result.output == [{"title": "", "url": "https://example.com/", "snippet": ""}]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"organic_results": []},
        {"search_metadata": {"status": "Success"}, "error": "Google hasn't returned any results for this query."},
    ],
)
def test_empty_results(serve_serpapi, payload):
    with serve_serpapi(payload):
        result = SerpApiSearchTool(api_key=API_KEY)("no matches")
    assert result.output == []
    assert result.error is None


def test_missing_api_key(monkeypatch, serve_serpapi):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    with serve_serpapi({}) as requests:
        result = SerpApiSearchTool()("language agents")
        assert requests == []
    assert result.output is None
    assert result.error is not None and "SERPAPI_API_KEY" in result.error


def test_invalid_unicode_query(serve_serpapi):
    with serve_serpapi({}) as requests:
        result = SerpApiSearchTool(api_key=API_KEY)("\ud800")
        assert requests == []
    assert result.output is None
    assert result.error == "SerpApi request parameters must be valid UTF-8."


@pytest.mark.parametrize("status", [401, 429, 302])
def test_http_errors_do_not_expose_credentials(serve_serpapi, monkeypatch, caplog, capsys, status):
    caplog.set_level("DEBUG")
    monkeypatch.setattr(HTTPConnection, "debuglevel", 1)
    query = urlencode({"api_key": API_KEY})
    headers = {"Location": f"/redirected?{query}"} if status == 302 else None
    with serve_serpapi({"error": ERROR_DETAILS}, status=status, reason=ERROR_DETAILS, headers=headers) as requests:
        result = SerpApiSearchTool(api_key=API_KEY)("language agents")
        assert len(requests) == 1

    assert result.output is None
    assert result.error == f"SerpApi request failed (HTTP {status})."
    captured = capsys.readouterr()
    assert all(secret not in str(result) + caplog.text + captured.out + captured.err for secret in SECRET_FORMS)


@pytest.mark.parametrize("exception", [TimeoutError, ConnectionError])
def test_transport_errors_do_not_expose_request_url(monkeypatch, caplog, exception):
    caplog.set_level("DEBUG")

    class FailingConnection(HTTPSConnection):
        def request(self, method, url):
            raise exception(f"{url}: {ERROR_DETAILS}")

    monkeypatch.setattr(serpapi_tool, "HTTPSConnection", FailingConnection)
    result = SerpApiSearchTool(api_key=API_KEY)("language agents")
    assert result.output is None
    assert result.error == ("SerpApi request timed out." if exception is TimeoutError else "SerpApi request failed.")
    assert all(secret not in str(result) + caplog.text for secret in SECRET_FORMS)


@pytest.mark.parametrize(
    "payload",
    [{"search_metadata": {"status": "Error"}, "error": ERROR_DETAILS}, ERROR_DETAILS.encode(), {"organic_results": ERROR_DETAILS}],
)
def test_api_and_decoding_errors_do_not_expose_response(serve_serpapi, caplog, payload):
    caplog.set_level("DEBUG")
    with serve_serpapi(payload):
        result = SerpApiSearchTool(api_key=API_KEY)("language agents")
    assert result.output is None
    assert result.error
    assert all(secret not in str(result) + caplog.text for secret in SECRET_FORMS)
