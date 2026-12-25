import json
import os
from contextlib import closing
from http.client import HTTPException, HTTPSConnection
from typing import Any
from urllib.parse import urlencode

from rllm.tools.tool_base import Tool, ToolOutput


class SerpApiSearchTool(Tool):
    """Search the web with SerpApi and return normalized organic results."""

    NAME = "serpapi_search"
    DESCRIPTION = "Search the web with SerpApi and return result titles, URLs, and snippets."

    def __init__(
        self,
        name: str = NAME,
        description: str = DESCRIPTION,
        timeout: float = 5,
        reference_count: int = 8,
        *,
        engine: str = "google",
        api_key: str | None = None,
    ):
        """Initialize the tool without making a request.

        Args:
            name (str): Name used to call the tool.
            description (str): Description exposed in the tool schema.
            timeout (float): Network timeout in seconds.
            reference_count (int): Maximum number of results to return.
            engine (str): SerpApi engine to query.
            api_key (str | None): SerpApi API key. If omitted, use SERPAPI_API_KEY.
        """
        self.timeout = timeout
        self.reference_count = reference_count
        self.engine = engine
        self._api_key = api_key
        super().__init__(name=name, description=description)

    @property
    def json(self) -> dict[str, Any]:
        """Return the function schema exposed to the agent."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "Query to search for."}},
                    "required": ["query"],
                },
            },
        }

    def forward(self, query: str) -> ToolOutput:
        """Search SerpApi for a query.

        Args:
            query (str): The search query.

        Returns:
            ToolOutput: Organic results, or a credential-safe error message.
        """
        name = self.name or self.NAME
        api_key = self._api_key if self._api_key is not None else os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return ToolOutput(name=name, error="Set SERPAPI_API_KEY or pass api_key to SerpApiSearchTool.")

        try:
            params = urlencode({"engine": self.engine, "q": query, "num": self.reference_count, "source": "rllm", "api_key": api_key})
        except UnicodeEncodeError:
            return ToolOutput(name=name, error="SerpApi request parameters must be valid UTF-8.")

        try:
            # The URL contains a credential: avoid automatic URL logging and redirects.
            with closing(HTTPSConnection("serpapi.com", timeout=self.timeout)) as connection:
                connection.set_debuglevel(0)
                connection.request("GET", f"/search?{params}")
                with connection.getresponse() as response:
                    if not 200 <= response.status < 300:
                        return ToolOutput(name=name, error=f"SerpApi request failed (HTTP {response.status}).")
                    payload = json.loads(response.read())
        except TimeoutError:
            return ToolOutput(name=name, error="SerpApi request timed out.")
        except (OSError, HTTPException):
            return ToolOutput(name=name, error="SerpApi request failed.")
        except (ValueError, RecursionError):
            return ToolOutput(name=name, error="SerpApi returned an invalid response.")

        if not isinstance(payload, dict):
            return ToolOutput(name=name, error="SerpApi returned an invalid response.")
        if "error" in payload:
            # A successful search can include an informational error when it found no matches.
            metadata = payload.get("search_metadata")
            if not isinstance(metadata, dict) or metadata.get("status") != "Success":
                return ToolOutput(name=name, error="SerpApi reported a search error.")
        organic_results = payload.get("organic_results", [])
        if not isinstance(organic_results, list):
            return ToolOutput(name=name, error="SerpApi returned an invalid response.")

        results: list[dict[str, str]] = []
        for item in organic_results:
            if len(results) >= self.reference_count:
                break
            if not isinstance(item, dict):
                continue
            url = item.get("link")
            if not isinstance(url, str) or not url:
                continue
            title, snippet = item.get("title"), item.get("snippet")
            result = {"title": title if isinstance(title, str) else "", "url": url, "snippet": snippet if isinstance(snippet, str) else ""}
            for field in ("date", "displayed_link"):
                value = item.get(field)
                if isinstance(value, str) and value:
                    result[field] = value
            results.append(result)
        return ToolOutput(name=name, output=results)
