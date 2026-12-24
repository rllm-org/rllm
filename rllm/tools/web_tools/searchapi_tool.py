import asyncio
import os
from typing import Any
from urllib.parse import urlparse

import httpx

from rllm.tools.tool_base import Tool, ToolOutput

REFERENCE_COUNT = 8
DEFAULT_TIMEOUT = 30
SEARCHAPI_ENDPOINT = "https://www.searchapi.io/api/v1/search"
NO_RESULTS_ERROR = "Google didn't return any results."


class SearchApiSearchTool(Tool):
    """A tool for searching Google through SearchApi."""

    NAME = "searchapi-search"
    DESCRIPTION = "Search the web with Google, returning the title, link and a short snippet of the top results"

    def __init__(self, name: str = NAME, description: str = DESCRIPTION, timeout: float = DEFAULT_TIMEOUT, reference_count: int = REFERENCE_COUNT):
        """
        Initialize the SearchApi search tool.

        Args:
            name (str): The name of the tool, defaults to SearchApiSearchTool.NAME.
            description (str): A description of the tool's purpose, defaults to SearchApiSearchTool.DESCRIPTION.
            timeout (float): Maximum time in seconds to wait for search results, defaults to DEFAULT_TIMEOUT.
            reference_count (int): Maximum number of results to return, defaults to REFERENCE_COUNT. One search returns a single Google page, so about 10 at most.
        """
        self.timeout = timeout
        self.reference_count = reference_count
        self.client = httpx.Client()
        super().__init__(name=name, description=description)

    @property
    def json(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The search query"},
                    },
                    "required": ["query"],
                },
            },
        }

    def _search(self, query: str) -> list[dict[str, str]]:
        api_key = os.getenv("SEARCHAPI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("SEARCHAPI_API_KEY is not set")

        response = self.client.get(
            url=SEARCHAPI_ENDPOINT,
            params={"engine": "google", "q": query},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self.timeout,
        )
        try:
            data = response.json()
        except ValueError:
            data = None
        error = data.get("error") if isinstance(data, dict) else None

        if not response.is_success:
            raise RuntimeError(f"SearchApi returned HTTP {response.status_code}: {error or response.reason_phrase}")
        if not isinstance(data, dict):
            raise RuntimeError("SearchApi returned an unexpected response")
        if error and error != NO_RESULTS_ERROR:
            raise RuntimeError(f"SearchApi error: {error}")

        rows = data.get("organic_results")
        if rows is None:
            # A search that found nothing has no list, but its status is still "Success".
            metadata = data.get("search_metadata")
            if isinstance(metadata, dict) and metadata.get("status") == "Success":
                return []
            raise RuntimeError("SearchApi returned an unexpected response")
        if not isinstance(rows, list):
            raise RuntimeError("SearchApi returned an unexpected response")

        results = [result for row in rows if (result := _parse_row(row))]
        if rows and not results:
            raise RuntimeError("SearchApi returned results without usable links")
        return results[: self.reference_count]

    def forward(self, query: str) -> ToolOutput:
        """
        Search Google through SearchApi.

        Args:
            query (str): The search query.

        Returns:
            ToolOutput: A list of results with title, link and snippet (and date when Google shows one), or an error message.
        """
        name = self.name or self.NAME
        try:
            return ToolOutput(name=name, output=self._search(query))
        except Exception as e:
            return ToolOutput(name=name, error=f"{type(e).__name__} - {str(e)}")

    async def async_forward(self, query: str) -> ToolOutput:
        """Run the search in a thread, so that it does not block other rollouts on the event loop."""
        return await asyncio.to_thread(self.forward, query)

    def __del__(self):
        try:
            self.client.close()
        except Exception:
            pass


def _parse_row(row: Any) -> dict[str, str] | None:
    """Copy only the text fields. The raw rows also carry base64 favicons and thumbnails, which would flood the model context."""
    if not isinstance(row, dict):
        return None

    link = _text(row.get("link"))
    try:
        url = urlparse(link)
        host = url.hostname or ""
    except ValueError:
        return None
    if url.scheme not in ("http", "https") or not host:
        return None

    title = _text(row.get("title")) or link
    site = _text(row.get("domain")).removeprefix("www.")
    if site and host.removeprefix("www.") == "google.com" and url.path == "/goto":
        # A Google redirect link hides the destination, so name the site next to the title.
        title = f"{title} ({site})"

    result = {"title": title, "link": link, "snippet": _text(row.get("snippet"))}
    if date := _text(row.get("date")):
        result["date"] = date
    return result


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


if __name__ == "__main__":
    search = SearchApiSearchTool()
    print(search(query="Latest developments in AI research"))
