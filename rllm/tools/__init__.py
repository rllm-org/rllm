from rllm.tools.code_tools import (
    PythonInterpreter,
)
from rllm.tools.registry import ToolRegistry
from rllm.tools.web_tools import (
    FirecrawlTool,
    GoogleSearchTool,
    SearchApiSearchTool,
    TavilyExtractTool,
    TavilySearchTool,
)

# Define default tools dict
DEFAULT_TOOLS = {
    "python": PythonInterpreter,
    "google_search": GoogleSearchTool,
    "searchapi-search": SearchApiSearchTool,
    "firecrawl": FirecrawlTool,
    "tavily-extract": TavilyExtractTool,
    "tavily-search": TavilySearchTool,
}

# Create the singleton registry instance and register all default tools
tool_registry = ToolRegistry()
tool_registry.register_all(DEFAULT_TOOLS)

__all__ = ["PythonInterpreter", "GoogleSearchTool", "FirecrawlTool", "SearchApiSearchTool", "TavilyExtractTool", "TavilySearchTool", "ToolRegistry", "tool_registry"]
