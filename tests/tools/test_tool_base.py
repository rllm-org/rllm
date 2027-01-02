"""Unit tests for Tool.__call__ sync/async detection and dispatch."""

from __future__ import annotations

import asyncio
import functools
import inspect

import pytest

from rllm.tools.tool_base import Tool, ToolOutput


def _make_json(name: str, description: str = "test tool") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }


class _SyncOnlyTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    def forward(self, x: str) -> ToolOutput:
        return ToolOutput(name=self.name, output=f"sync:{x}")


class _AsyncOnlyTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    async def async_forward(self, x: str) -> ToolOutput:
        return ToolOutput(name=self.name, output=f"async:{x}")


class _BothTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    def forward(self, x: str) -> ToolOutput:
        return ToolOutput(name=self.name, output=f"sync:{x}")

    async def async_forward(self, x: str) -> ToolOutput:
        return ToolOutput(name=self.name, output=f"async:{x}")


class _UnimplementedTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)


class _ChildSyncOnlyTool(_SyncOnlyTool):
    pass


class _ChildAsyncOnlyTool(_AsyncOnlyTool):
    pass


class _ChildResetAsyncTool(_BothTool):
    async_forward = Tool.async_forward


class _StaticMethodTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    @staticmethod
    def forward(x: str) -> ToolOutput:
        return ToolOutput(name="static", output=f"static:{x}")


class _ClassMethodTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    @classmethod
    def forward(cls, x: str) -> ToolOutput:
        return ToolOutput(name=cls.__name__, output=f"cls:{x}")


class _PartialSyncTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    def _impl(self, x: str, suffix: str = "!") -> ToolOutput:
        return ToolOutput(name=self.name, output=f"{x}{suffix}")

    forward = functools.partialmethod(_impl, suffix="?")


class _PartialAsyncTool(Tool):
    @property
    def json(self):
        return _make_json(self.name, self.description)

    async def async_forward(self, x: str) -> ToolOutput:
        return ToolOutput(name=self.name, output=f"partial_async:{x}")


class _DisabledAsyncTool(_SyncOnlyTool):
    async_forward = None


class _DisabledSyncTool(_AsyncOnlyTool):
    forward = None


def _add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a (int): First number.
        b (int): Second number.

    Returns:
        int: Sum of a and b.
    """
    return a + b


def test_sync_only_tool_dispatch():
    tool = _SyncOnlyTool(name="sync_tool", description="sync only")

    res_default = tool("a")
    assert isinstance(res_default, ToolOutput)
    assert res_default.output == "sync:a"

    res_false = tool("b", use_async=False)
    assert isinstance(res_false, ToolOutput)
    assert res_false.output == "sync:b"

    res_auto = tool("c", use_async=None)
    assert not inspect.iscoroutine(res_auto)
    assert isinstance(res_auto, ToolOutput)
    assert res_auto.output == "sync:c"

    coro = tool("d", use_async=True)
    assert inspect.iscoroutine(coro)
    res_true = asyncio.run(coro)
    assert res_true.output == "sync:d"


def test_function_backed_tool_dispatch():
    tool = Tool(function=_add)

    assert tool(2, 3).output == 5
    assert tool(2, 3, use_async=False).output == 5

    res_auto = tool(2, 3, use_async=None)
    assert not inspect.iscoroutine(res_auto)
    assert res_auto.output == 5

    coro = tool(2, 3, use_async=True)
    assert inspect.iscoroutine(coro)
    assert asyncio.run(coro).output == 5


def test_async_only_tool_dispatch():
    tool = _AsyncOnlyTool(name="async_tool", description="async only")

    coro_true = tool("a", use_async=True)
    assert inspect.iscoroutine(coro_true)
    assert asyncio.run(coro_true).output == "async:a"

    coro_auto = tool("b", use_async=None)
    assert inspect.iscoroutine(coro_auto)
    assert asyncio.run(coro_auto).output == "async:b"

    with pytest.raises(NotImplementedError):
        tool("c", use_async=False)


def test_both_sync_and_async_tool_prefers_async_on_auto():
    tool = _BothTool(name="both_tool", description="both")

    assert tool("a", use_async=False).output == "sync:a"
    assert asyncio.run(tool("a", use_async=True)).output == "async:a"

    coro_auto = tool("a", use_async=None)
    assert inspect.iscoroutine(coro_auto)
    assert asyncio.run(coro_auto).output == "async:a"


def test_unimplemented_tool_raises_for_all_modes():
    tool = _UnimplementedTool(name="empty_tool", description="empty")

    with pytest.raises(NotImplementedError):
        tool("x", use_async=False)

    with pytest.raises(NotImplementedError, match="does not implement async_forward"):
        tool("x", use_async=True)

    with pytest.raises(NotImplementedError, match="must implement either forward\\(\\) or async_forward\\(\\)"):
        tool("x", use_async=None)


def test_multilevel_inheritance_and_reset():
    child_sync = _ChildSyncOnlyTool(name="child_sync", description="child")
    res = child_sync("v", use_async=None)
    assert not inspect.iscoroutine(res)
    assert res.output == "sync:v"
    assert asyncio.run(child_sync("v", use_async=True)).output == "sync:v"

    child_async = _ChildAsyncOnlyTool(name="child_async", description="child")
    coro = child_async("v", use_async=None)
    assert inspect.iscoroutine(coro)
    assert asyncio.run(coro).output == "async:v"

    reset_async = _ChildResetAsyncTool(name="reset", description="reset")
    res_reset = reset_async("v", use_async=None)
    assert not inspect.iscoroutine(res_reset)
    assert res_reset.output == "sync:v"


def test_nonstandard_callables_static_class_partial_and_instance():
    static_tool = _StaticMethodTool(name="static", description="static")
    res = static_tool("x", use_async=None)
    assert not inspect.iscoroutine(res)
    assert res.output == "static:x"

    cls_tool = _ClassMethodTool(name="cls", description="cls")
    res = cls_tool("x", use_async=None)
    assert not inspect.iscoroutine(res)
    assert res.output == "cls:x"

    partial_tool = _PartialSyncTool(name="pm", description="pm")
    res = partial_tool("x", use_async=None)
    assert not inspect.iscoroutine(res)
    assert res.output == "x?"

    inst_tool = _UnimplementedTool(name="inst", description="inst")
    inst_tool.forward = lambda x: ToolOutput(name="inst", output=f"lambda:{x}")
    res = inst_tool("x", use_async=None)
    assert not inspect.iscoroutine(res)
    assert res.output == "lambda:x"

    async_inst_tool = _UnimplementedTool(name="ainst", description="ainst")

    async def _async_fn(x: str) -> ToolOutput:
        return ToolOutput(name="ainst", output=f"alambda:{x}")

    async_inst_tool.async_forward = _async_fn
    coro = async_inst_tool("x", use_async=None)
    assert inspect.iscoroutine(coro)
    assert asyncio.run(coro).output == "alambda:x"


def test_explicitly_disabled_methods_raise_not_implemented():
    no_async = _DisabledAsyncTool(name="no_async", description="no async")
    with pytest.raises(NotImplementedError, match="does not implement async_forward"):
        no_async("x", use_async=True)
    assert no_async("x", use_async=None).output == "sync:x"

    no_sync = _DisabledSyncTool(name="no_sync", description="no sync")
    with pytest.raises(NotImplementedError, match="does not implement forward"):
        no_sync("x", use_async=False)
    coro = no_sync("x", use_async=None)
    assert inspect.iscoroutine(coro)
    assert asyncio.run(coro).output == "async:x"
