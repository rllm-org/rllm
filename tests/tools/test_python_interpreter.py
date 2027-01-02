"""Unit tests for PythonInterpreter backend initialization and execution."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from rllm.tools.code_tools.code_tool import CodeToolOutput
from rllm.tools.code_tools.lcb_tool import LCBPythonInterpreter
from rllm.tools.code_tools.python_interpreter import PythonInterpreter


def test_lcb_backend_initializes_and_executes():
    interpreter = PythonInterpreter(backend="lcb")

    assert interpreter.backend_type == "lcb"
    assert isinstance(interpreter.backend, LCBPythonInterpreter)

    result = interpreter("print('hello lcb')\n2 + 3")
    assert isinstance(result, CodeToolOutput)
    assert result.error is None
    assert result.stdout == "hello lcb\n"
    assert result.output == 5


def test_local_backend_initializes_and_executes():
    interpreter = PythonInterpreter(backend="local")

    assert interpreter.backend_type == "local"
    assert isinstance(interpreter.backend, LCBPythonInterpreter)

    result = interpreter("6 * 7")
    assert isinstance(result, CodeToolOutput)
    assert result.error is None
    assert result.output == 42


def test_e2b_backend_forwards_init_args():
    mock_backend = MagicMock()
    with patch("rllm.tools.code_tools.python_interpreter.E2BPythonInterpreter", return_value=mock_backend) as mock_cls:
        interpreter = PythonInterpreter(backend="e2b", n_sandboxes=3, api_key="test-key")

    assert interpreter.backend_type == "e2b"
    assert interpreter.backend is mock_backend
    mock_cls.assert_called_once_with(n_sandboxes=3, api_key="test-key")


def test_together_backend_forwards_api_key():
    mock_backend = MagicMock()
    with patch("rllm.tools.code_tools.python_interpreter.TogetherCodeTool", return_value=mock_backend) as mock_cls:
        interpreter = PythonInterpreter(backend="together", api_key="test-key")

    assert interpreter.backend_type == "together"
    assert interpreter.backend is mock_backend
    mock_cls.assert_called_once_with(api_key="test-key")


def test_unsupported_backend_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported backend type: unknown"):
        PythonInterpreter(backend="unknown")  # type: ignore[arg-type]
