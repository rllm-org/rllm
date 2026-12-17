from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rllm.tools.code_tools import e2b_tool
from rllm.tools.code_tools.e2b_tool import E2BPythonInterpreter


@pytest.fixture
def sandbox_cls():
    sandbox_cls = MagicMock()
    sandbox_cls.create.side_effect = lambda **kwargs: MagicMock(name="sandbox")
    with patch.object(e2b_tool, "Sandbox", sandbox_cls):
        yield sandbox_cls


def _execution(text=None, stdout=None, error=None):
    results = [SimpleNamespace(text=text)] if text is not None else []
    logs = SimpleNamespace(stdout=stdout or [], stderr=[])
    return SimpleNamespace(results=results, logs=logs, error=error)


def test_init_uses_sandbox_create(sandbox_cls):
    interpreter = E2BPythonInterpreter(n_sandboxes=2, api_key="test-key")

    assert sandbox_cls.create.call_count == 2
    sandbox_cls.create.assert_called_with(api_key="test-key", timeout=3600)
    sandbox_cls.assert_not_called()
    assert len(interpreter.sandboxes) == 2


def test_forward_runs_code(sandbox_cls):
    interpreter = E2BPythonInterpreter(api_key="test-key")
    sandbox = interpreter.sandboxes[0]
    sandbox.run_code.return_value = _execution(text="42", stdout=["hi\n"])

    output = interpreter.forward("print('hi')\n6 * 7", timeout=5)

    sandbox.run_code.assert_called_once_with("print('hi')\n6 * 7", timeout=5)
    assert output.output == "42"
    assert output.stdout == "hi\n"
    assert output.stderr is None


def test_forward_reports_traceback(sandbox_cls):
    interpreter = E2BPythonInterpreter(api_key="test-key")
    error = SimpleNamespace(traceback="ZeroDivisionError: division by zero")
    interpreter.sandboxes[0].run_code.return_value = _execution(error=error)

    output = interpreter.forward("1 / 0")

    assert output.stderr == "ZeroDivisionError: division by zero"
    assert output.stdout is None


def test_forward_joins_stdout_chunks(sandbox_cls):
    interpreter = E2BPythonInterpreter(api_key="test-key")
    interpreter.sandboxes[0].run_code.return_value = _execution(stdout=["a\n", "b\n"])

    output = interpreter.forward("print('a'); print('b')")

    assert output.stdout == "a\nb\n"


def test_forward_restarts_sandbox_after_retries(sandbox_cls):
    interpreter = E2BPythonInterpreter(api_key="test-key")
    old_sandbox = interpreter.sandboxes[0]
    old_sandbox.run_code.side_effect = RuntimeError("boom")

    output = interpreter.forward("print(1)", max_retries=2)

    assert output.error == "Sandbox error, please try again."
    assert old_sandbox.run_code.call_count == 2
    old_sandbox.kill.assert_called_once_with()
    assert sandbox_cls.create.call_count == 2
    assert interpreter.sandboxes[0] is not old_sandbox


def test_kill_sandbox(sandbox_cls):
    interpreter = E2BPythonInterpreter(n_sandboxes=2, api_key="test-key")
    sandboxes = list(interpreter.sandboxes)

    interpreter._kill_sandbox()

    for sandbox in sandboxes:
        sandbox.kill.assert_called_once_with()
    assert interpreter.sandboxes == []
