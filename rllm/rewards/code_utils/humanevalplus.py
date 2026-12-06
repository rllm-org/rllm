from __future__ import annotations

import ast
import faulthandler
import json
import os
import platform
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rllm.rewards.code_utils.utils import BASE_IMPORTS

CLI_ARG_SIZE_LIMIT = 1024 * 3

_ERROR_MSG_PREFIX = "Failed to execute program: "
_DEFAULT_TIMEOUT_SECONDS = 60
_SENTINEL_BYTES = 16


def get_num_test_cases(test_code):
    # Parse the code into an AST
    parsed = ast.parse(test_code)

    # Find the assignment node for 'inputs'
    inputs_node = None

    for node in ast.walk(parsed):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id == "inputs":
                        inputs_node = node.value

    if inputs_node is None:
        return "Could not find inputs or results in the code"

    # Count number of test cases
    if isinstance(inputs_node, ast.List):
        input_count = len(inputs_node.elts)
    else:
        input_count = "Unknown (not a direct list)"
    return input_count


class _StrictEqAssertRewriter(ast.NodeTransformer):
    """Rewrite ``assert lhs == rhs`` into ``assert _strict_eq(lhs, rhs)``.

    This prevents a submitted function from returning a custom object or
    builtin subclass with a forged ``__eq__`` method that always evaluates to
    ``True``.
    """

    def _rewrite_expr(self, expr: ast.expr) -> ast.expr:
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq) and len(expr.comparators) == 1:
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_strict_eq", ctx=ast.Load()),
                    args=[expr.left, expr.comparators[0]],
                    keywords=[],
                ),
                expr,
            )
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
            expr.values = [self._rewrite_expr(v) for v in expr.values]
        return expr

    def visit_Assert(self, node: ast.Assert) -> ast.Assert:
        self.generic_visit(node)
        node.test = self._rewrite_expr(node.test)
        return node


def _rewrite_test_assertions(test_code: str) -> str:
    """Return ``test_code`` with equality assertions rewritten to ``_strict_eq``."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return test_code
    rewritten = _StrictEqAssertRewriter().visit(tree)
    ast.fix_missing_locations(rewritten)
    return ast.unparse(rewritten)


_HARNESS_SOURCE = r"""
import builtins as _builtins
import json as _json
import os as _os
import sys as _sys

# Capture OS/JSON primitives before executing untrusted submission code so
# monkey-patching module attributes inside the submission cannot affect
# verdict reporting.
_os_open = _os.open
_os_write = _os.write
_os_close = _os.close
_os_exit = _os._exit
_os_flags = _os.O_CREAT | _os.O_WRONLY | _os.O_TRUNC
_json_dumps = _json.dumps
_builtins_open = _builtins.open
_builtins_dict = _builtins.__dict__

try:
    _payload = _json.loads(_sys.stdin.read())
    try:
        _sys.stdin.close()
    except BaseException:
        pass
    _NONCE = _payload["nonce"]
    _TOKEN = _payload["token"]
    _REPORT = _payload["report_path"]
    _TEST_SOURCE = _payload["test_source"]
    _SOL_PATH = _payload["solution_path"]
    del _payload
except BaseException:
    _os_exit(1)

_EXACT_PRIMITIVES = (bool, int, float, complex, str, bytes, bytearray, type(None))


def _hashable_key(x, _depth=0):
    if _depth > 64:
        return None
    tx = type(x)
    if tx in (bool, str, bytes, type(None)):
        return (tx, x)
    if tx in (int, float):
        return ("num", x)
    if tx is complex:
        return (complex, x)
    if tx is tuple:
        parts = []
        for item in x:
            part = _hashable_key(item, _depth + 1)
            if part is None:
                return None
            parts.append(part)
        return (tuple, tuple(parts))
    if tx is frozenset:
        parts = []
        for item in x:
            part = _hashable_key(item, _depth + 1)
            if part is None:
                return None
            parts.append(part)
        return (frozenset, frozenset(parts))
    return None


def _strict_eq(a, b, _depth=0):
    if _depth > 64:
        return False
    ta = type(a)
    tb = type(b)
    if ta in _EXACT_PRIMITIVES and tb in _EXACT_PRIMITIVES:
        if ta is tb:
            return bool(a == b)
        if ta in (int, float) and tb in (int, float):
            return bool(a == b)
        return False
    if ta is not tb:
        return False
    if ta is list or ta is tuple:
        if len(a) != len(b):
            return False
        return all(_strict_eq(x, y, _depth + 1) for x, y in zip(a, b))
    if ta is set or ta is frozenset:
        if len(a) != len(b):
            return False
        ka = [_hashable_key(x, _depth + 1) for x in a]
        kb = [_hashable_key(y, _depth + 1) for y in b]
        if any(k is None for k in ka) or any(k is None for k in kb):
            return False
        return set(ka) == set(kb)
    if ta is dict:
        if len(a) != len(b):
            return False
        b_map = {}
        for kb, vb in b.items():
            hk = _hashable_key(kb, _depth + 1)
            if hk is None:
                return False
            b_map[hk] = vb
        if len(b_map) != len(b):
            return False
        for ka, va in a.items():
            hk = _hashable_key(ka, _depth + 1)
            if hk is None or hk not in b_map:
                return False
            if not _strict_eq(va, b_map[hk], _depth + 1):
                return False
        return True
    if ta is range:
        return bool(a == b)
    return False


def _flush_and_exit(code):
    for _stream in (_sys.stdout, _sys.stderr):
        try:
            _stream.flush()
        except BaseException:
            pass
    _os_exit(code)


def _write_verdict(ok, detail=""):
    rec = {"nonce": _NONCE, "ok": bool(ok), "token": _TOKEN, "detail": str(detail)[:500]}
    data = (_json_dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
    fd = _os_open(_REPORT, _os_flags, 0o600)
    try:
        _os_write(fd, data)
    finally:
        _os_close(fd)


_ns = {
    "__name__": "__submission__",
    "__file__": _SOL_PATH,
    "__builtins__": _builtins_dict,
}

try:
    with _builtins_open(_SOL_PATH, "r", encoding="utf-8") as _f:
        _solution_src = _f.read()
    exec(compile(_solution_src, _SOL_PATH, "exec"), _ns)
except BaseException as _exc:
    _write_verdict(False, f"submission failed: {type(_exc).__name__}: {_exc}")
    _flush_and_exit(1)

_ns["__name__"] = "__hidden_test__"
_ns["__file__"] = "<hidden_test>"
_ns["_strict_eq"] = _strict_eq

try:
    exec(compile(_TEST_SOURCE, "<hidden_test>", "exec"), _ns)
except BaseException as _exc:
    _write_verdict(False, f"test failed: {type(_exc).__name__}: {_exc}")
    _flush_and_exit(1)

_write_verdict(True, "")
_flush_and_exit(0)
"""


def _read_verdict(report_path: str, nonce: str, token: str) -> tuple[bool, str] | None:
    """Return ``(ok, detail)`` if an authenticated completion record exists."""
    try:
        if not os.path.isfile(report_path) or os.path.getsize(report_path) > 64 * 1024:
            return None
        with open(report_path, encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        return None

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("nonce") == nonce and obj.get("token") == token and isinstance(obj.get("ok"), bool):
            return obj["ok"], str(obj.get("detail", ""))
    return None


def run_test(code, test: str = None, timeout=_DEFAULT_TIMEOUT_SECONDS):
    env = os.environ.copy()

    # Create a preexec_fn function to set resource limits
    def preexec_fn():
        reliability_guard()

    if not test:
        raise ValueError("No test provided.")

    if not isinstance(code, str):
        return False, _ERROR_MSG_PREFIX + "Submission code must be a string."

    try:
        compile(code, "<submission>", "exec")
    except SyntaxError as e:
        return False, _ERROR_MSG_PREFIX + f"SyntaxError in submission: {e}"

    rewritten_test = _rewrite_test_assertions(test)
    nonce = secrets.token_hex(8)
    token = secrets.token_hex(_SENTINEL_BYTES)

    with TemporaryDirectory() as tmpdir:
        # Keep only solution.py inside the working directory; the test source
        # and completion token travel once over stdin and are never written to
        # disk alongside the submission.
        work_dir = os.path.join(tmpdir, "work")
        os.makedirs(work_dir, exist_ok=True)
        solution_path = os.path.join(work_dir, "solution.py")
        report_path = os.path.join(tmpdir, f"verdict_{nonce}.json")

        with open(solution_path, "w", encoding="utf-8") as f:
            f.write(BASE_IMPORTS)
            f.write("\n")
            f.write(code)
            f.write("\n")

        payload = json.dumps(
            {
                "nonce": nonce,
                "token": token,
                "report_path": report_path,
                "solution_path": solution_path,
                "test_source": rewritten_test,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        command = [sys.executable, "-c", _HARNESS_SOURCE]
        try:
            result = subprocess.run(
                command,
                cwd=work_dir,
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=False,
                preexec_fn=preexec_fn,
                timeout=timeout,
            )

            stderr = result.stderr.decode(errors="replace").strip()
            stdout = result.stdout.decode(errors="replace")
            verdict = _read_verdict(report_path, nonce, token)
            if verdict is None:
                return False, _ERROR_MSG_PREFIX + f"Tests did not complete (exit_code={result.returncode}).\nSTDOUT:\n{stdout}\n\nSTDERR:\n{stderr}"

            ok, detail = verdict
            if ok:
                return True, stdout
            return False, _ERROR_MSG_PREFIX + f"{detail}\nSTDOUT:\n{stdout}\n\nSTDERR:\n{stderr}"

        except subprocess.TimeoutExpired:
            return False, _ERROR_MSG_PREFIX + f"Execution timed out after {timeout} seconds."
        except Exception as e:
            return False, _ERROR_MSG_PREFIX + f"An Exception occurred in the code: {str(e)}"


def reliability_guard(maximum_memory_bytes=None):
    """
    This disables various destructive functions and prevents the generated code
    from interfering with the test (e.g. fork bomb, killing other processes,
    removing filesystem files, etc.)
    WARNING
    This function is NOT a security sandbox. Untrusted code, including, model-
    generated code, should not be blindly executed outside of one. See the
    Codex paper for more information about OpenAI's code sandbox, and proceed
    with caution.
    """

    if maximum_memory_bytes is not None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins

    builtins.exit = None
    builtins.quit = None

    import os

    os.environ["OMP_NUM_THREADS"] = "1"

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess

    subprocess.Popen = None  # type: ignore

    __builtins__["help"] = None

    import sys

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
