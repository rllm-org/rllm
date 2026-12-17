"""Tests for the BlinkVM sandbox backend wrapper.

Runs without the real ``blinkvm`` SDK (or a BLINK_SANDBOX_API_KEY): a fake
``blinkvm`` module stands in for the SDK and records the calls made to it.
"""

from __future__ import annotations

import builtins
import io
import sys
import tarfile
import types
from types import SimpleNamespace

import pytest

from rllm.sandbox.backends import blinkvm as backend
from rllm.sandbox.backends.blinkvm import BlinkVMSandbox, image_template_name
from rllm.sandbox.protocol import SnapshotNotFound


class _SandboxError(Exception):
    pass


class _InvalidArgument(_SandboxError):
    pass


class _NotFound(_SandboxError):
    pass


class _CommandExit(_SandboxError):
    def __init__(self, stdout, stderr, exit_code):
        super().__init__(f"command exited with code {exit_code}")
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code


class _FakeSandbox:
    def __init__(self, template, kwargs):
        self.template, self.create_kwargs = template, kwargs
        self.sandbox_id = "sbx_test"
        self.runs, self.writes, self.killed = [], {}, 0
        self.next_result = SimpleNamespace(stdout="ok\n")
        self.running = True
        self.commands = SimpleNamespace(run=self._run)
        self.files = SimpleNamespace(write=lambda path, data, user=None: self.writes.__setitem__(path, (data, user)))

    def _run(self, cmd, **kwargs):
        self.runs.append((cmd, kwargs))
        if isinstance(self.next_result, Exception):
            raise self.next_result
        return self.next_result

    def is_running(self):
        if isinstance(self.running, Exception):
            raise self.running
        return self.running

    def kill(self):
        self.killed += 1


@pytest.fixture
def fake_sdk(monkeypatch):
    """Install a fake ``blinkvm`` module; return its state for assertions."""
    state = SimpleNamespace(templates={}, builds=[], creates=[], deletes=[], create_error=None)

    class Template:
        def __init__(self):
            self.image, self.steps = None, []

        def from_image(self, image):
            self.image = image
            return self

        def run_cmd(self, cmd):
            self.steps.append(cmd)
            return self

        @staticmethod
        def exists(name, **conn):
            return name in state.templates

        @staticmethod
        def get_info(name, **conn):
            return {"name": name, "status": state.templates[name]}

        @staticmethod
        def build(template, name, **kwargs):
            state.builds.append((name, template.image, list(template.steps), kwargs))
            state.templates[name] = "ready"

        @staticmethod
        def delete(name, **conn):
            state.deletes.append(name)
            return state.templates.pop(name, None) is not None

    class Sandbox:
        @staticmethod
        def create(template, **kwargs):
            if state.create_error is not None:
                raise state.create_error
            sbx = _FakeSandbox(template, kwargs)
            state.creates.append(sbx)
            return sbx

    mod = types.ModuleType("blinkvm")
    mod.Sandbox, mod.Template = Sandbox, Template
    mod.CommandExitException = _CommandExit
    mod.InvalidArgumentException = _InvalidArgument
    mod.NotFoundException = _NotFound
    monkeypatch.setitem(sys.modules, "blinkvm", mod)
    return state


def test_missing_blinkvm_sdk_raises_friendly_install_hint(monkeypatch):
    """Without the ``blinkvm`` package, BlinkVMSandbox raises an ImportError
    naming the install command, not a bare ModuleNotFoundError."""
    monkeypatch.delitem(sys.modules, "blinkvm", raising=False)
    real_import = builtins.__import__

    def _block_blinkvm(name, *args, **kwargs):
        if name == "blinkvm" or name.startswith("blinkvm."):
            raise ModuleNotFoundError("No module named 'blinkvm'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_blinkvm)

    with pytest.raises(ImportError, match="pip install blinkvm"):
        BlinkVMSandbox(name="test")


def test_docker_image_is_built_into_a_template_once(fake_sdk):
    first = BlinkVMSandbox(name="a", image="python:3.11-slim", timeout=600)
    second = BlinkVMSandbox(name="b", image="python:3.11-slim")

    name = image_template_name("python:3.11-slim")
    assert name.startswith("rllm-img-") and name == name.lower()
    assert [(b[0], b[1], b[2]) for b in fake_sdk.builds] == [(name, "python:3.11-slim", [])]
    assert [s.template for s in fake_sdk.creates] == [name, name]
    assert first._sandbox.create_kwargs["timeout"] == 600
    assert first._sandbox.create_kwargs["metadata"] == {"rllm_sandbox": "a"}
    assert second._sandbox.create_kwargs["timeout"] == backend._DEFAULT_TIMEOUT


def test_resources_are_baked_into_the_image_template(fake_sdk):
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim", cpu_count=4, memory_mb=8192)

    name = image_template_name("python:3.11-slim", 4, 8192)
    assert name != image_template_name("python:3.11-slim")
    [(built, _, _, kwargs)] = fake_sdk.builds
    assert built == name and kwargs["cpu_count"] == 4 and kwargs["memory_mb"] == 8192
    # Sizing is the template's job: create itself carries no resources.
    assert sb._sandbox.template == name
    assert "cpu_count" not in sb._sandbox.create_kwargs and "memory_mb" not in sb._sandbox.create_kwargs


def test_failed_image_template_is_rebuilt(fake_sdk):
    name = image_template_name("ubuntu:24.04")
    fake_sdk.templates[name] = "failed"
    BlinkVMSandbox(name="a", image="ubuntu:24.04")
    assert [b[0] for b in fake_sdk.builds] == [name]


def test_template_name_boots_directly(fake_sdk):
    fake_sdk.templates["rllm-env-abc123"] = "ready"
    sb = BlinkVMSandbox(name="a", image="rllm-env-abc123")
    assert fake_sdk.builds == []
    assert sb._sandbox.template == "rllm-env-abc123"


def test_missing_template_raises_snapshot_not_found(fake_sdk):
    fake_sdk.create_error = _InvalidArgument("400 bad_request: no template rllm-env-gone")
    with pytest.raises(SnapshotNotFound):
        BlinkVMSandbox(name="a", image="rllm-env-gone")


def test_other_create_errors_on_an_existing_template_propagate(fake_sdk):
    fake_sdk.templates["rllm-env-abc123"] = "ready"
    fake_sdk.create_error = _InvalidArgument("400 bad_request: envs too large")
    with pytest.raises(_InvalidArgument):
        BlinkVMSandbox(name="a", image="rllm-env-abc123", envs={"X": "y" * 10**6})


def test_exec_runs_bash_and_returns_stdout(fake_sdk):
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim")
    assert sb.exec("echo ok | cat", user="agent") == "ok\n"
    assert sb.exec("true", timeout=5) == "ok\n"
    assert sb._sandbox.runs == [
        (["bash", "-c", "echo ok | cat"], {"timeout": 0, "user": "agent"}),
        (["bash", "-c", "true"], {"timeout": 5.0, "user": "root"}),
    ]


def test_exec_nonzero_exit_raises_runtime_error_with_stderr_tail(fake_sdk):
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim")
    sb._sandbox.next_result = _CommandExit("partial", "boom", 3)
    with pytest.raises(RuntimeError, match=r"exit 3[\s\S]*boom"):
        sb.exec("false")


def test_upload_file_writes_bytes(fake_sdk, tmp_path):
    local = tmp_path / "f.txt"
    local.write_bytes(b"hello")
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim")
    sb.upload_file(str(local), "/work/sub/f.txt")
    assert sb._sandbox.writes == {"/work/sub/f.txt": (b"hello", "root")}


def test_upload_dir_sends_one_archive_and_extracts_it(fake_sdk, tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim")
    sb.upload_dir(str(tmp_path / "tests"), "/tests")

    [(remote_tar, (data, user))] = sb._sandbox.writes.items()
    assert user == "root"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        assert sorted(tar.getnames()) == ["tests", "tests/test.sh"]
    cmd, kwargs = sb._sandbox.runs[-1][0][2], sb._sandbox.runs[-1][1]
    assert kwargs["user"] == "root"
    assert f"tar xzf {remote_tar} --no-same-owner -C '/'" in cmd


def test_upload_dir_missing_local_path_raises(fake_sdk, tmp_path):
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim")
    with pytest.raises(FileNotFoundError):
        sb.upload_dir(str(tmp_path / "nope"), "/x")


def test_is_alive_and_close(fake_sdk):
    sb = BlinkVMSandbox(name="a", image="python:3.11-slim")
    assert sb.is_alive() is True
    sb._sandbox.running = RuntimeError("network down")
    assert sb.is_alive() is False  # never raises
    sb.close()
    sb.close()  # idempotent
    assert sb._sandbox.killed == 1
    assert sb.is_alive() is False


def test_create_sandbox_dispatches_to_blinkvm(fake_sdk):
    from rllm.sandbox.sandboxed_flow import create_sandbox

    sb = create_sandbox("blinkvm", name="a", image="python:3.11-slim")
    assert isinstance(sb, BlinkVMSandbox)


def _task(tmp_path, dockerfile: str, environment: dict | None = None):
    env_dir = tmp_path / "environment"
    env_dir.mkdir()
    (env_dir / "Dockerfile").write_text(dockerfile)
    metadata = {"environment": {"docker_image": "python:3.11-slim", **(environment or {})}}
    return SimpleNamespace(id="t1", task_dir=tmp_path, dataset_dir=tmp_path, metadata=metadata)


def test_resource_kwargs_for_blinkvm(tmp_path):
    from rllm.eval._resolution import _sandbox_resource_kwargs

    task = _task(tmp_path, "FROM python:3.11-slim\n", {"cpus": 2, "memory_mb": 4096, "build_timeout_sec": 900})
    assert _sandbox_resource_kwargs(task, "blinkvm") == {"cpu_count": 2, "memory_mb": 4096, "build_timeout": 900.0}


def test_build_snapshot_bakes_image_and_run_steps(fake_sdk, tmp_path):
    from rllm.sandbox.sandboxed_flow import build_snapshot, delete_snapshot, snapshot_absent

    task = _task(tmp_path, "FROM python:3.11-slim\nRUN pip install \\\n    pytest\nRUN echo done\n", {"cpus": 2, "memory_mb": 4096})
    assert snapshot_absent("blinkvm", "rllm-env-abc123") is True

    assert build_snapshot("blinkvm", task, "rllm-env-abc123", install_script="echo install") == "rllm-env-abc123"
    assert fake_sdk.builds[0][:3] == ("rllm-env-abc123", "python:3.11-slim", ["pip install pytest", "echo done", "echo install"])
    assert (fake_sdk.builds[0][3]["cpu_count"], fake_sdk.builds[0][3]["memory_mb"]) == (2, 4096)
    assert snapshot_absent("blinkvm", "rllm-env-abc123") is False

    build_snapshot("blinkvm", task, "rllm-env-abc123")  # ready → reused
    assert len(fake_sdk.builds) == 1
    build_snapshot("blinkvm", task, "rllm-env-abc123", force=True)
    assert len(fake_sdk.builds) == 2

    assert delete_snapshot("blinkvm", "rllm-env-abc123") is True
    assert snapshot_absent("blinkvm", "rllm-env-abc123") is True
