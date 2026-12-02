"""Tests for the kosa8 sandbox backend wrapper.

Runs against a fake ``kosa8`` module, so neither the real SDK nor a
KOSA8_API_KEY is needed.
"""

from __future__ import annotations

import builtins
import io
import sys
import tarfile
import types
from pathlib import Path

import pytest

from rllm.sandbox.backends.kosa8 import Kosa8Sandbox, _kosa8_ref_absent, _size_for, build_kosa8_snapshot, delete_kosa8_snapshot
from rllm.sandbox.protocol import SnapshotNotFound


class _ApiError(Exception):
    pass


class _NotFound(_ApiError):
    pass


class _Unsupported(_ApiError):
    pass


class _AuthError(_ApiError):
    pass


class _PolicyError(_ApiError):
    pass


class _ExecTimeout(_ApiError):
    def __init__(self, msg, stdout="", stderr=""):
        super().__init__(msg)
        self.stdout, self.stderr = stdout, stderr


class _Result:
    def __init__(self, exit_code=0, stdout="", stderr=""):
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


class _Files:
    def __init__(self, box):
        self.box = box
        self.written: dict[str, bytes] = {}

    def upload(self, path, source, mode=None):
        if self.box.cloud.files_unsupported:
            raise _Unsupported("501 not_supported")
        self.written[path] = Path(source).read_bytes()

    def write(self, path, content):
        if self.box.cloud.files_unsupported:
            raise _Unsupported("501 not_supported")
        self.written[path] = bytes(content)


class _Box:
    def __init__(self, cloud, kwargs):
        self.cloud = cloud
        self.kwargs = kwargs
        self.id = "sbx_test"
        self.state = "running"
        self.execs: list[tuple] = []
        self.files = _Files(self)
        self.deleted = 0
        self.next_results: list = []
        self.snapshots: list = []

    def exec(self, cmd, timeout_s=None, stream=None):
        self.execs.append((cmd, timeout_s, stream))
        if self.next_results:
            r = self.next_results.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        return _Result(0, "ok\n", "")

    def refresh(self):
        if self.cloud.refresh_error:
            raise self.cloud.refresh_error
        return self

    def delete(self):
        self.deleted += 1
        if self.cloud.delete_error:
            raise self.cloud.delete_error

    def snapshot(self, name=None):
        self.snapshots.append(name)
        return {"id": "snap_new", "name": name, "state": "ready"}


class _Snapshots:
    def __init__(self, cloud):
        self.cloud = cloud
        self.deleted: list[str] = []

    def get(self, ref):
        if isinstance(self.cloud.snapshot_answer, Exception):
            raise self.cloud.snapshot_answer
        return self.cloud.snapshot_answer

    def delete(self, ref):
        if isinstance(self.cloud.snapshot_answer, Exception):
            raise self.cloud.snapshot_answer
        self.deleted.append(ref)


class _Sandboxes:
    def __init__(self, cloud):
        self.cloud = cloud

    def create(self, **kwargs):
        if kwargs.get("snapshot") and isinstance(self.cloud.snapshot_answer, Exception):
            raise self.cloud.snapshot_answer
        box = _Box(self.cloud, kwargs)
        self.cloud.boxes.append(box)
        return box


class _Cloud:
    def __init__(self):
        self.boxes: list[_Box] = []
        self.files_unsupported = False
        self.refresh_error = None
        self.delete_error = None
        self.snapshot_answer = {"id": "snap_x", "state": "ready"}
        self.sandboxes = _Sandboxes(self)
        self.snapshots = _Snapshots(self)


@pytest.fixture
def cloud(monkeypatch):
    """Install a fake ``kosa8`` module whose client is one shared ``_Cloud``."""
    c = _Cloud()
    mod = types.ModuleType("kosa8")
    mod.Kosa8Cloud = lambda *a, **k: c
    mod.Kosa8NotFoundError = _NotFound
    mod.Kosa8UnsupportedError = _Unsupported
    mod.Kosa8AuthError = _AuthError
    mod.Kosa8PolicyError = _PolicyError
    mod.Kosa8ExecTimeoutError = _ExecTimeout
    monkeypatch.setitem(sys.modules, "kosa8", mod)
    return c


def test_missing_kosa8_sdk_raises_friendly_install_hint(monkeypatch):
    """Without the ``kosa8`` package, instantiating Kosa8Sandbox raises an
    ImportError naming the install command, not a bare ModuleNotFoundError."""
    monkeypatch.delitem(sys.modules, "kosa8", raising=False)
    real_import = builtins.__import__

    def _block_kosa8(name, *args, **kwargs):
        if name == "kosa8" or name.startswith("kosa8."):
            raise ModuleNotFoundError("No module named 'kosa8'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_kosa8)

    with pytest.raises(ImportError, match="pip install kosa8"):
        Kosa8Sandbox(name="test")


def test_create_from_image_sets_lifetime_labels_and_size(cloud):
    sb = Kosa8Sandbox(name="rllm-t1", image="python:3.11-slim", cpus=2, mem_mb=3000, disk_gb=20, labels={"run": "r1"}, env_vars={"A": 1})
    kw = cloud.boxes[0].kwargs
    assert kw["image"] == "python:3.11-slim"
    assert kw["name"] == "rllm-t1"
    assert kw["ttl_s"] == 1800 and kw["on_timeout"] == "delete"
    assert kw["labels"] == {"created-by": "rllm", "run": "r1"}
    assert kw["size"] == "2x4" and kw["disk_gb"] == 20
    assert kw["env"] == {"A": "1"}
    assert "snapshot" not in kw
    sb.close()


def test_size_for_picks_smallest_fit():
    assert _size_for(None, None) is None
    assert _size_for(1, None) == "1x2"
    assert _size_for(None, 4096) == "2x4"
    assert _size_for(0.5, 6000) == "4x8"
    assert _size_for(64, None) == "16x32"


def test_create_from_snapshot_drops_resources(cloud):
    Kosa8Sandbox(name="rllm-t2", image="snap_abc", cpus=4, disk_gb=50).close()
    kw = cloud.boxes[0].kwargs
    assert kw["snapshot"] == "snap_abc"
    assert not {"image", "size", "disk_gb"} & kw.keys()


def test_gone_snapshot_raises_snapshot_not_found(cloud):
    cloud.snapshot_answer = _NotFound("404 not_found")
    with pytest.raises(SnapshotNotFound):
        Kosa8Sandbox(name="rllm-t3", image="snap_gone")


def test_exec_runs_bash_streamed_and_returns_stdout(cloud):
    sb = Kosa8Sandbox(name="rllm-t4")
    assert sb.exec("echo ok", timeout=2.5) == "ok\n"
    cmd, timeout_s, stream = cloud.boxes[0].execs[-1]
    assert cmd == ["bash", "-c", "echo ok"]
    assert timeout_s == 3 and stream is True
    sb.exec("true")
    assert cloud.boxes[0].execs[-1][1] is None
    sb.close()


def test_exec_nonzero_and_timeout_raise_runtime_error(cloud):
    sb = Kosa8Sandbox(name="rllm-t5")
    box = cloud.boxes[0]
    box.next_results = [_Result(2, "", "boom")]
    with pytest.raises(RuntimeError, match=r"exit 2.*\n.*boom"):
        sb.exec("false")
    box.next_results = [_ExecTimeout("timed out", stdout="partial")]
    with pytest.raises(RuntimeError, match="timed out after 5s"):
        sb.exec("sleep 60", timeout=5)
    sb.close()


def test_upload_file_uses_files_api(cloud, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("hello")
    sb = Kosa8Sandbox(name="rllm-t6")
    sb.upload_file(str(src), "/workspace/x/a.txt")
    assert cloud.boxes[0].files.written["/workspace/x/a.txt"] == b"hello"
    sb.close()


def test_upload_file_falls_back_to_exec_without_files_api(cloud, tmp_path):
    src = tmp_path / "a.bin"
    src.write_bytes(b"\x00\x01data")
    cloud.files_unsupported = True
    sb = Kosa8Sandbox(name="rllm-t7")
    sb.upload_file(str(src), "/workspace/a.bin")
    cmds = [c[0][2] for c in cloud.boxes[0].execs]
    assert any("printf %s 'AAFkYXRh'" in c for c in cmds)
    assert "base64 -d /workspace/a.bin.b64 > /workspace/a.bin" in cmds[-1]
    sb.close()


def test_upload_dir_writes_one_tarball_and_extracts(cloud, tmp_path):
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "sub" / "f.py").write_text("x = 1")
    sb = Kosa8Sandbox(name="rllm-t8")
    sb.upload_dir(str(tmp_path / "pkg"), "/workspace/pkg")
    box = cloud.boxes[0]
    ((remote_tar, data),) = box.files.written.items()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        assert "pkg/sub/f.py" in tar.getnames()
    extract = box.execs[-1][0][2]
    assert f"tar xzf {remote_tar} --no-same-owner -C /workspace" in extract
    with pytest.raises(FileNotFoundError):
        sb.upload_dir(str(tmp_path / "missing"), "/workspace/missing")
    sb.close()


@pytest.mark.parametrize("state,alive", [("running", True), ("sleeping", True), ("deleted", False), ("stopped", False), ("error", False)])
def test_is_alive_reads_state(cloud, state, alive):
    sb = Kosa8Sandbox(name="rllm-t9")
    cloud.boxes[0].state = state
    assert sb.is_alive() is alive
    sb.close()
    assert sb.is_alive() is False


def test_is_alive_never_raises(cloud):
    sb = Kosa8Sandbox(name="rllm-t10")
    cloud.refresh_error = RuntimeError("network down")
    assert sb.is_alive() is False
    sb.close()


def test_close_is_idempotent_and_tolerates_gone_sandbox(cloud):
    sb = Kosa8Sandbox(name="rllm-t11")
    cloud.delete_error = _NotFound("404")
    sb.close()
    sb.close()
    assert cloud.boxes[0].deleted == 1


def test_snapshot_probe_and_delete(cloud):
    cloud.snapshot_answer = {"id": "snap_x", "state": "ready"}
    assert _kosa8_ref_absent("snap_x") is False
    assert delete_kosa8_snapshot("snap_x") is True
    cloud.snapshot_answer = {"id": "snap_x", "state": "error"}
    assert _kosa8_ref_absent("snap_x") is True
    cloud.snapshot_answer = _NotFound("404")
    assert _kosa8_ref_absent("snap_x") is True
    assert delete_kosa8_snapshot("snap_x") is True
    cloud.snapshot_answer = _AuthError("401")
    assert _kosa8_ref_absent("snap_x") is False  # unconfirmed: keep
    assert delete_kosa8_snapshot("snap_x") is False


def test_build_snapshot_reuses_present_prior_ref(cloud):
    assert build_kosa8_snapshot(task=None, key="rllm-env-k", prior_ref="snap_x") == "snap_x"
    assert cloud.boxes == []


def test_build_snapshot_saves_build_sandbox_and_deletes_it(cloud, tmp_path, monkeypatch):
    import rllm.eval._resolution as res

    monkeypatch.setattr(res, "_dockerfile_run_commands", lambda task: ["apt-get install -y git"])
    monkeypatch.setattr(res, "_resolve_image", lambda task, backend: "python:3.11-slim")
    task = types.SimpleNamespace(id="t", metadata={})
    ref = build_kosa8_snapshot(task, "rllm-env-k", install_script="pip install foo", force=True)
    assert ref == "snap_new"
    box = cloud.boxes[0]
    assert box.kwargs["name"] == "rllm-env-k-build"
    assert box.kwargs["ttl_s"] >= 900
    run = [c[0][2] for c in box.execs]
    assert run == ["apt-get install -y git", "pip install foo"]
    assert box.snapshots == ["rllm-env-k"] and box.deleted == 1


def test_create_sandbox_dispatches_to_kosa8(cloud):
    from rllm.sandbox.sandboxed_flow import create_sandbox

    sb = create_sandbox("kosa8", name="rllm-t12", image="python:3.11-slim")
    assert isinstance(sb, Kosa8Sandbox)
    sb.close()


def test_resource_kwargs_for_kosa8():
    from rllm.eval._resolution import _sandbox_resource_kwargs

    task = types.SimpleNamespace(metadata={"environment": {"cpus": 2, "memory_mb": 4096, "storage_mb": 30000}})
    assert _sandbox_resource_kwargs(task, "kosa8") == {"cpus": 2.0, "mem_mb": 4096, "disk_gb": 30, "create_timeout": 600.0}
