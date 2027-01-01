"""Exercise rLLM and the real sprites-py client against offline HTTP responses."""

import json

import httpx
import pytest

from rllm.sandbox.sandboxed_flow import build_snapshot, delete_snapshot, snapshot_absent
from rllm.sandbox.snapshot import SnapshotRegistry, env_key_for, get_sandbox
from rllm.types import Task

sprites = pytest.importorskip("sprites")


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setenv("SPRITE_TOKEN", "offline")
    return Task(id="case", instruction="test", metadata={"environment": {"docker_image": "python:3.12-slim", "memory_mb": 1536}}, dataset_dir=tmp_path)


def test_snapshot_owns_source_and_rollouts_own_only_their_forks(task, monkeypatch):
    live = set()

    def send(client, request):
        path = request.url.path
        if request.method == "DELETE":
            live.remove(path.split("/")[-1])
            return httpx.Response(204)
        if path == "/v1/sprites":
            body = json.loads(request.content)
            assert body["config"] == {"image_url": "python:3.12-slim", "max_ram_gb": 1.5}
            live.add(body["name"])
            return httpx.Response(201, json={"backend": "sprites_2"}, request=request)
        assert path.split("/")[3] in live
        if path.endswith("/checkpoint"):
            assert json.loads(request.content)["id"] == "prepared"
            return httpx.Response(200, json={"type": "complete"})
        if path.endswith("/checkpoints/prepared"):
            return httpx.Response(200, json={"id": "prepared"})
        assert path.endswith("/fork")
        body = json.loads(request.content)
        assert body["id"] == "prepared"
        child = body["new_sprite_name"]
        live.add(child)
        return httpx.Response(200, json={"type": "fork", "sprite_name": child})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    key = env_key_for(task, "sprites")
    ref = build_snapshot("sprites", task, key)
    assert build_snapshot("sprites", task, key, ref) == ref
    registry = SnapshotRegistry(envs={key: {"ref": ref, "backend": "sprites"}})
    a = get_sandbox(task, "sprites", registry)
    b = get_sandbox(task, "sprites", registry)
    assert len(live) == 3
    a.close()
    a.close()
    assert b.name in live and len(live) == 2
    b.close()
    assert delete_snapshot("sprites", ref) and not live
    task.metadata["environment"]["memory_mb"] = 2048
    assert env_key_for(task, "sprites") != key


@pytest.mark.parametrize("status", [404, 429, 503])
def test_only_missing_checkpoint_allows_cold_fallback(task, monkeypatch, status):
    def send(client, request):
        if request.url.path == "/v1/sprites":
            return httpx.Response(201, json={"backend": "sprites_2"}, request=request)
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(status, json={"error": "unavailable"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    key = env_key_for(task, "sprites")
    ref = f"sprites://{key}-0123456789abcdef/prepared"
    registry = SnapshotRegistry(path=str(task.dataset_dir / "registry.json"), envs={key: {"ref": ref, "backend": "sprites"}})
    assert snapshot_absent("sprites", ref) == (status == 404)
    if status == 404:
        sandbox = get_sandbox(task, "sprites", registry)
        sandbox.close()
        assert not hasattr(sandbox, "baked_install")
        assert registry.lookup_env(key, "sprites") is None
    else:
        with pytest.raises(sprites.exceptions.APIError):
            get_sandbox(task, "sprites", registry)
        assert registry.lookup_env(key, "sprites") == ref


def test_lost_fork_and_probe_responses_still_cleanup_child(task, monkeypatch):
    live = set()

    def send(client, request):
        path = request.url.path
        if path.endswith("/fork"):
            live.add(json.loads(request.content)["new_sprite_name"])
            raise httpx.ReadError("lost fork response")
        if path.endswith("/checkpoints/prepared"):
            raise httpx.ReadError("lost probe response")
        name = path.split("/")[-1]
        assert name in live
        if request.method == "DELETE":
            live.remove(name)
            return httpx.Response(204)
        return httpx.Response(200, json={"name": name, "backend": "sprites_2"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    key = env_key_for(task, "sprites")
    ref = f"sprites://{key}-0123456789abcdef/prepared"
    registry = SnapshotRegistry(envs={key: {"ref": ref, "backend": "sprites"}})
    with pytest.raises(sprites.exceptions.APIError, match="lost fork response"):
        get_sandbox(task, "sprites", registry)
    assert not live


def test_snapshot_cli_rolls_back_and_retries_retirement(task, monkeypatch):
    from click.testing import CliRunner

    from rllm.cli import snapshot_cmd
    from rllm.sandbox import sandboxed_flow

    monkeypatch.setenv("RLLM_HOME", str(task.dataset_dir))
    monkeypatch.setattr(snapshot_cmd, "_resolve_dataset_tasks", lambda *args: [task])
    live = set()
    names = iter(["old", "unsaved", "replacement"])

    def build(backend, task, key, prior_ref, *, force, install_script):
        if prior_ref and not force:
            return prior_ref
        ref = next(names)
        live.add(ref)
        return ref

    def delete(backend, ref):
        if ref == "old" and "replacement" in live:
            return False
        live.remove(ref)
        return True

    monkeypatch.setattr(sandboxed_flow, "build_snapshot", build)
    monkeypatch.setattr(sandboxed_flow, "delete_snapshot", delete)
    monkeypatch.setattr(sandboxed_flow, "snapshot_absent", lambda backend, ref: ref not in live)
    runner = CliRunner()
    create = ["create", "bench", "--sandbox-backend", "sprites"]
    assert runner.invoke(snapshot_cmd.snapshot, create).exit_code == 0
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr(SnapshotRegistry, "record_group", fail)
        for args in [create, [*create, "--force"]]:
            assert isinstance(runner.invoke(snapshot_cmd.snapshot, args).exception, OSError)
            assert live == {"old"}
    assert runner.invoke(snapshot_cmd.snapshot, [*create, "--force"]).exit_code == 0
    assert live == {"old", "replacement"}
    monkeypatch.setattr(sandboxed_flow, "delete_snapshot", lambda backend, ref: live.remove(ref) is None)
    assert runner.invoke(snapshot_cmd.snapshot, ["sync", "--sandbox-backend", "sprites"]).exit_code == 0
    assert live == {"replacement"}
