"""Unit tests for GatewayManager configuration: store backend, trace headers, container URLs."""

import pytest
from omegaconf import OmegaConf

from rllm.gateway.manager import GatewayManager, container_reachable_url


def _make_config(**gateway_overrides):
    """Build a minimal OmegaConf DictConfig with gateway overrides."""
    return OmegaConf.create({"rllm": {"gateway": gateway_overrides}})


class TestGatewayStoreSelection:
    def test_default_store_is_memory(self):
        gw = GatewayManager(_make_config(), mode="thread")
        assert gw.store == "memory"
        assert gw.db_path is None

    def test_explicit_memory_store(self):
        gw = GatewayManager(_make_config(store="memory"), mode="thread")
        assert gw.store == "memory"
        assert gw.db_path is None

    def test_sqlite_with_explicit_db_path(self):
        gw = GatewayManager(_make_config(store="sqlite", db_path="/tmp/x.db"), mode="thread")
        assert gw.store == "sqlite"
        assert gw.db_path == "/tmp/x.db"

    def test_sqlite_without_db_path_is_allowed(self):
        gw = GatewayManager(_make_config(store="sqlite"), mode="thread")
        assert gw.store == "sqlite"
        assert gw.db_path is None


class TestGatewayStoreValidation:
    def test_unknown_store_raises(self):
        with pytest.raises(ValueError, match="must be 'memory' or 'sqlite'"):
            GatewayManager(_make_config(store="postgres"), mode="thread")

    def test_memory_with_db_path_raises(self):
        with pytest.raises(ValueError, match="db_path is set but store='memory'"):
            GatewayManager(_make_config(store="memory", db_path="/tmp/x.db"), mode="thread")


class TestContainerReachableUrl:
    @pytest.mark.parametrize(
        ("url", "backend", "expected"),
        [
            # Docker containers can't reach the host's loopback — rewrite
            # to host.docker.internal, preserving port and path.
            ("http://127.0.0.1:8000/v1", "docker", "http://host.docker.internal:8000/v1"),
            ("http://localhost:9001/sessions/x/v1", "docker", "http://host.docker.internal:9001/sessions/x/v1"),
            # Non-docker backends (and unset) pass the URL through untouched.
            ("http://127.0.0.1:8000/v1", "modal", "http://127.0.0.1:8000/v1"),
            ("http://localhost:9000/v1", "local", "http://localhost:9000/v1"),
            ("http://127.0.0.1:8000/v1", None, "http://127.0.0.1:8000/v1"),
        ],
    )
    def test_loopback_rewrite_only_for_docker_backend(self, url, backend, expected):
        assert container_reachable_url(url, backend) == expected


class TestTraceHeaders:
    def test_process_mode_passes_each_header(self, monkeypatch):
        launched: list[list[str]] = []

        class _ExitedProcess:
            returncode = 1

            def __init__(self, cmd):
                launched.append(cmd)

            def poll(self):
                return self.returncode

        monkeypatch.setattr("rllm.gateway.manager.subprocess.Popen", _ExitedProcess)
        gw = GatewayManager(_make_config(trace_headers=["X-Agent-Context", "X-Run"], port=1), mode="process")
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            gw._start_process()

        cmd = launched[0]
        assert cmd[cmd.index("--trace-header") :] == ["--trace-header", "X-Agent-Context", "--trace-header", "X-Run"]

    def test_thread_mode_passes_headers_to_the_app(self, monkeypatch):
        configs = []

        def _capture(config, local_handler=None):
            configs.append(config)
            raise RuntimeError("stop before serving")

        monkeypatch.setattr("rllm_model_gateway.server.create_app", _capture)
        gw = GatewayManager(_make_config(trace_headers=["X-Agent-Context"]), mode="thread")
        with pytest.raises(RuntimeError, match="stop before serving"):
            gw._start_thread()

        assert configs[0].trace_headers == ["X-Agent-Context"]
