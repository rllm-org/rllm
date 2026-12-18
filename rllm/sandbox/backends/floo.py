"""Floo sandbox backend.

Uses Floo Sandboxes (https://getfloo.com) to run agent code in remote
isolated sandboxes: a sandbox's files live in a workspace, and a micro-VM
attaches only while a command runs.

Requires the ``floo-sandbox`` package::

    pip install floo-sandbox

Authentication uses the ``FLOO_KEY`` environment variable (the pattern
the other rLLM backends use for their provider keys). The Floo SDK
itself reads ``FLOO_API_KEY``, so this backend copies ``FLOO_KEY`` into
``FLOO_API_KEY`` for the SDK when the latter is not already set; a key
passed explicitly via the ``api_key`` kwarg wins over both. For a
person's key, also set ``FLOO_ORG_ID`` to the org the program acts in.
"""

from __future__ import annotations

import atexit
import io
import logging
import os
import tarfile
import threading
import time
import weakref
from pathlib import Path

logger = logging.getLogger(__name__)

# Default sandbox lifetime (seconds). Mirrors DaytonaSandbox's 30-minute
# auto-stop: we rely on explicit ``close()`` plus the atexit hook below,
# and the lifetime caps a sandbox leaked by a SIGKILL'd process.
_DEFAULT_TIMEOUT = 30 * 60

# Default Floo app (named group of sandboxes) rLLM sandboxes are created on.
_DEFAULT_APP_NAME = "rllm"

# atexit-tracked sandboxes; terminated on process exit to avoid leaks.
_LIVE_SANDBOXES: weakref.WeakSet = weakref.WeakSet()
_LIVE_LOCK = threading.Lock()


def _terminate_all_live() -> None:
    """atexit hook: terminate every still-alive FlooSandbox."""
    with _LIVE_LOCK:
        survivors = list(_LIVE_SANDBOXES)
    if not survivors:
        return
    logger.warning("atexit: terminating %d unreleased Floo sandbox(es)", len(survivors))
    for sb in survivors:
        try:
            sb.close()
        except Exception:
            logger.debug("atexit: error closing %s", getattr(sb, "name", "<unknown>"), exc_info=True)


atexit.register(_terminate_all_live)


class FlooSandbox:
    """Sandbox implementation using Floo Sandboxes.

    Creates a Floo sandbox via ``Sandbox.create()`` on a Floo ``App``,
    executes commands via ``sandbox.exec()``, uploads files via the
    native ``sandbox.filesystem`` API, and ends it via
    ``sandbox.terminate()``.

    The ``image`` parameter is a Docker image reference (e.g.
    ``"python:3.11-slim"``), passed to the SDK via
    ``Image.from_registry``. A ``floo_sandbox.Image`` object is used
    directly as a custom build spec.

    Optional kwargs:
    - ``api_key``: explicit Floo API key (overrides ``FLOO_KEY`` /
      ``FLOO_API_KEY``).
    - ``app_name``: Floo app to create the sandbox on; default ``"rllm"``.
    - ``timeout``: sandbox lifetime in seconds; default ``1800``.
    - ``env_vars``: dict of env vars baked into the sandbox.
    - ``cpu`` / ``memory``: resource overrides passed to ``Sandbox.create``.
    """

    def __init__(self, name: str, image: str = "python:3.11-slim", **kwargs):
        # Lazy import so users without the SDK can still import this module.
        try:
            import floo_sandbox
        except ImportError as e:
            raise ImportError(
                "The Floo sandbox backend requires the 'floo-sandbox' package. "
                "Install with: pip install floo-sandbox  "
                "Also set FLOO_KEY in your environment."
            ) from e

        self.name = name
        self._closed = False
        self._timeout = int(kwargs.pop("timeout", _DEFAULT_TIMEOUT))
        app_name = kwargs.pop("app_name", _DEFAULT_APP_NAME)

        # The SDK reads FLOO_API_KEY; bridge rLLM's FLOO_KEY convention.
        api_key = kwargs.pop("api_key", None) or os.environ.get("FLOO_KEY") or os.environ.get("FLOO_API_KEY")
        if api_key:
            os.environ["FLOO_API_KEY"] = api_key

        if isinstance(image, floo_sandbox.Image):
            floo_image = image
        elif isinstance(image, str):
            floo_image = floo_sandbox.Image.from_registry(image)
        else:
            raise TypeError(f"image must be a Docker image reference or floo_sandbox.Image, got {type(image).__name__}")

        create_kwargs: dict = {
            "app": floo_sandbox.App.lookup(app_name, create_if_missing=True),
            "name": name,
            "image": floo_image,
            "timeout": self._timeout,
        }
        if "env_vars" in kwargs:
            create_kwargs["env"] = kwargs.pop("env_vars")
        for key in ("cpu", "memory"):
            if key in kwargs:
                create_kwargs[key] = kwargs.pop(key)

        self._sandbox = floo_sandbox.Sandbox.create(**create_kwargs)
        self._sandbox_id = getattr(self._sandbox, "object_id", None)

        with _LIVE_LOCK:
            _LIVE_SANDBOXES.add(self)

        logger.info("FlooSandbox %s created (id: %s, image: %s)", name, self._sandbox_id, image)

    def exec(self, command: str, timeout: float | None = None, user: str | None = None) -> str:  # noqa: ARG002
        """Execute a command inside the Floo sandbox.

        ``user`` is accepted for protocol compatibility but ignored:
        everything in a Floo sandbox runs as root.

        Wraps the command in ``bash -c`` for shell-feature parity with
        DockerSandbox / DaytonaSandbox. Returns stdout. Raises
        ``RuntimeError`` on non-zero exit.
        """
        exec_kwargs: dict = {}
        if timeout is not None:
            exec_kwargs["timeout"] = int(timeout)

        process = self._sandbox.exec("bash", "-c", command, **exec_kwargs)
        stdout = process.stdout.read()
        exit_code = process.wait()

        if exit_code != 0:
            tail = stdout[-500:]
            logger.warning("Command failed in sandbox %s: %s\noutput tail: %s", self.name, command, tail)
            raise RuntimeError(f"Command failed (exit {exit_code}) in sandbox {self.name}: {command}\n{tail}")
        return stdout

    def upload_file(self, local_path: str, remote_path: str) -> None:
        """Upload a single file via the SDK's ``filesystem.copy_from_local``."""
        self._sandbox.filesystem.copy_from_local(local_path, remote_path)
        logger.debug("Uploaded %s -> %s in sandbox %s", local_path, remote_path, self.name)

    def upload_dir(self, local_path: str, remote_path: str) -> None:
        """Upload a directory tree.

        The SDK's ``filesystem`` API has no native recursive upload, so we
        package the tree into a single ``.tar.gz`` locally, upload that
        one file with the native API, then extract it inside the sandbox.
        One upload + one exec, regardless of tree size (mirrors
        DaytonaSandbox).
        """
        local = Path(local_path)
        if not local.exists():
            raise FileNotFoundError(f"upload_dir: local path {local_path} does not exist")

        remote_parent = os.path.dirname(remote_path.rstrip("/")) or "/"
        remote_name = os.path.basename(remote_path.rstrip("/")) or local.name

        self._exec_unchecked(f"mkdir -p {remote_parent}")

        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:gz") as tar:
            tar.add(local_path, arcname=remote_name)
        tar_buf.seek(0)

        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tmp.write(tar_buf.read())
            tmp_path = tmp.name

        try:
            remote_tar = f"/tmp/_upload_{self.name}_{int(time.time() * 1000)}.tar.gz"
            self._sandbox.filesystem.copy_from_local(tmp_path, remote_tar)
            # --no-same-owner: don't restore the host's uid/gid (root extraction
            # would otherwise chown to nonexistent ids and fail). Permissions are
            # kept, so executables stay +x.
            self.exec(f"tar xzf {remote_tar} --no-same-owner -C {remote_parent} && rm -f {remote_tar}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        logger.debug("Uploaded dir %s -> %s in sandbox %s", local_path, remote_path, self.name)

    def is_alive(self) -> bool:
        """Cheap check: a sandbox that has not finished has no exit code.

        ``Sandbox.poll()`` returns ``None`` while the sandbox has not
        finished; a terminated or timed-out sandbox reports its exit
        code. Any error in the check means ``False``.
        """
        if self._closed:
            return False
        try:
            return self._sandbox.poll() is None
        except Exception:
            logger.debug("FlooSandbox %s is_alive check failed, treating as dead", self.name, exc_info=True)
            return False

    def close(self) -> None:
        """Terminate the Floo sandbox and release resources."""
        if self._closed:
            return
        try:
            self._sandbox.terminate()
        except Exception:
            logger.warning("Sandbox %s terminate failed, it may be orphaned until its timeout", self.name, exc_info=True)
        with _LIVE_LOCK:
            _LIVE_SANDBOXES.discard(self)
        self._closed = True
        logger.info("FlooSandbox %s closed", self.name)

    def _exec_unchecked(self, command: str) -> str:
        """Execute a command without raising on non-zero exit."""
        try:
            return self.exec(command)
        except RuntimeError:
            return ""


def create_floo_sandbox(name: str, image: str = "python:3.11-slim", **kwargs) -> FlooSandbox:
    """Factory function for creating a FlooSandbox."""
    return FlooSandbox(name=name, image=image, **kwargs)
