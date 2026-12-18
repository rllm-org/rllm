"""kosa8 sandbox backend.

Uses kosa8 Cloud (https://docs.kosa8.com) to run agent code in sealed
microVM sandboxes, booted from a registry image or a kosa8 snapshot.

Requires the ``kosa8`` package::

    pip install kosa8

Authentication is handled via the ``KOSA8_API_KEY`` environment variable
(``KOSA8_CLOUD_URL`` overrides the API URL), a ``kosa8 login`` session, or
explicit ``api_key`` / ``base_url`` kwargs.
"""

from __future__ import annotations

import atexit
import base64
import io
import logging
import math
import os
import shlex
import tarfile
import threading
import time
import weakref
from pathlib import Path

from rllm.env import env_int
from rllm.sandbox.protocol import SnapshotNotFound

logger = logging.getLogger(__name__)

# Sandbox lifetime (seconds). kosa8 deletes the sandbox when it runs out, so a
# SIGKILL'd process (atexit never fires) cannot leak it. Mirrors Modal's and
# Daytona's 30-minute default; raise via the env var for longer rollouts.
_DEFAULT_TTL_S = env_int("RLLM_KOSA8_SANDBOX_TTL_S", 30 * 60)

# Upper bound kosa8 accepts for one command's timeout (a streamed exec).
_MAX_EXEC_TIMEOUT_S = 24 * 60 * 60

# kosa8 sandbox sizes as (vCPUs, memory MiB, size name), smallest first.
_SIZES = [
    (0.25, 512, "0.25x0.5"),
    (0.5, 1024, "0.5x1"),
    (1, 2048, "1x2"),
    (2, 4096, "2x4"),
    (4, 8192, "4x8"),
    (8, 16384, "8x16"),
    (16, 32768, "16x32"),
]

# Fallback upload (exec + base64) when a host has no files API: keep each
# request well under kosa8's 64 KiB exec request limit.
_B64_CHUNK = 48_000

# atexit-tracked sandboxes; deleted on process exit to avoid leaks.
_LIVE_SANDBOXES: weakref.WeakSet = weakref.WeakSet()
_LIVE_LOCK = threading.Lock()


def _delete_all_live() -> None:
    """atexit hook: delete every still-alive Kosa8Sandbox."""
    with _LIVE_LOCK:
        survivors = list(_LIVE_SANDBOXES)
    if not survivors:
        return
    logger.warning("atexit: deleting %d unreleased kosa8 sandbox(es)", len(survivors))
    for sb in survivors:
        try:
            sb.close()
        except Exception:
            logger.debug("atexit: error closing %s", getattr(sb, "name", "<unknown>"), exc_info=True)


atexit.register(_delete_all_live)


def _is_snapshot_ref(image: str) -> bool:
    """A stored snapshot ref is a bare kosa8 snapshot id (``snap_…``)."""
    return image.startswith("snap_") and ":" not in image and "/" not in image


def _size_for(cpus: float | None, mem_mb: int | None) -> str | None:
    """Smallest kosa8 size with at least ``cpus`` vCPUs and ``mem_mb`` MiB."""
    if not cpus and not mem_mb:
        return None
    for size_cpus, size_mem, name in _SIZES:
        if (cpus or 0) <= size_cpus and (mem_mb or 0) <= size_mem:
            return name
    logger.warning("kosa8: %s vCPU / %s MiB exceeds the largest size; using %s", cpus, mem_mb, _SIZES[-1][2])
    return _SIZES[-1][2]


def _client():
    import kosa8

    return kosa8.Kosa8Cloud()


class Kosa8Sandbox:
    """Sandbox implementation using kosa8 Cloud sandboxes.

    Creates a sandbox via ``Kosa8Cloud.sandboxes.create()``, executes
    commands via ``sandbox.exec()`` (streamed, so a command is not held to
    the 90 s limit of a buffered exec), and uploads files via the native
    ``sandbox.files`` API.

    The ``image`` parameter accepts either:
    - A registry image reference (e.g. ``"python:3.11-slim"``).
    - A kosa8 snapshot id (e.g. ``"snap_…"``), as built by
      :func:`build_kosa8_snapshot`; boots with the snapshot's disk and size.

    Optional kwargs:
    - ``api_key`` / ``base_url``: override ``KOSA8_API_KEY`` / ``KOSA8_CLOUD_URL``.
    - ``ttl_s``: sandbox lifetime in seconds (default 1800, or
      ``RLLM_KOSA8_SANDBOX_TTL_S``); the sandbox is deleted when it ends.
    - ``size`` (e.g. ``"2x4"``), or ``cpus`` / ``mem_mb``: mapped to the
      smallest kosa8 size that fits. ``disk_gb``: disk size (8 to 200).
    - ``env`` (alias ``env_vars``): dict of env vars given to every command.
    - ``labels``: dict of labels for filtering / billing.
    - ``egress``: starting network policy (see the kosa8 docs).
    - ``region``: kosa8 region (default: the org's default).
    - ``sleep_after_s``: idle seconds before the sandbox sleeps (it wakes on
      the next exec); ``0`` never sleeps.
    - ``create_timeout``: seconds to wait for the sandbox to boot; default ``300``.
    """

    def __init__(self, name: str, image: str = "python:3.11-slim", **kwargs):
        # Lazy import so users without the SDK can still import this module.
        try:
            import kosa8
        except ImportError as e:
            raise ImportError("The kosa8 sandbox backend requires the 'kosa8' package. Install with: pip install kosa8  Also set KOSA8_API_KEY in your environment (or run `kosa8 login`).") from e

        self.name = name
        self._image_spec = image
        self._closed = False
        self._create_timeout = float(kwargs.pop("create_timeout", 300.0))
        self._client = kosa8.Kosa8Cloud(api_key=kwargs.pop("api_key", None), base_url=kwargs.pop("base_url", None))

        create_kwargs: dict = {
            "name": name,
            "ttl_s": int(kwargs.pop("ttl_s", _DEFAULT_TTL_S)),
            "on_timeout": "delete",
            "labels": {"created-by": "rllm", **(kwargs.pop("labels", None) or {})},
            "wait_timeout": self._create_timeout,
        }
        env = kwargs.pop("env", None) or kwargs.pop("env_vars", None)
        if env:
            create_kwargs["env"] = {str(k): str(v) for k, v in env.items()}
        for key in ("egress", "sleep_after_s"):
            if key in kwargs:
                create_kwargs[key] = kwargs.pop(key)

        size = kwargs.pop("size", None) or _size_for(kwargs.pop("cpus", None), kwargs.pop("mem_mb", None))
        disk_gb = kwargs.pop("disk_gb", None)
        region = kwargs.pop("region", None)
        if kwargs:
            logger.debug("Kosa8Sandbox %s: ignoring unknown kwargs %s", name, sorted(kwargs))

        if isinstance(image, str) and _is_snapshot_ref(image):
            # Size and disk are baked into the snapshot; kosa8 refuses them here.
            if size or disk_gb or region:
                logger.debug("Resources ignored when creating from snapshot %s; snapshot resources win.", image)
            try:
                self._sandbox = self._client.sandboxes.create(snapshot=image, **create_kwargs)
            except kosa8.Kosa8NotFoundError as e:
                raise SnapshotNotFound(f"kosa8 snapshot {image} unavailable: {e}") from e
            image_label = f"snapshot:{image}"
        else:
            if size:
                create_kwargs["size"] = size
            if disk_gb:
                create_kwargs["disk_gb"] = int(disk_gb)
            if region:
                create_kwargs["region"] = region
            self._sandbox = self._client.sandboxes.create(image=image, **create_kwargs)
            image_label = image

        self._sandbox_id = self._sandbox.id

        with _LIVE_LOCK:
            _LIVE_SANDBOXES.add(self)

        logger.info("Kosa8Sandbox %s created (id: %s, image: %s)", name, self._sandbox_id, image_label)

    def exec(self, command: str, timeout: float | None = None, user: str | None = None) -> str:  # noqa: ARG002
        """Execute a command inside the kosa8 sandbox.

        ``user`` is accepted for protocol compatibility but ignored —
        commands run as the image's default user.

        Runs ``bash -c <command>`` for shell-feature parity with
        DockerSandbox / ModalSandbox / DaytonaSandbox. Returns stdout.
        Raises ``RuntimeError`` on non-zero exit or when ``timeout`` elapses.
        """
        import kosa8

        timeout_s = None
        if timeout is not None:
            timeout_s = min(max(1, math.ceil(timeout)), _MAX_EXEC_TIMEOUT_S)
        try:
            result = self._sandbox.exec(["bash", "-c", command], timeout_s=timeout_s, stream=True)
        except kosa8.Kosa8ExecTimeoutError as e:
            tail = (getattr(e, "stderr", None) or getattr(e, "stdout", None) or "")[-500:]
            logger.warning("Command timed out after %ss in sandbox %s: %s", timeout_s, self.name, command)
            raise RuntimeError(f"Command timed out after {timeout_s}s in sandbox {self.name}: {command}\n{tail}") from e

        if result.exit_code != 0:
            tail = (result.stderr or result.stdout or "")[-500:]
            logger.warning("Command failed in sandbox %s: %s\noutput tail: %s", self.name, command, tail)
            raise RuntimeError(f"Command failed (exit {result.exit_code}) in sandbox {self.name}: {command}\n{tail}")
        return result.stdout or ""

    def upload_file(self, local_path: str, remote_path: str) -> None:
        """Upload a single file via kosa8's native ``files.upload`` (parent dirs are created)."""
        import kosa8

        try:
            self._sandbox.files.upload(remote_path, local_path, mode=os.stat(local_path).st_mode & 0o777)
        except kosa8.Kosa8UnsupportedError:
            # A host without the files API: stream the bytes through exec.
            self._upload_via_exec(Path(local_path).read_bytes(), remote_path)
        logger.debug("Uploaded %s -> %s in sandbox %s", local_path, remote_path, self.name)

    def upload_dir(self, local_path: str, remote_path: str) -> None:
        """Upload a directory tree.

        Packages the tree into one ``.tar.gz``, uploads it with the files
        API, then extracts it inside the sandbox: one upload + one exec,
        regardless of tree size.
        """
        import kosa8

        local = Path(local_path)
        if not local.exists():
            raise FileNotFoundError(f"upload_dir: local path {local_path} does not exist")

        remote_parent = os.path.dirname(remote_path.rstrip("/")) or "/"
        remote_name = os.path.basename(remote_path.rstrip("/")) or local.name

        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:gz") as tar:
            tar.add(local_path, arcname=remote_name)
        data = tar_buf.getvalue()

        remote_tar = f"/tmp/_upload_{self._sandbox_id}_{int(time.time() * 1000)}.tar.gz"
        try:
            self._sandbox.files.write(remote_tar, data)
        except kosa8.Kosa8UnsupportedError:
            self._upload_via_exec(data, remote_tar)
        # --no-same-owner: don't restore the host's uid/gid (root extraction
        # would otherwise chown to nonexistent ids and fail). Permissions are
        # kept, so executables stay +x.
        parent = shlex.quote(remote_parent)
        self.exec(f"mkdir -p {parent} && tar xzf {remote_tar} --no-same-owner -C {parent} && rm -f {remote_tar}")
        logger.debug("Uploaded dir %s -> %s in sandbox %s", local_path, remote_path, self.name)

    def _upload_via_exec(self, data: bytes, remote_path: str) -> None:
        """Write ``data`` to ``remote_path`` with base64 chunks over exec."""
        b64 = base64.b64encode(data).decode("ascii")
        target = shlex.quote(remote_path)
        tmp = shlex.quote(f"{remote_path}.b64")
        self.exec(f"mkdir -p $(dirname {target}) && : > {tmp}")
        for i in range(0, len(b64), _B64_CHUNK):
            self.exec(f"printf %s '{b64[i : i + _B64_CHUNK]}' >> {tmp}")
        self.exec(f"base64 -d {tmp} > {target} && rm -f {tmp}")

    def is_alive(self) -> bool:
        """One API GET: refresh the sandbox and check it can still run commands.

        A sleeping sandbox (idle past ``sleep_after_s``) wakes on its next
        exec, so it counts as alive; a deleted, stopped or errored one
        (e.g. its ``ttl_s`` ran out) does not.
        """
        if self._closed:
            return False
        try:
            self._sandbox.refresh()
            return self._sandbox.state in ("running", "sleeping", "creating")
        except Exception:
            logger.debug("Kosa8Sandbox %s is_alive check failed — treating as dead", self.name, exc_info=True)
            return False

    def close(self) -> None:
        """Delete the kosa8 sandbox and release resources."""
        if self._closed:
            return
        import kosa8

        try:
            self._sandbox.delete()
        except kosa8.Kosa8NotFoundError:
            pass  # already gone (e.g. its ttl_s ran out)
        except Exception:
            # Its ttl_s still deletes it, but a failed delete keeps a billed
            # sandbox running until then — surface it.
            logger.warning("Sandbox %s delete failed — it runs until its ttl_s", self.name, exc_info=True)
        with _LIVE_LOCK:
            _LIVE_SANDBOXES.discard(self)
        self._closed = True
        logger.info("Kosa8Sandbox %s closed", self.name)


def create_kosa8_sandbox(name: str, image: str = "python:3.11-slim", **kwargs) -> Kosa8Sandbox:
    """Factory function for creating a Kosa8Sandbox."""
    return Kosa8Sandbox(name=name, image=image, **kwargs)


def _kosa8_ref_state(ref: str) -> str:
    """``"present"``, ``"absent"`` (confirmed gone or failed) or ``"unknown"`` for a snapshot id."""
    import kosa8

    try:
        snap = _client().snapshots.get(ref)
    except kosa8.Kosa8NotFoundError:
        return "absent"
    except Exception:
        logger.debug("kosa8 ref probe failed for %s — treating as unknown", ref, exc_info=True)
        return "unknown"
    state = str(snap.get("state") or snap.get("status") or "").lower()
    return "absent" if state in {"error", "failed", "deleted", "deleting"} else "present"


def _kosa8_ref_absent(ref: str) -> bool:
    """True only when the snapshot is verifiably gone; ``False`` (keep) on any unconfirmed error."""
    return _kosa8_ref_state(ref) == "absent"


def build_kosa8_snapshot(task, key: str, prior_ref: str | None = None, *, force: bool = False, install_script: str = "") -> str | None:
    """Build a kosa8 snapshot of ``task``'s environment; return its snapshot id.

    Like Modal's: when a ``prior_ref`` is known and still present, reuse it
    unless ``force``. Otherwise create a base sandbox, replay the Dockerfile
    RUN steps, run the install script (if any), and save the sandbox as a
    durable kosa8 snapshot named ``key``. A failed install fails the build —
    a snapshot keyed on the install must actually contain it.
    """
    from rllm.eval._resolution import _create_base_sandbox, _dockerfile_run_commands, _replay_dockerfile

    if prior_ref and not force and _kosa8_ref_state(prior_ref) == "present":
        logger.info("kosa8 snapshot %s already present (%s) — reusing", key, prior_ref)
        return prior_ref

    # The build sandbox must outlive the worst-case replay (each RUN step is
    # bounded at 900 s) plus the install and snapshot.
    install_budget = env_int("RLLM_HARNESS_INSTALL_TIMEOUT_S", 900) if install_script else 0
    ttl_s = max(_DEFAULT_TTL_S, 900 * len(_dockerfile_run_commands(task)) + install_budget + 600)
    sb = _create_base_sandbox(task, "kosa8", name=f"{key}-build", ttl_s=ttl_s)
    try:
        _replay_dockerfile(task, sb, "kosa8")
        if install_script:
            sb.exec(install_script, timeout=env_int("RLLM_HARNESS_INSTALL_TIMEOUT_S", 900), user="root")
        snap = sb._sandbox.snapshot(name=key)  # noqa: SLF001
        logger.info("kosa8 snapshot built: %s -> %s", key, snap["id"])
        return snap["id"]
    finally:
        try:
            sb.close()
        except Exception:
            logger.debug("build sandbox close failed", exc_info=True)


def delete_kosa8_snapshot(ref: str) -> bool:
    """Delete a kosa8 snapshot by id; ``True`` only when confirmed gone, ``False`` (keep) otherwise."""
    import kosa8

    try:
        _client().snapshots.delete(ref)
        return True
    except kosa8.Kosa8NotFoundError:
        return True  # already gone — safe to drop
    except (kosa8.Kosa8AuthError, kosa8.Kosa8PolicyError):
        logger.warning("no permission to delete kosa8 snapshot %s — keeping local record", ref)
        return False
    except Exception:
        logger.warning("failed to delete kosa8 snapshot %s — keeping local record", ref, exc_info=True)
        return False
