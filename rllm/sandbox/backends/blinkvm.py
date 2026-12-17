"""BlinkVM sandbox backend.

Uses BlinkVM sandboxes (https://blinkvm.dev/docs/) to run agent code in
remote Linux microVMs, one per sandbox.

Requires the ``blinkvm`` package::

    pip install blinkvm

Authentication is handled via the ``BLINK_SANDBOX_API_KEY`` environment
variable (``BLINKVM_API_KEY`` is also read), or by passing ``api_key``.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import logging
import os
import tarfile
import threading
import time
import weakref

from rllm.env import env_int
from rllm.sandbox.protocol import SnapshotNotFound

logger = logging.getLogger(__name__)

# Default sandbox lifetime: 30 minutes (BlinkVM's default is 5 min). Raise via
# the env var for workloads whose single rollout can exceed it.
_DEFAULT_TIMEOUT = env_int("RLLM_BLINKVM_SANDBOX_TIMEOUT_S", 30 * 60)

# Upper bound on one template build (image pull + RUN steps).
_DEFAULT_BUILD_TIMEOUT = 30 * 60

# Connection kwargs forwarded to every SDK call.
_CONN_KEYS = ("api_key", "api_url", "domain")

# atexit-tracked sandboxes; killed on process exit to avoid leaks.
_LIVE_SANDBOXES: weakref.WeakSet = weakref.WeakSet()
_LIVE_LOCK = threading.Lock()

# One lock per template name, so concurrent rollouts in this process that need
# the same image share one build instead of each starting their own.
_BUILD_LOCKS: dict[str, threading.Lock] = {}
_BUILD_LOCKS_GUARD = threading.Lock()


def _terminate_all_live() -> None:
    """atexit hook: kill every still-alive BlinkVMSandbox."""
    with _LIVE_LOCK:
        survivors = list(_LIVE_SANDBOXES)
    if not survivors:
        return
    logger.warning("atexit: killing %d unreleased BlinkVM sandbox(es)", len(survivors))
    for sb in survivors:
        try:
            sb.close()
        except Exception:
            logger.debug("atexit: error closing %s", getattr(sb, "name", "<unknown>"), exc_info=True)


atexit.register(_terminate_all_live)


def _import_sdk():
    try:
        import blinkvm
    except ImportError as e:
        raise ImportError("The BlinkVM sandbox backend requires the 'blinkvm' package. Install with: pip install blinkvm  Also set BLINK_SANDBOX_API_KEY in your environment.") from e
    return blinkvm


def _looks_like_docker_image(image: str) -> bool:
    """Heuristic: treat strings containing ``:`` or ``/`` as Docker image refs.

    ``python:3.11-slim`` / ``ghcr.io/foo/bar:tag`` → Docker image (built into
    a BlinkVM template once). ``rllm-env-<hash>`` → BlinkVM template name.
    """
    return ":" in image or "/" in image


def image_template_name(image: str, cpu_count: int | None = None, memory_mb: int | None = None) -> str:
    """The BlinkVM template that holds a Docker image: ``rllm-img-<hash12>``.

    Lowercase + dashes, as BlinkVM template names require. The name is a hash
    of the image reference and its resources (a BlinkVM template carries the
    vCPUs and memory its sandboxes run with), so every sandbox created from
    the same reference and resources reuses one template.
    """
    payload = image if cpu_count is None and memory_mb is None else f"{image}|cpu={cpu_count}|mem={memory_mb}"
    return "rllm-img-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _build_lock(name: str) -> threading.Lock:
    with _BUILD_LOCKS_GUARD:
        return _BUILD_LOCKS.setdefault(name, threading.Lock())


def _template_status(name: str, conn: dict) -> str | None:
    """``"ready"`` / ``"building"`` / ``"failed"``, or ``None`` when no such template exists."""
    from blinkvm import Template

    if not Template.exists(name, **conn):
        return None
    return str(Template.get_info(name, **conn).get("status") or "")


def _wait_for_template(name: str, conn: dict, timeout: float) -> str | None:
    """Poll a template until it leaves ``building``; return its final status."""
    deadline = time.monotonic() + timeout
    status = _template_status(name, conn)
    while status == "building":
        if time.monotonic() > deadline:
            raise TimeoutError(f"BlinkVM template {name} is still building after {timeout:.0f}s")
        time.sleep(2)
        status = _template_status(name, conn)
    return status


def ensure_image_template(
    image: str,
    *,
    cpu_count: int | None = None,
    memory_mb: int | None = None,
    build_timeout: float = _DEFAULT_BUILD_TIMEOUT,
    **conn,
) -> str:
    """Return a ready BlinkVM template holding ``image``, building it on first use.

    BlinkVM boots sandboxes from templates, so a Docker image is built into a
    template once (``FROM <image>``, with the requested vCPUs and memory) and
    every later sandbox for that image starts from it. A build another process
    already started is waited on.
    """
    from blinkvm import Template

    name = image_template_name(image, cpu_count, memory_mb)
    with _build_lock(name):
        status = _wait_for_template(name, conn, build_timeout)
        if status == "ready":
            return name
        logger.info("Building BlinkVM template %s from image %s", name, image)
        Template.build(
            Template().from_image(image),
            name,
            cpu_count=cpu_count,
            memory_mb=memory_mb,
            timeout=build_timeout,
            on_build_logs=lambda e: logger.debug("blinkvm build[%s]: %s", name, getattr(e, "message", e)),
            **conn,
        )
        return name


class BlinkVMSandbox:
    """Sandbox implementation using BlinkVM microVM sandboxes.

    Creates a sandbox via ``blinkvm.Sandbox.create()``, executes commands via
    ``sandbox.commands.run()``, and uploads files via the native
    ``sandbox.files`` API.

    The ``image`` parameter accepts either:
    - A Docker image reference (e.g. ``"python:3.11-slim"``) — built into a
      BlinkVM template once (named ``rllm-img-<hash>``) and reused after.
    - A BlinkVM template name (e.g. a snapshot ref ``"rllm-env-<hash>"`` from
      ``rllm snapshot create``, or any template your team built).

    Optional kwargs:
    - ``timeout``: sandbox lifetime in seconds (default: 1800, or
      ``RLLM_BLINKVM_SANDBOX_TIMEOUT_S``).
    - ``cpu_count`` / ``memory_mb``: resources, baked into the image's
      template (BlinkVM sizes sandboxes by template). Ignored when booting
      from a template name: the template's own resources win.
    - ``envs``: dict of env vars set in the sandbox.
    - ``metadata``: dict of labels for filtering / billing.
    - ``allow_internet_access`` / ``network``: egress policy.
    - ``build_timeout``: seconds to wait for an image's first template build;
      default ``1800``.
    - ``api_key`` / ``api_url`` / ``domain``: explicit connection settings
      (override env vars).
    """

    def __init__(self, name: str, image: str = "python:3.11-slim", **kwargs):
        blinkvm = _import_sdk()

        self.name = name
        self._image_spec = image
        self._closed = False
        self._timeout = kwargs.pop("timeout", _DEFAULT_TIMEOUT)
        build_timeout = float(kwargs.pop("build_timeout", _DEFAULT_BUILD_TIMEOUT))
        self._conn = {k: kwargs.pop(k) for k in _CONN_KEYS if k in kwargs}

        create_kwargs: dict = {"timeout": self._timeout, "metadata": {"rllm_sandbox": name}}
        resources = {k: kwargs.pop(k) for k in ("cpu_count", "memory_mb") if k in kwargs}
        for key in ("envs", "allow_internet_access", "network"):
            if key in kwargs:
                create_kwargs[key] = kwargs.pop(key)
        if "metadata" in kwargs:
            create_kwargs["metadata"] = {**create_kwargs["metadata"], **kwargs.pop("metadata")}

        if _looks_like_docker_image(image):
            template = ensure_image_template(image, build_timeout=build_timeout, **resources, **self._conn)
            image_label = f"{image} (template {template})"
            self._sandbox = blinkvm.Sandbox.create(template, **create_kwargs, **self._conn)
        else:
            template = image
            image_label = f"template:{image}"
            if resources:
                logger.debug("Resources ignored when creating from template %s; template resources win.", image)
            try:
                self._sandbox = blinkvm.Sandbox.create(template, **create_kwargs, **self._conn)
            except (blinkvm.InvalidArgumentException, blinkvm.NotFoundException) as e:
                # A missing template is refused with a 4xx naming it; confirm
                # it is gone (or its build failed) before falling back to the
                # cold path, so a different bad argument still raises.
                if _template_status(template, self._conn) in (None, "failed"):
                    raise SnapshotNotFound(f"blinkvm template {template} unavailable: {e}") from e
                raise

        self._sandbox_id = self._sandbox.sandbox_id

        with _LIVE_LOCK:
            _LIVE_SANDBOXES.add(self)

        logger.info(
            "BlinkVMSandbox %s created (id: %s, image: %s)",
            name,
            self._sandbox_id,
            image_label,
        )

    def exec(self, command: str, timeout: float | None = None, user: str | None = None) -> str:
        """Execute a command inside the BlinkVM sandbox.

        Runs ``bash -c <command>`` and returns stdout. Raises
        ``RuntimeError`` on non-zero exit, matching DockerSandbox.
        ``timeout=None`` means no per-command limit. ``user=None`` runs as
        root, the user a container of these images runs as (a BlinkVM
        sandbox's own default command user is ``user``).
        """
        from blinkvm import CommandExitException

        run_kwargs: dict = {"timeout": float(timeout) if timeout is not None else 0, "user": user if user is not None else "root"}
        try:
            result = self._sandbox.commands.run(["bash", "-c", command], **run_kwargs)
        except CommandExitException as e:
            stderr = e.stderr or ""
            logger.debug(
                "Command failed (exit %d) in sandbox %s: %s\nstdout (tail):\n%s\nstderr (tail):\n%s",
                e.exit_code,
                self.name,
                command,
                (e.stdout or "")[-8000:],
                stderr[-8000:],
            )
            raise RuntimeError(f"Command failed (exit {e.exit_code}) in sandbox {self.name}: {command}\nstderr (tail):\n{stderr[-600:]}") from e
        return result.stdout or ""

    def upload_file(self, local_path: str, remote_path: str) -> None:
        """Upload a single file via BlinkVM's native ``files.write`` (creates parent dirs)."""
        with open(local_path, "rb") as f:
            self._sandbox.files.write(remote_path, f.read(), user="root")
        logger.debug("Uploaded %s -> %s in sandbox %s", local_path, remote_path, self.name)

    def upload_dir(self, local_path: str, remote_path: str) -> None:
        """Upload a directory tree.

        Packages the tree into a single ``.tar.gz`` locally, writes it with
        one ``files.write``, then extracts it inside the sandbox. One upload
        + one exec, regardless of tree size.
        """
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"upload_dir: local path {local_path} does not exist")

        remote_parent = os.path.dirname(remote_path.rstrip("/")) or "/"
        remote_name = os.path.basename(remote_path.rstrip("/")) or os.path.basename(os.path.abspath(local_path))

        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:gz") as tar:
            tar.add(local_path, arcname=remote_name)

        remote_tar = f"/tmp/_upload_{self.name}_{int(time.time() * 1000)}.tar.gz"
        self._sandbox.files.write(remote_tar, tar_buf.getvalue(), user="root")
        # --no-same-owner: don't restore the host's uid/gid. Permissions are
        # kept, so executables stay +x.
        self.exec(f"mkdir -p {_shell_quote(remote_parent)} && tar xzf {remote_tar} --no-same-owner -C {_shell_quote(remote_parent)} && rm -f {remote_tar}")
        logger.debug("Uploaded dir %s -> %s in sandbox %s", local_path, remote_path, self.name)

    def is_alive(self) -> bool:
        """One API GET: the sandbox counts as alive only while it is ``running``.

        A BlinkVM sandbox ends when its lifetime (``timeout``) runs out or it
        is deleted elsewhere; either reads as not running.
        """
        if self._closed:
            return False
        try:
            return bool(self._sandbox.is_running())
        except Exception:
            logger.debug("BlinkVMSandbox %s is_alive check failed — treating as dead", self.name, exc_info=True)
            return False

    def close(self) -> None:
        """Kill the BlinkVM sandbox and release resources."""
        if self._closed:
            return
        try:
            self._sandbox.kill()
        except Exception:
            logger.warning("Sandbox %s kill failed — it ends at its timeout (%ss)", self.name, self._timeout, exc_info=True)
        with _LIVE_LOCK:
            _LIVE_SANDBOXES.discard(self)
        self._closed = True
        logger.info("BlinkVMSandbox %s closed", self.name)


def _shell_quote(s: str) -> str:
    """Single-quote a string for safe interpolation into a shell command."""
    return "'" + s.replace("'", "'\\''") + "'"


def create_blinkvm_sandbox(name: str, image: str = "python:3.11-slim", **kwargs) -> BlinkVMSandbox:
    """Factory function for creating a BlinkVMSandbox."""
    return BlinkVMSandbox(name=name, image=image, **kwargs)


def build_blinkvm_snapshot(task, key: str, *, force: bool = False, install_script: str = "") -> str | None:
    """Bake ``task``'s base image + RUN steps into a BlinkVM template named ``key``; return the name.

    Idempotent: a ready template is reused unless ``force``, which rebuilds it
    (the new build becomes the template's current one).
    """
    _import_sdk()
    from blinkvm import Template

    from rllm.eval._resolution import _dockerfile_run_commands, _resolve_image, _sandbox_resource_kwargs

    if not force and _template_status(key, {}) == "ready":
        logger.info("blinkvm template %s already built", key)
        return key

    tpl = Template().from_image(_resolve_image(task, "blinkvm"))
    for cmd in _dockerfile_run_commands(task):
        tpl = tpl.run_cmd(cmd)
    if install_script:
        tpl = tpl.run_cmd(install_script)

    res_kw = _sandbox_resource_kwargs(task, "blinkvm")
    Template.build(
        tpl,
        key,
        cpu_count=res_kw.get("cpu_count"),
        memory_mb=res_kw.get("memory_mb"),
        timeout=float(res_kw.get("build_timeout", _DEFAULT_BUILD_TIMEOUT)),
        on_build_logs=lambda e: logger.debug("blinkvm build[%s]: %s", key, getattr(e, "message", e)),
    )
    logger.info("blinkvm template built: %s", key)
    return key


def _blinkvm_ref_absent(ref: str) -> bool:
    """True only when the template is verifiably gone (404 / failed build); ``False`` (keep) on any unconfirmed error."""
    try:
        return _template_status(ref, {}) in (None, "failed")
    except Exception:
        logger.debug("blinkvm ref probe failed for %s — treating as unknown", ref, exc_info=True)
        return False


def delete_blinkvm_snapshot(ref: str) -> bool:
    """Delete a BlinkVM template by name; ``True`` when confirmed gone, ``False`` (keep the local record) otherwise."""
    from blinkvm import Template

    try:
        Template.delete(ref)  # False when it was already gone
        return True
    except Exception:
        logger.warning("failed to delete blinkvm template %s — keeping local record", ref, exc_info=True)
        return False
