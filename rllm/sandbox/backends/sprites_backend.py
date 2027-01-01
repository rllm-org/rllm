"""Fly Sprites sandboxes. A snapshot owns one source Sprite, never a rollout."""

from __future__ import annotations

import atexit
import logging
import os
import re
import tarfile
import tempfile
import uuid
from pathlib import PurePosixPath

import httpx

from rllm.sandbox.protocol import SnapshotNotFound

try:
    from sprites import SpritesClient
    from sprites.exceptions import APIError, NotFoundError
except ImportError as exc:
    raise ImportError("Install rllm[sprites] to use the Sprites sandbox backend") from exc

logger = logging.getLogger(__name__)
_CHECKPOINT = "prepared"


def _client() -> SpritesClient:
    token = os.getenv("SPRITE_TOKEN") or os.getenv("SPRITES_TOKEN")
    if not token:
        raise RuntimeError("Set SPRITE_TOKEN or SPRITES_TOKEN to your organization's Sprites token")
    return SpritesClient(token)


def _source(client: SpritesClient, ref: str):
    # Never interpret an arbitrary registry entry as a Sprite to destroy.
    match = re.fullmatch(r"sprites://(rllm-env-[0-9a-f]{12}-[0-9a-f]{16})/prepared", ref)
    if not match:
        raise ValueError(f"Invalid Sprites snapshot reference: {ref}")
    return client.sprite(match[1])


class SpritesSandbox:
    def __init__(self, name: str, image: str, config: dict | None = None):
        prefix = re.sub(r"[^a-z0-9]+", "-", name.lower())[:46].strip("-") or "rllm"
        self.name = f"{prefix}-{uuid.uuid4().hex[:16]}"
        self._client = _client()
        self._closed = False
        uncertain_fork = False
        try:
            if image.startswith("sprites://"):
                source = _source(self._client, image)
                try:
                    self._sprite = source.fork(_CHECKPOINT, name=self.name)
                except APIError as exc:
                    if exc.status_code not in (None, 404):
                        raise
                    uncertain_fork = exc.status_code is None and exc.error_code is None
                    # A failed stream can also mean capacity, permissions, or a
                    # lost response. Only a confirmed miss allows cold fallback.
                    try:
                        source.get_checkpoint(_CHECKPOINT)
                    except NotFoundError:
                        raise SnapshotNotFound(image) from exc
                    except Exception:
                        logger.debug("Could not verify checkpoint %s", image, exc_info=True)
                    raise
            else:
                # sprites-py 0.10.0 doesn't expose config.image_url in create_sprite.
                response = self._client.http_client.post(
                    f"{self._client.base_url}/v1/sprites",
                    json={"name": self.name, "config": {**(config or {}), "image_url": image}},
                    timeout=600,
                )
                response.raise_for_status()
                self._sprite = self._client.sprite(self.name)
                if response.json().get("backend") != "sprites_2":
                    self._sprite.destroy()
                    raise RuntimeError("Your organization's Sprite runtime does not support this sandbox backend")
        except BaseException as exc:
            # An interrupted response may follow a successful allocation. Check
            # the unique request name, never retry or delete on a name conflict.
            if isinstance(exc, httpx.RequestError) or uncertain_fork:
                try:
                    self._client.get_sprite(self.name).destroy()
                except NotFoundError:
                    pass
                except Exception:
                    logger.warning("Check for an orphaned Sprite: %s", self.name, exc_info=True)
            self._client.close()
            raise
        atexit.register(self.close)

    def exec(self, command: str, timeout: float | None = None, user: str | None = None) -> str:
        # OCI exec can omit HOME. Bash expands ~ from passwd when it is unset.
        args = ["bash", "-c", "if [[ -z $HOME ]]; then unset HOME; export HOME=~; fi\n" + command]
        if user is not None:
            # OCI images normally run as root, often without sudo installed.
            switch = """
                if [[ $(id -u) == "$1" || $(id -un) == "$1" ]]; then exec "${@:2}"; fi
                target=$(id -un -- "$1") || exit 1
                exec runuser -u "$target" -- "${@:2}"
            """
            args = ["bash", "-c", switch, "bash", str(user), *args]
        result = self._sprite.run(*args, capture_output=True, timeout=timeout)
        if result.returncode:
            detail = (result.stderr or result.stdout or b"")[-600:].decode(errors="replace")
            raise RuntimeError(f"Command failed (exit {result.returncode}) in {self.name}: {detail}")
        return result.stdout.decode(errors="replace")

    def upload_file(self, local_path: str, remote_path: str) -> None:
        path = PurePosixPath(remote_path)
        self._upload(local_path, str(path.parent), path.name)

    def upload_dir(self, local_path: str, remote_path: str) -> None:
        self._upload(local_path, remote_path, ".")

    def _upload(self, local_path: str, directory: str, arcname: str) -> None:
        # One binary stdin stream preserves modes and empty directories. Don't
        # overwrite permissions on an existing task workdir with local modes.
        with tempfile.TemporaryFile() as stream:
            with tarfile.open(fileobj=stream, mode="w") as archive:
                archive.add(local_path, arcname=arcname)
            stream.seek(0)
            script = 'mkdir -p -- "$1" && tar --no-same-owner --no-overwrite-dir -xf - -C "$1"'
            self._sprite.command("bash", "-c", script, "bash", directory, stdin=stream, timeout=300).run()

    def is_alive(self) -> bool:
        try:
            return not self._closed and self._client.get_sprite(self.name).status not in {"failed", "destroyed", "deleting"}
        except Exception:
            return False

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._sprite.destroy()
        except NotFoundError:
            pass
        self._release()

    def _release(self) -> None:
        atexit.unregister(self.close)
        self._closed = True
        self._client.close()


def build_sprites_snapshot(task, key: str, prior_ref: str | None, *, force: bool, install_script: str) -> str:
    from rllm.eval._resolution import _create_base_sandbox, _dockerfile_run_commands

    if prior_ref and not force:
        with _client() as client:
            try:
                _source(client, prior_ref).get_checkpoint(_CHECKPOINT)
                return prior_ref
            except NotFoundError:
                pass

    source = _create_base_sandbox(task, "sprites", name=key)
    try:
        for command in _dockerfile_run_commands(task):
            source.exec(command, timeout=900)
        if install_script:
            source.exec(install_script, timeout=900, user="root")
        with source._sprite.create_checkpoint(key, id=_CHECKPOINT) as events:
            for event in events:
                if event.type == "error":
                    raise RuntimeError(f"Checkpoint failed: {event.error or event.data}")
        source._sprite.get_checkpoint(_CHECKPOINT)
    except BaseException:
        source.close()
        raise
    source._release()  # The caller owns the source until the registry save succeeds.
    return f"sprites://{source.name}/{_CHECKPOINT}"


def sprites_ref_absent(ref: str) -> bool:
    try:
        with _client() as client:
            _source(client, ref).get_checkpoint(_CHECKPOINT)
    except NotFoundError:
        return True
    except Exception:
        logger.debug("Could not verify %s; keeping registry entry", ref, exc_info=True)
    return False


def delete_sprites_snapshot(ref: str) -> bool:
    try:
        with _client() as client:
            _source(client, ref).destroy()
    except NotFoundError:
        return True
    except Exception:
        logger.warning("Could not delete %s", ref, exc_info=True)
        return False
    return True
