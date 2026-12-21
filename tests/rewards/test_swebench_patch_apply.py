"""Regression tests for SWE-bench patch application fallback (#949)."""

from __future__ import annotations

import importlib
import logging
import shlex
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass
class _ExecResult:
    exit_code: int
    output: bytes


class _LocalRepoContainer:
    """Executes container commands against a real local git repository."""

    def __init__(self, repo_dir: Path) -> None:
        self.repo_dir = repo_dir
        self.commands: list[str] = []

    def exec_run(self, cmd: str, *, workdir: str = "", user: str = "") -> _ExecResult:
        self.commands.append(cmd)
        argv = shlex.split(cmd)
        proc = subprocess.run(
            argv,
            cwd=self.repo_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        return _ExecResult(exit_code=proc.returncode, output=proc.stdout)


def _import_swebench_module():
    """Import rllm.rewards.code_utils.swebench even if optional docker/swebench deps are absent."""
    try:
        return importlib.import_module("rllm.rewards.code_utils.swebench")
    except ModuleNotFoundError:
        pass

    class _StubEvaluationError(Exception):
        def __init__(self, instance_id, message, logger):
            super().__init__(message)
            self.instance_id = instance_id
            self.message = message
            self.logger = logger

    stubs = {
        "docker": types.ModuleType("docker"),
        "swebench": types.ModuleType("swebench"),
        "swebench.harness": types.ModuleType("swebench.harness"),
        "swebench.harness.constants": types.ModuleType("swebench.harness.constants"),
        "swebench.harness.docker_build": types.ModuleType("swebench.harness.docker_build"),
        "swebench.harness.docker_utils": types.ModuleType("swebench.harness.docker_utils"),
        "swebench.harness.grading": types.ModuleType("swebench.harness.grading"),
        "swebench.harness.test_spec": types.ModuleType("swebench.harness.test_spec"),
        "swebench.harness.test_spec.test_spec": types.ModuleType("swebench.harness.test_spec.test_spec"),
        "swebench.harness.utils": types.ModuleType("swebench.harness.utils"),
    }
    stubs["docker"].DockerClient = object
    constants = stubs["swebench.harness.constants"]
    constants.APPLY_PATCH_FAIL = "APPLY_PATCH_FAIL"
    constants.APPLY_PATCH_PASS = "APPLY_PATCH_PASS"
    constants.DOCKER_PATCH = "/tmp/patch.diff"
    constants.DOCKER_USER = "root"
    constants.DOCKER_WORKDIR = "/testbed"
    constants.INSTANCE_IMAGE_BUILD_DIR = Path("/tmp")
    constants.KEY_INSTANCE_ID = "instance_id"
    constants.KEY_MODEL = "model_name_or_path"
    constants.KEY_PREDICTION = "model_patch"
    constants.LOG_INSTANCE = "run_instance.log"
    constants.LOG_REPORT = "report.json"
    constants.LOG_TEST_OUTPUT = "test_output.txt"
    constants.RUN_EVALUATION_LOG_DIR = Path("/tmp")
    constants.UTF8 = "utf-8"

    for name in (
        "BuildImageError",
        "build_container",
        "build_env_images",
        "close_logger",
        "setup_logger",
    ):
        setattr(stubs["swebench.harness.docker_build"], name, object)
    for name in (
        "clean_images",
        "cleanup_container",
        "copy_to_container",
        "exec_run_with_timeout",
        "list_images",
        "remove_image",
        "should_remove",
    ):
        setattr(stubs["swebench.harness.docker_utils"], name, object)
    stubs["swebench.harness.grading"].get_eval_report = object
    stubs["swebench.harness.test_spec.test_spec"].TestSpec = object
    stubs["swebench.harness.test_spec.test_spec"].make_test_spec = object
    stubs["swebench.harness.utils"].EvaluationError = _StubEvaluationError
    stubs["swebench.harness.utils"].load_swebench_dataset = object
    stubs["swebench.harness.utils"].run_threadpool = object

    for mod_name, mod in stubs.items():
        sys.modules.setdefault(mod_name, mod)

    return importlib.import_module("rllm.rewards.code_utils.swebench")


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def test_git_apply_cmds_uses_3way_and_forward_patch() -> None:
    swebench_mod = _import_swebench_module()
    assert swebench_mod.GIT_APPLY_CMDS == [
        "git apply --verbose",
        "git apply --verbose --3way",
        "git apply --verbose --reject",
        "patch --batch --forward --fuzz=5 -p1 -i",
    ]


@pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("patch") is None,
    reason="requires git and patch binaries",
)
def test_fallback_does_not_revert_fix_when_setup_edited_nearby_file(
    tmp_path: Path,
) -> None:
    """Reproduces #949: partial --reject followed by patch fallback must keep the fix."""
    swebench_mod = _import_swebench_module()

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    (repo / "code.py").write_text("def answer():\n    return 1  # bug\n")
    (repo / "tox.ini").write_text("[tox]\nenvlist = py\n\n[testenv]\ncommands = pytest\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")

    # Model patch fixes code.py and updates tox.ini.
    (repo / "code.py").write_text("def answer():\n    return 2  # fixed\n")
    (repo / "tox.ini").write_text("[tox]\nenvlist = py\n\n[testenv]\ncommands = pytest -x\n")
    patch_path = tmp_path / "model.patch"
    patch_path.write_text(_git(repo, "diff"))
    _git(repo, "checkout", "-q", "--", ".")

    # Evaluation environment pre-edited a nearby line in tox.ini as an uncommitted
    # setup change, so atomic `git apply` fails on the tox.ini hunk.
    (repo / "tox.ini").write_text("[tox]\nenvlist = py311\n\n[testenv]\ncommands = pytest\n")

    container = _LocalRepoContainer(repo)
    logger = logging.getLogger("test_swebench_patch_apply")

    swebench_mod._apply_patch_in_container(
        container,
        logger,
        "test-instance",
        patch_path=str(patch_path),
        workdir=str(repo),
        user="",
    )

    assert "return 2  # fixed" in (repo / "code.py").read_text()
    assert "envlist = py311" in (repo / "tox.ini").read_text()
    assert "commands = pytest -x" in (repo / "tox.ini").read_text()
    assert list(repo.glob("*.rej")) == []


@pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("patch") is None,
    reason="requires git and patch binaries",
)
def test_patch_forward_fallback_runs_after_reject_and_cleans_rej_files(
    tmp_path: Path,
) -> None:
    """When both git apply and --3way fail, --reject is reset before patch --forward."""
    swebench_mod = _import_swebench_module()

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    (repo / "code.py").write_text("def answer():\n    return 1  # bug\n")
    (repo / "tox.ini").write_text("[tox]\nenvlist = py\n\n[testenv]\ncommands = pytest\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")

    # Strip `index ...` lines so `git apply --3way` cannot locate base blobs and
    # must fall through `--reject` all the way to `patch --batch --forward`.
    (repo / "code.py").write_text("def answer():\n    return 2  # fixed\n")
    (repo / "tox.ini").write_text("[tox]\nenvlist = py\n\n[testenv]\ncommands = pytest -x\n")
    raw_diff = _git(repo, "diff")
    no_index_diff = "\n".join(line for line in raw_diff.splitlines() if not line.startswith("index ")) + "\n"
    patch_path = tmp_path / "model.patch"
    patch_path.write_text(no_index_diff)
    _git(repo, "checkout", "-q", "--", ".")

    (repo / "tox.ini").write_text("[tox]\nenvlist = py311\n\n[testenv]\ncommands = pytest\n")

    container = _LocalRepoContainer(repo)
    logger = logging.getLogger("test_swebench_patch_apply")

    swebench_mod._apply_patch_in_container(
        container,
        logger,
        "test-instance-patch-fallback",
        patch_path=str(patch_path),
        workdir=str(repo),
        user="",
    )

    assert any("--reject" in cmd for cmd in container.commands)
    assert any("patch --batch --forward --fuzz=5 -p1 -i" in cmd for cmd in container.commands)
    assert "return 2  # fixed" in (repo / "code.py").read_text()
    assert "envlist = py311" in (repo / "tox.ini").read_text()
    assert "commands = pytest -x" in (repo / "tox.ini").read_text()
    assert list(repo.glob("*.rej")) == []


@pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("patch") is None,
    reason="requires git and patch binaries",
)
def test_fallback_raises_evaluation_error_when_all_commands_fail(
    tmp_path: Path,
) -> None:
    swebench_mod = _import_swebench_module()

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "code.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")

    bad_patch = tmp_path / "bad.patch"
    bad_patch.write_text("diff --git a/missing.py b/missing.py\n--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-nope\n+still nope\n")

    container = _LocalRepoContainer(repo)
    logger = logging.getLogger("test_swebench_patch_apply")

    with pytest.raises(swebench_mod.EvaluationError):
        swebench_mod._apply_patch_in_container(
            container,
            logger,
            "bad-instance",
            patch_path=str(bad_patch),
            workdir=str(repo),
            user="",
        )
