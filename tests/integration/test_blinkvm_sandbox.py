"""Integration test for the BlinkVM sandbox backend.

Requires the ``blinkvm`` package and a BLINK_SANDBOX_API_KEY environment
variable. The first run builds ``python:3.11-slim`` into a BlinkVM template
(about a minute); later runs reuse it.
"""

import os

import pytest

requires_blinkvm = pytest.mark.skipif(
    not (os.environ.get("BLINK_SANDBOX_API_KEY") or os.environ.get("BLINKVM_API_KEY")),
    reason="BLINK_SANDBOX_API_KEY env var required",
)


@requires_blinkvm
def test_blinkvm_sandbox_roundtrip(tmp_path):
    pytest.importorskip("blinkvm")
    from rllm.sandbox.sandboxed_flow import create_sandbox

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "run.sh").write_text("#!/bin/bash\necho from-dir\n")
    (tmp_path / "pkg" / "run.sh").chmod(0o755)
    (tmp_path / "one.txt").write_text("from-file")

    sandbox = create_sandbox("blinkvm", name="rllm-it-blinkvm", image="python:3.11-slim", timeout=300)
    try:
        assert sandbox.is_alive()
        assert sandbox.exec("echo $((6*7)) && [[ -n bash ]]").strip() == "42"
        assert sandbox.exec("id -un").strip() == "root"
        with pytest.raises(RuntimeError, match="exit 3"):
            sandbox.exec("echo oops >&2; exit 3")

        sandbox.upload_file(str(tmp_path / "one.txt"), "/work/a/one.txt")
        assert sandbox.exec("cat /work/a/one.txt") == "from-file"
        sandbox.upload_dir(str(tmp_path / "pkg"), "/work/pkg")
        assert sandbox.exec("/work/pkg/run.sh").strip() == "from-dir"
    finally:
        sandbox.close()
    assert not sandbox.is_alive()
