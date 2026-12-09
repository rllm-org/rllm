"""Tests for the Floo sandbox backend wrapper.

Covers behavior that doesn't require the real ``floo-sandbox`` SDK (or a
FLOO_KEY): currently the friendly error when the SDK isn't installed.
"""

from __future__ import annotations

import builtins
import sys

import pytest

from rllm.sandbox.backends.floo import FlooSandbox


def test_missing_floo_sdk_raises_friendly_install_hint(monkeypatch):
    """When the ``floo_sandbox`` package isn't installed, instantiating
    FlooSandbox should raise an ImportError naming the install command,
    not a bare ``ModuleNotFoundError("No module named 'floo_sandbox'")``.
    """
    # Drop any cached floo_sandbox module and intercept the lazy import.
    monkeypatch.delitem(sys.modules, "floo_sandbox", raising=False)
    real_import = builtins.__import__

    def _block_floo(name, *args, **kwargs):
        if name == "floo_sandbox" or name.startswith("floo_sandbox."):
            raise ModuleNotFoundError("No module named 'floo_sandbox'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_floo)

    with pytest.raises(ImportError, match="pip install floo-sandbox"):
        FlooSandbox(name="test")
