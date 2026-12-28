"""The leaf tests build material packs with the helpers of ``tests/materials``."""

import importlib
import os
import sys
import types
from pathlib import Path

import pytest

from orss import rust_core

_MATERIALS = str(Path(__file__).resolve().parents[1] / "materials")

if _MATERIALS not in sys.path:
    sys.path.append(_MATERIALS)


@pytest.fixture
def core(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The compiled core, chosen for every render of the test (``test_rust_loop.py`` has its
    own, which leaves the choice to each render)."""
    try:
        importlib.import_module("orss_core")
    except ModuleNotFoundError:
        if os.environ.get("ORSS_REQUIRE_RUST") == "1":
            raise
        pytest.skip("orss-core is not installed (mise run setup with a Rust toolchain)")
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
    module = rust_core.module()
    assert module is not None
    return module


@pytest.fixture
def python_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Python tracer traces every render of the test: it is what the test is about. By
    default the Rust loop takes what it can (WP-1.16f); it is tested by ``test_rust_*.py``."""
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "python")
