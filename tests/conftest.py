"""Shared fixtures. Paths are derived from this file, never from the working directory."""

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Runs keep atmosphere tables in the user's cache folder by default; tests must neither write
# there nor read what an earlier run left. Tests of the cache name a temporary directory.
os.environ["ORSS_TABLE_CACHE"] = "off"
# A measured solar spectrum in data/solar must not change what the tests compute.
os.environ["ORSS_SOLAR_SPECTRUM"] = "synthetic"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path of the repository root."""
    return REPO_ROOT


@pytest.fixture
def clean_subprocess_env() -> dict[str, str]:
    """Environment for child Python processes, free of settings that would change their behaviour.

    Drops pytest and coverage variables (so a child pytest is not configured by the parent run),
    Python path overrides, and colour forcing.
    """
    blocked_prefixes = ("PYTEST_", "COV_CORE_", "COVERAGE_")
    blocked = {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "FORCE_COLOR"}
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in blocked and not key.startswith(blocked_prefixes)
    }
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    return env


@pytest.fixture(autouse=True)
def _no_asset_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's asset library must not change what the recipes write in tests."""
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)


@pytest.fixture(autouse=True)
def _restore_default_registry() -> Iterator[None]:
    """``orss serve`` and ``orss mcp`` register operations for the whole process; a test that
    runs them must not change what later tests see."""
    module = sys.modules.get("orss.services.jobs.registry")
    saved = dict(module.DEFAULT_REGISTRY._operations) if module else {}
    yield
    module = sys.modules.get("orss.services.jobs.registry")
    if module:
        module.DEFAULT_REGISTRY._operations.clear()
        module.DEFAULT_REGISTRY._operations.update(saved)


@pytest.fixture(autouse=True)
def _no_user_pack_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests neither read nor fill the user's cache of material packs."""
    monkeypatch.setenv("ORSS_PACK_CACHE", "off")


@pytest.fixture(autouse=True)
def _no_remembered_scenes() -> None:
    """Validated scenes are remembered by their text; a test that changes a limit, or counts
    validations, must not see an earlier test's."""
    module = sys.modules.get("orss.services.specs.scene_cache")
    if module:
        module.SCENES.clear()


@pytest.fixture(autouse=True)
def _whole_read_back(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """An edit of one entry reads the whole new text back, whatever its size, and no test may
    pass after one that did not read back: the usual way would hide the damage."""
    module = sys.modules.get("orss.services.projects.fastedit")
    reported: list[bool] = []
    if module:
        monkeypatch.setattr(module, "GUARD_BYTES", 2**62)
        monkeypatch.setattr(module, "_reported", reported)
    yield
    assert not reported, "an edit of one entry did not read back"
