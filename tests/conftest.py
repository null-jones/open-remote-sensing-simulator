"""Shared fixtures. Paths are derived from this file, never from the working directory."""

import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# One linear-algebra thread per process: the suite runs one process per core, the matrices are
# small, and more threads only contend. Read when the library loads, so set before numpy is
# imported, and inherited by the xdist workers and child processes. A test of thread
# independence sets its own number.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

# Runs keep atmosphere tables in the user's cache folder by default; tests must neither write
# there nor read what an earlier run left. Tests of the cache name a temporary directory.
os.environ["ORSS_TABLE_CACHE"] = "off"
# A measured solar spectrum in data/solar must not change what the tests compute.
os.environ["ORSS_SOLAR_SPECTRUM"] = "synthetic"
# `orss serve` looks for data beside the checkout unless a variable says where it is: here, set
# to nothing, it says there is none. A developer's own values still reach the external tests.
os.environ.setdefault("ORSS_MATERIAL_PACK", "")
os.environ.setdefault("ORSS_OPENSPECLIB_DIR", "")
os.environ.setdefault("ORSS_GAS_TABLE", "")
# Published models are on for users; the scenes of most tests are of simple shapes. Also here
# for fixtures wider than one test, which run before the per-test one below.
os.environ["ORSS_PUBLISHED_MODELS"] = "off"
# as in the processes ORSS starts: large freed blocks go back to macOS at once, and a plan
# counts on it (tests/render/test_memory.py has the other case)
os.environ["MallocLargeCache"] = "0"  # noqa: SIM112 - macOS spells it so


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
def _no_download_from_elsewhere(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test that forgets to name its own server must not download into the developer's data
    folder. The variable reaches the job processes too."""
    if request.node.get_closest_marker("network") is None:
        monkeypatch.setenv("ORSS_DOWNLOADS_LOCAL_ONLY", "1")
    # nor note how long made-up images took among the computer's own
    monkeypatch.setenv("ORSS_TIMINGS", "off")


@pytest.fixture(autouse=True)
def _nothing_found_stays() -> Iterator[None]:
    """A command run in process notes what it found in the environment; a later test must not
    look again because of it."""
    names = ("ORSS_FOUND", "ORSS_FOUND_MARK")
    saved = {n: os.environ.get(n) for n in names}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def _no_asset_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's asset library must not change what the recipes write in tests."""
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", "")
    # On for users (tests/services/test_models*.py): the scenes of the other tests are of simple
    # shapes, which need no download.
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "off")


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
def _no_notes_of_notices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests do not note in the user's cache what has been said once."""
    monkeypatch.setenv("ORSS_NOTICES", "off")


@pytest.fixture(autouse=True)
def _enough_free_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check warns when a run needs more disk than is free, so a developer's full disk would
    change how many warnings a test sees. Tests of that warning set the free space themselves."""
    real = shutil.disk_usage

    def usage(path: str | os.PathLike[str]) -> object:
        return real(path)._replace(free=10**12)

    monkeypatch.setattr("shutil.disk_usage", usage)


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
