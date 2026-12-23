"""WP-2.14a: each system's folders, and the workspace and pages of an installed ORSS."""

from pathlib import Path

import pytest

from orss import _folders
from orss.api.app import default_studio_dir
from orss.cli import main as cli


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    for variable in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(variable, raising=False)
    return home


@pytest.mark.parametrize(
    ("system", "cache", "data"),
    [
        ("darwin", "Library/Caches/orss", "Library/Application Support/ORSS"),
        ("linux", ".cache/orss", ".local/share/orss"),
        ("win32", "AppData/Local/ORSS/cache", "AppData/Local/ORSS/data"),
    ],
)
def test_folders(
    home: Path, monkeypatch: pytest.MonkeyPatch, system: str, cache: str, data: str
) -> None:
    monkeypatch.setattr(_folders.sys, "platform", system)
    assert _folders.cache_dir() == home / cache
    assert _folders.data_dir() == home / data
    assert _folders.workspace_dir() == home / "ORSS"


def test_the_systems_own_variables_are_followed(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_folders.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    assert _folders.cache_dir() == tmp_path / "c" / "orss"
    assert _folders.data_dir() == tmp_path / "d" / "orss"
    monkeypatch.setenv("XDG_DATA_HOME", "relative")
    assert _folders.data_dir() == home / ".local" / "share" / "orss"
    monkeypatch.setattr(_folders.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "l"))
    assert _folders.cache_dir() == tmp_path / "l" / "ORSS" / "cache"


def test_without_a_home_there_are_no_folders(monkeypatch: pytest.MonkeyPatch) -> None:
    def none(cls: type[Path]) -> Path:
        raise RuntimeError("no home")

    monkeypatch.setattr(Path, "home", classmethod(none))
    for variable in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(variable, raising=False)
    assert _folders.cache_dir() is None
    assert _folders.data_dir() is None
    assert _folders.workspace_dir() is None


def test_only_an_installed_orss_has_a_default_workspace(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.default_workspace() is None  # these tests run in a checkout
    monkeypatch.setattr(cli, "in_checkout", lambda: False)
    monkeypatch.delenv("ORSS_WORKSPACE", raising=False)
    assert cli.default_workspace() == home / "ORSS"
    monkeypatch.setenv("ORSS_WORKSPACE", str(home / "elsewhere"))
    assert cli.default_workspace() == home / "elsewhere"


def test_an_installed_orss_serves_the_pages_in_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "lib" / "site-packages" / "orss"
    (package / "studio_dist").mkdir(parents=True)
    monkeypatch.setattr("orss.__file__", str(package / "__init__.py"))
    assert default_studio_dir() is None
    (package / "studio_dist" / "index.html").write_text("<p>studio</p>")
    assert default_studio_dir() == package / "studio_dist"
