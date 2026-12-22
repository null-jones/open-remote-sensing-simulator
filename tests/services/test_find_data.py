"""WP-2.0f: what `orss serve` finds by itself in a source checkout, and that nothing else does."""

import ast
import os
import shutil
from pathlib import Path

import pytest
from tests.scene.recipes.fake_library import make_library
from typer.testing import CliRunner

import orss
from orss.api import server as api_server
from orss.cli import main as cli
from orss.materials.starter import load_starter_definition
from orss.services import find_data as finding
from orss.services.find_data import components, find_data, library_loads, use_found_data

posix = pytest.mark.skipif(os.name != "posix", reason="owners and modes are POSIX")
SRC = Path(orss.__file__).parent


def _project(folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pyproject.toml").write_text(f'[project]\nname = "{name}"\n')


def _checkout(root: Path) -> Path:
    """A source checkout at ``root``; returns its ``orss/__init__.py``."""
    _project(root, "orss")
    package = root / "src" / "orss"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    return package / "__init__.py"


def _release(root: Path, version: str, *, lacking: int = 0) -> Path:
    folder = root / "data" / "openspeclib" / version
    folder.mkdir(parents=True)
    for name in sorted(load_starter_definition().collections)[lacking:]:
        (folder / f"{name}.parquet").write_bytes(b"PAR1")
    return folder


def _assets(beside: Path, *, name: str = "orss-assets") -> Path:
    repository = beside / "open-remote-sensing-assets"
    _project(repository, name)
    make_library(repository / "assets")
    for path in (repository, repository / "assets", repository / "pyproject.toml"):
        path.chmod(path.stat().st_mode & ~0o022)
    return repository / "assets"


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return _checkout(tmp_path / "work" / "orss")


def test_only_a_source_checkout_is_looked_in(
    tmp_path: Path, package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = tmp_path / "lib" / "site-packages" / "orss"
    installed.mkdir(parents=True)
    other = _checkout(tmp_path / "other")
    _project(tmp_path / "other", "not-orss")
    monkeypatch.chdir(package.parents[2])  # where one is does not count
    assert find_data({}, installed / "__init__.py") is None
    assert find_data({}, other) is None
    assert find_data({}, package) is not None


def test_the_highest_complete_release_is_used(package: Path) -> None:
    root = package.parents[2]
    _release(root, "v0.3.0")
    newest = _release(root, "v0.10.0")  # by number, not by name
    _release(root, "v0.11.0", lacking=1)
    _release(root, "notes")
    found = find_data({}, package)
    assert found is not None
    assert found.spectra.path == newest
    assert found.environment() == {"ORSS_OPENSPECLIB_DIR": str(newest)}


@pytest.mark.parametrize("variable", ["ORSS_OPENSPECLIB_DIR", "ORSS_MATERIAL_PACK"])
@pytest.mark.parametrize("value", ["", "/elsewhere"])
def test_a_set_variable_wins_for_spectra(package: Path, variable: str, value: str) -> None:
    _release(package.parents[2], "v0.3.0")
    found = find_data({variable: value}, package)
    assert found is not None
    assert found.spectra.path is None
    assert found.spectra.given


@posix
@pytest.mark.parametrize("value", ["", "/elsewhere"])
def test_a_set_variable_wins_for_models(package: Path, value: str) -> None:
    """``ORSS_ASSET_LIBRARY=`` (empty) turns the search for models off."""
    _assets(package.parents[3])
    environ = {"ORSS_ASSET_LIBRARY": value}
    assert use_found_data(lambda _: None, environ, package) is None
    assert environ == {"ORSS_ASSET_LIBRARY": value}


def test_a_worktree_looks_in_the_main_checkouts_data(tmp_path: Path) -> None:
    main = tmp_path / "main"
    _checkout(main)
    own = main / ".git" / "worktrees" / "wt"
    own.mkdir(parents=True)
    (own / "commondir").write_text("../..\n")
    package = _checkout(tmp_path / "wt")
    (tmp_path / "wt" / ".git").write_text(f"gitdir: {own}\n")
    release = _release(main, "v0.3.0")
    found = find_data({}, package)
    assert found is not None
    assert found.spectra.path == release
    assert "main checkout" in found.line()
    closer = _release(tmp_path / "wt", "v0.2.0")  # its own data come first
    again = find_data({}, package)
    assert again is not None
    assert again.spectra.path == closer


@posix
def test_models_beside_the_checkout(package: Path) -> None:
    library = _assets(package.parents[3])
    found = find_data({}, package)
    assert found is not None
    assert found.models.path == library
    assert str(library) in found.line()


@posix
@pytest.mark.parametrize("writable", [".", "assets", "pyproject.toml"])
@pytest.mark.parametrize("bit", [0o020, 0o002])
def test_models_others_can_write_are_not_used(package: Path, writable: str, bit: int) -> None:
    target = (_assets(package.parents[3]).parent / writable).resolve()
    target.chmod(target.stat().st_mode | bit)
    found = find_data({}, package)
    assert found is not None
    assert found.models.path is None
    assert "other users can write" in found.line()


@posix
def test_a_folder_that_is_not_the_asset_repository_is_not_used(package: Path) -> None:
    _assets(package.parents[3], name="something-else")
    found = find_data({}, package)
    assert found is not None
    assert found.models.path is None


@posix
def test_a_library_that_does_not_load_is_not_used(package: Path) -> None:
    library = _assets(package.parents[3])
    assert library_loads(library)
    next(library.rglob("asset.yaml")).write_text("{")
    assert not library_loads(library)
    found = find_data({}, package)
    assert found is not None
    assert found.models.path is None
    # A server does not wait for the trial: it takes the folder out again.
    said: list[str] = []
    environ: dict[str, str] = {}
    thread = use_found_data(said.append, environ, package)
    assert thread is not None
    thread.join(60)
    assert "ORSS_ASSET_LIBRARY" not in environ
    assert len(said) == 2
    assert "does not load" in said[1]


@posix
def test_doctor_lists_what_serve_would_find(package: Path) -> None:
    _release(package.parents[2], "v0.3.0")
    library = _assets(package.parents[3])
    spectra, models = components(find_data({}, package))
    assert spectra.available
    assert models.available
    assert str(library) in models.detail
    off, _ = components(find_data({"ORSS_OPENSPECLIB_DIR": ""}, package))
    assert not off.available
    assert "turned off" in off.detail


def test_serve_looks_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    looked: list[bool] = []
    monkeypatch.setattr(cli, "use_found_data", lambda say: looked.append(True))
    monkeypatch.setattr(api_server, "serve", lambda *a, **k: None)
    result = CliRunner().invoke(cli.app, ["serve", "--workspace", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    assert looked == [True]


def test_nothing_else_looks(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Library code, command-line runs and the tests read only what the environment names."""
    importers = set()
    for source in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names]
            if any(n.startswith("orss.services.find_data") for n in names):
                importers.add(source.relative_to(SRC).as_posix())
    assert importers == {"cli/main.py"}

    def never(*_: object, **__: object) -> None:
        raise AssertionError("looked for data")

    monkeypatch.setattr(finding, "find_data", never)
    monkeypatch.setattr(cli, "use_found_data", never)
    examples = tmp_path / "examples"
    shutil.copytree(repo_root / "examples", examples)
    result = CliRunner().invoke(cli.app, ["check", str(examples / "flat_site_sentinel2.run.yaml")])
    assert result.exit_code == 0, result.output
    # And the tests' own environment says there is nothing to find.
    for variable in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_ASSET_LIBRARY"):
        assert variable in os.environ
