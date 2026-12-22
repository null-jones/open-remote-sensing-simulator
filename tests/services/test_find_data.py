"""WP-2.0f: what `orss serve` finds by itself in a source checkout, and that nothing else does."""

import ast
import os
import shutil
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from tests.scene.recipes.fake_library import make_library
from tests.services.run.test_gas_hook import transparent_table
from typer.testing import CliRunner

import orss
from orss.api import server as api_server
from orss.atmosphere.gas import save_gas_table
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
    assert "main checkout" in "\n".join(found.lines())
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
    assert str(library) in "\n".join(found.lines())


@posix
@pytest.mark.parametrize("writable", [".", "assets", "pyproject.toml"])
@pytest.mark.parametrize("bit", [0o020, 0o002])
def test_models_others_can_write_are_not_used(package: Path, writable: str, bit: int) -> None:
    target = (_assets(package.parents[3]).parent / writable).resolve()
    target.chmod(target.stat().st_mode | bit)
    found = find_data({}, package)
    assert found is not None
    assert found.models.path is None
    assert "other users can write" in "\n".join(found.lines())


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
    assert len(said) == 5  # one line of each kind, then the news
    assert "does not load" in said[-1]


@posix
def test_doctor_lists_what_serve_would_find(package: Path) -> None:
    _release(package.parents[2], "v0.3.0")
    library = _assets(package.parents[3])
    spectra, models, _, _ = components(find_data({}, package))
    assert spectra.available
    assert models.available
    assert str(library) in models.detail
    off = components(find_data({"ORSS_OPENSPECLIB_DIR": ""}, package))[0]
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
    for variable in (
        "ORSS_MATERIAL_PACK",
        "ORSS_OPENSPECLIB_DIR",
        "ORSS_ASSET_LIBRARY",
        "ORSS_SOLAR_SPECTRUM",
        "ORSS_GAS_TABLE",
    ):
        assert variable in os.environ


# WP-2.0g: the measured sun and the gas table

SUN = "data/solar/hybrid_reference_spectrum_p1nm_resolution_c2022-11-30_with_unc.nc"
GAS = "data/hitran/gas_table.npz"


def _sun_file(root: Path) -> Path:
    path = root / SUN
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as file:
        for name, values, units in (
            ("Vacuum Wavelength", np.arange(398.0, 412.0, 0.5), "nm"),
            ("SSI", np.full(28, 1.5), "W m-2 nm-1"),
        ):
            file.create_dataset(name, data=values).attrs["units"] = units
    return path


def _table(root: Path, **changes: object) -> Path:
    path = root / GAS
    path.parent.mkdir(parents=True, exist_ok=True)
    table = replace(transparent_table(1e-27), **{"water_line_wings": "cut_25cm", **changes})
    save_gas_table(table, path)
    return path


def _served(package: Path, environ: dict[str, str]) -> list[str]:
    said: list[str] = []
    thread = use_found_data(said.append, environ, package)
    if thread is not None:
        thread.join(60)
    return said


def test_a_good_gas_table_is_named_and_left(package: Path) -> None:
    table = _table(package.parents[2])
    environ: dict[str, str] = {}
    said = _served(package, environ)
    assert "ORSS_GAS_TABLE" not in environ
    assert f"found {table}" in said[-1]
    assert "not used unless ORSS_GAS_TABLE" in said[-1]


def test_the_sun_and_the_gas_table_of_the_checkout_are_used(
    package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gas table as it will be if it becomes a default."""
    monkeypatch.setattr(finding, "GAS_BY_DEFAULT", True)
    root = package.parents[2]
    sun, table = _sun_file(root), _table(root)
    environ: dict[str, str] = {}
    said = _served(package, environ)
    assert environ == {"ORSS_SOLAR_SPECTRUM": str(sun), "ORSS_GAS_TABLE": str(table)}
    assert [line.split()[1] for line in said] == ["no", "no", "measured", "gas"]
    listed = components(find_data({}, package))
    assert [c.available for c in listed] == [False, False, True, True]


def test_a_worktree_finds_them_in_the_main_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(finding, "GAS_BY_DEFAULT", True)
    main, tree = tmp_path / "main", tmp_path / "tree"
    package = _checkout(tree)
    own = main / ".git" / "worktrees" / "tree"
    own.mkdir(parents=True)
    (own / "commondir").write_text("../..\n")
    (tree / ".git").write_text(f"gitdir: {own}\n")
    sun, table = _sun_file(main), _table(main)
    found = find_data({}, package)
    assert found is not None
    assert (found.sun.path, found.gas.path) == (sun.resolve(), table.resolve())
    assert "main checkout" in found.lines()[-1]


@pytest.mark.parametrize("value", ["", "elsewhere"])
def test_a_set_variable_wins_for_the_sun_and_the_gas(package: Path, value: str) -> None:
    root = package.parents[2]
    _sun_file(root)
    _table(root)
    environ = {"ORSS_SOLAR_SPECTRUM": value, "ORSS_GAS_TABLE": value}
    _served(package, environ)
    assert environ == {"ORSS_SOLAR_SPECTRUM": value, "ORSS_GAS_TABLE": value}


def test_without_the_solar_extra_the_sun_is_left(
    package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sun_file(package.parents[2])
    monkeypatch.setattr(finding.importlib.util, "find_spec", lambda name: None)
    found = find_data({}, package)
    assert found is not None
    assert found.sun.path is None
    assert "solar' extra" in found.sun.note


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        ("garbage", "cannot be read"),
        ("old", "without ozone"),
        ("unrecorded", "without ozone"),
        ("narrow", "covers only 300 to 1000 nm"),
    ],
)
def test_a_wrong_or_old_gas_table_is_named_and_not_used(
    package: Path, damage: str, said: str
) -> None:
    root = package.parents[2]
    if damage == "garbage":
        (root / GAS).parent.mkdir(parents=True)
        (root / GAS).write_bytes(b"not a table")
    elif damage == "old":
        _table(root, absent=("O3 (Chappuis, Huggins and Wulf bands)",))
    elif damage == "unrecorded":
        _table(root, water_line_wings="unrecorded")
    else:
        whole = transparent_table(1e-27)
        _table(
            root,
            cell_edges_nm=whole.cell_edges_nm[:71],
            point_cell=whole.point_cell[:70],
            wavelength_nm=whole.wavelength_nm[:70],
            weight=whole.weight[:70],
            cross_section_cm2={"O2": whole.cross_section_cm2["O2"][..., :70]},
        )
    environ: dict[str, str] = {}
    lines = _served(package, environ)
    assert "ORSS_GAS_TABLE" not in environ
    assert said in lines[-1]
    assert "mise run build-gas-table" in lines[-1]


def test_a_sun_file_that_does_not_read_is_not_used(package: Path) -> None:
    path = package.parents[2] / SUN
    path.parent.mkdir(parents=True)
    path.write_text("text")
    environ: dict[str, str] = {}
    lines = _served(package, environ)
    assert "ORSS_SOLAR_SPECTRUM" not in environ
    assert "cannot be read" in lines[-1]
