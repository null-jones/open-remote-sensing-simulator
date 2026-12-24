"""WP-2.0f: what `orss serve` finds by itself in a source checkout, and that nothing else does."""

import ast
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from tests.scene.recipes.fake_library import make_library
from tests.services.jobs.conftest import make_runner as make_runner
from tests.services.run.test_gas_hook import transparent_table
from typer.testing import CliRunner

import orss
from orss.api import server as api_server
from orss.atmosphere.gas import save_gas_table
from orss.cli import main as cli
from orss.materials.starter import load_starter_definition
from orss.services import car_park_example, settling
from orss.services import find_data as finding
from orss.services.find_data import components, find_data, library_loads, use_found_data
from orss.services.jobs.runner import JobRunner
from orss.services.solar import open_solar

posix = pytest.mark.skipif(os.name != "posix", reason="owners and modes are POSIX")
SRC = Path(orss.__file__).parent


class _StopError(Exception):
    """Raised where the example would first write."""


def _stop() -> None:
    raise _StopError


@pytest.fixture(autouse=True)
def _no_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settling, "_current", None)
    # this machine's fetched data is not the tests'
    monkeypatch.setattr(finding, "data_dir", lambda: tmp_path / "no-data")


def _set_here(environ: dict[str, str]) -> dict[str, str]:
    """``environ`` without the note of what ORSS itself put there."""
    return {k: v for k, v in environ.items() if not k.startswith("ORSS_FOUND")}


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


def _installed(tmp_path: Path) -> Path:
    """``orss/__init__.py`` of an installed package."""
    package = tmp_path / "lib" / "site-packages" / "orss"
    package.mkdir(parents=True)
    return package / "__init__.py"


def test_only_a_source_checkout_is_looked_in(
    tmp_path: Path, package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkout's ``data`` is read only when ORSS runs from that checkout."""
    monkeypatch.setattr(finding, "data_dir", lambda: tmp_path / "userdata")
    _release(package.parents[2], "v0.3.0")
    other = _checkout(tmp_path / "other")
    _project(tmp_path / "other", "not-orss")
    monkeypatch.chdir(package.parents[2])  # where one is does not count
    for elsewhere in (_installed(tmp_path), other):
        found = find_data({}, elsewhere)
        assert found is not None
        assert found.environment() == {}
    assert find_data({}, package) is not None


def test_an_installed_orss_looks_in_its_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14a: spectra, saved packs, the sun, the gas table and models are found there."""
    data = tmp_path / "userdata"
    monkeypatch.setattr(finding, "data_dir", lambda: data)
    release = _release(tmp_path, "v0.3.0")
    data.mkdir()
    (tmp_path / "data").rename(data / "data")
    (data / "data" / "openspeclib").rename(data / "openspeclib")
    release = data / "openspeclib" / release.name
    (data / "packs").mkdir()
    (data / "packs" / "reflectance.parquet").write_bytes(b"PAR1")
    (data / "packs" / "leaves.parquet").write_bytes(b"PAR1")
    for relative in ("solar", "hitran"):
        (data / relative).mkdir()
    sun = data / finding._SUN_FILE.removeprefix("data/")
    sun.write_bytes(b"sun")
    gas = data / finding._GAS_FILE.removeprefix("data/")
    gas.write_bytes(b"gas")
    monkeypatch.setattr(finding.importlib.util, "find_spec", lambda name: object())
    make_library(data / "assets")
    (data / "assets").chmod((data / "assets").stat().st_mode & ~0o022)
    installed = _installed(tmp_path)
    found = find_data({}, installed, load=False)
    assert found is not None
    assert found.environment() == {
        "ORSS_MATERIAL_PACK": str(data / "packs" / "reflectance.parquet"),
        "ORSS_LEAF_PACK": str(data / "packs" / "leaves.parquet"),
        "ORSS_OPENSPECLIB_DIR": str(release),
        "ORSS_ASSET_LIBRARY": str((data / "assets").resolve()),
        "ORSS_SOLAR_SPECTRUM": str(sun),
        "ORSS_GAS_TABLE": str(gas),
    }
    assert [line.startswith("Data: ") for line in found.lines()] == [True] * 6


def test_the_environment_wins_over_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "userdata"
    (data / "packs").mkdir(parents=True)
    (data / "packs" / "reflectance.parquet").write_bytes(b"PAR1")
    (data / "assets").mkdir()
    monkeypatch.setattr(finding, "data_dir", lambda: data)
    switched = dict.fromkeys(
        (
            "ORSS_MATERIAL_PACK",
            "ORSS_LEAF_PACK",
            "ORSS_ASSET_LIBRARY",
            "ORSS_SOLAR_SPECTRUM",
            "ORSS_GAS_TABLE",
        ),
        "",
    )
    found = find_data(switched, _installed(tmp_path))
    assert found is not None
    assert found.environment() == {}
    monkeypatch.setattr(finding, "data_dir", lambda: None)
    assert find_data({}, _installed(tmp_path / "again")) is None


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


@pytest.mark.parametrize("value", ["", "/elsewhere"])
def test_a_set_variable_wins_for_models(package: Path, value: str) -> None:
    """``ORSS_ASSET_LIBRARY=`` (empty) turns the search for models off."""
    _assets(package.parents[3])
    environ = {"ORSS_ASSET_LIBRARY": value}
    assert use_found_data(lambda _: None, environ, package) is None
    assert _set_here(environ) == {"ORSS_ASSET_LIBRARY": value}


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


def test_a_folder_that_is_not_the_asset_repository_is_not_used(package: Path) -> None:
    _assets(package.parents[3], name="something-else")
    found = find_data({}, package)
    assert found is not None
    assert found.models.path is None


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
    # no server is started, so another program's hold on the default port is nothing to this test
    monkeypatch.setattr("orss.services.studio.port_in_use", lambda host, port: False)
    result = CliRunner().invoke(cli.app, ["serve", "--workspace", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    assert looked == [True]


def test_nothing_else_looks(
    tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Library code and the tests read only what the environment names, and a command looks for
    nothing where the environment says."""
    importers = set()
    for source in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names]
            if any(n.startswith("orss.services.find_data") for n in names):
                importers.add(source.relative_to(SRC).as_posix())
    # besides the commands: `orss studio`, and `orss data list`
    # and those that look again after data was installed (a server's requests and its jobs)
    assert importers == {
        "cli/main.py",
        "api/studio.py",
        "api/context.py",
        "services/data.py",
        "services/data_setup.py",
        "services/jobs/_child.py",
        "mcp/server.py",
        "services/datasets.py",
    }

    def never(*_: object, **__: object) -> None:
        raise AssertionError("looked for data")

    monkeypatch.setattr(finding, "_newest_release", never)
    monkeypatch.setattr(finding, "_data_file", never)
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


def test_the_sun_and_the_gas_table_of_the_checkout_are_used(package: Path) -> None:
    root = package.parents[2]
    sun, table = _sun_file(root), _table(root)
    environ: dict[str, str] = {}
    said = _served(package, environ)
    assert _set_here(environ) == {"ORSS_SOLAR_SPECTRUM": str(sun), "ORSS_GAS_TABLE": str(table)}
    assert [line.split()[1] for line in said] == ["no", "no", "measured", "gas"]
    assert "ORSS_GAS_TABLE= turns gas off" in said[-1]
    listed = components(find_data({}, package))
    assert [c.available for c in listed] == [False, False, True, True]


def test_doctor_says_how_to_turn_the_gas_off(package: Path) -> None:
    # a short name: doctor's detail has a length limit, and test paths are long
    given = finding.Findings(
        *[finding.Finding("x")] * 3,
        finding._tried(finding.Finding("ORSS_GAS_TABLE", _table(package.parents[2]))),
    )
    listed = components(replace(given, gas=replace(given.gas, path=Path("gas_table.npz"))))
    assert "ORSS_GAS_TABLE= turns gas off" in listed[-1].detail


def test_a_worktree_finds_them_in_the_main_checkout(tmp_path: Path) -> None:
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
    assert _set_here(environ) == {"ORSS_SOLAR_SPECTRUM": value, "ORSS_GAS_TABLE": value}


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
    assert "get it again" in lines[-1]


def test_a_sun_file_that_does_not_read_is_not_used(package: Path) -> None:
    path = package.parents[2] / SUN
    path.parent.mkdir(parents=True)
    path.write_text("text")
    environ: dict[str, str] = {}
    lines = _served(package, environ)
    assert "ORSS_SOLAR_SPECTRUM" not in environ
    assert "cannot be read" in lines[-1]


# Jobs and the example wait for the look


def _held(monkeypatch: pytest.MonkeyPatch, name: str, result: object) -> threading.Event:
    """``finding.<name>`` answers ``result`` only once the returned event is set."""
    release = threading.Event()

    def slow(_: Path) -> object:
        assert release.wait(60)
        return result

    monkeypatch.setattr(finding, name, slow)
    return release


def _in_thread(work: Callable[[], object]) -> tuple[threading.Thread, list[object]]:
    done: list[object] = []
    thread = threading.Thread(target=lambda: done.append(work()), daemon=True)
    thread.start()
    return thread, done


def test_a_job_waits_until_the_gas_table_has_been_looked_at(
    package: Path, make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _table(package.parents[2])
    release = _held(monkeypatch, "gas_table_problem", None)
    environ: dict[str, str] = {}
    thread = use_found_data(lambda _: None, environ, package)
    assert thread is not None
    runner = make_runner()
    submit, done = _in_thread(
        lambda: (
            runner.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0}),
            dict(environ),
        )
    )
    submit.join(0.5)
    assert not done
    assert runner.list_jobs().jobs == ()  # other calls answer meanwhile
    release.set()
    submit.join(60)
    thread.join(60)
    assert _set_here(done[0][1]) == {"ORSS_GAS_TABLE": str(table)}  # type: ignore[index]


def test_a_look_that_takes_too_long_is_given_up_for_good(
    package: Path, make_runner: Callable[..., JobRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first job goes without, so every later one does too."""
    _table(package.parents[2])
    release = _held(monkeypatch, "gas_table_problem", None)
    monkeypatch.setattr(settling, "LIMIT_S", 0.1)
    said: list[str] = []
    environ: dict[str, str] = {}
    thread = use_found_data(said.append, environ, package)
    assert thread is not None
    make_runner().submit("test.sleep_count", {"steps": 1, "step_interval_s": 0})
    assert "gas table not checked within" in said[-1]
    assert "restart orss serve" in said[-1]
    release.set()
    thread.join(60)
    assert _set_here(environ) == {}
    assert not settling.settling()


@pytest.mark.parametrize("loads", [True, False, None])
def test_the_example_waits_for_the_asset_library(
    tmp_path: Path, package: Path, monkeypatch: pytest.MonkeyPatch, loads: bool | None
) -> None:
    """None: the library is not looked at in time."""
    library = _assets(package.parents[3])
    release = _held(monkeypatch, "library_loads", loads)
    if loads is None:
        monkeypatch.setattr(settling, "LIMIT_S", 0.1)
    monkeypatch.delenv("ORSS_ASSET_LIBRARY")
    seen: list[str | None] = []
    monkeypatch.setattr(
        car_park_example,
        "save_document",
        lambda *a, **k: seen.append(os.environ.get("ORSS_ASSET_LIBRARY")) or _stop(),
    )
    thread = use_found_data(lambda _: None, None, package)
    assert thread is not None
    assert os.environ["ORSS_ASSET_LIBRARY"] == str(library)  # for pages, meanwhile

    def example() -> None:
        with pytest.raises(_StopError):
            car_park_example.save_car_park_example(tmp_path, author="test")

    caller, _ = _in_thread(example)
    if loads is not None:
        caller.join(0.3)
        assert not seen
        release.set()
    caller.join(60)
    assert seen == [str(library) if loads else None]
    release.set()
    thread.join(60)


def test_a_job_queued_before_the_start_waits_without_holding_anyone(
    make_runner: Callable[..., JobRunner],
) -> None:
    before = make_runner(max_concurrent=1)
    first = before.submit("test.sleep_count", {"steps": 600, "step_interval_s": 0.1})
    queued = before.submit("test.sleep_count", {"steps": 1, "step_interval_s": 0})
    look = settling.begin(lambda: None)
    runner = make_runner(max_concurrent=4)  # there is room for it now
    assert runner.status(queued.job_id).state == "queued"
    look.done()
    assert runner.wait(queued.job_id, timeout_s=60).status.state == "succeeded"
    runner.cancel(first.job_id)
    runner.wait(first.job_id, timeout_s=60)


# WP-2.14l: what came with the application, looking again, and the commands


@pytest.fixture
def included(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    found = tmp_path / "app-data"
    monkeypatch.setattr(finding, "included_dir", lambda: found)
    return found


def _gas_at(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_gas_table(replace(transparent_table(1e-27), water_line_wings="cut_25cm"), path)
    return path


@pytest.mark.parametrize("installed", [False, True])
def test_included_data_is_last_in_order(
    package: Path, included: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: bool
) -> None:
    """WP-2.14l AC5: variable, checkout, data folder, then what came with ORSS."""
    if installed:
        monkeypatch.setattr(finding, "_checkout", lambda _: None)
    data = tmp_path / "user"
    monkeypatch.setattr(finding, "data_dir", lambda: data)

    def gas() -> Path | None:
        found = find_data({}, package)
        assert found is not None
        return found.gas.path

    assert gas() is None
    own = _gas_at(included / "hitran" / "gas_table.npz")
    assert gas() == own
    fetched = _gas_at(data / "hitran" / "gas_table.npz")
    assert gas() == fetched
    if not installed:
        built = _gas_at(package.parents[2] / "data" / "hitran" / "gas_table.npz")
        assert gas() == built.resolve()
    said = find_data({"ORSS_GAS_TABLE": ""}, package)
    assert said is not None
    assert said.gas.path is None


def test_included_packs_and_the_note(
    package: Path, included: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC5: a made-up pack that came with ORSS is used where there is nothing else."""
    (included / "packs").mkdir(parents=True)
    (included / "packs" / "reflectance.parquet").write_bytes(b"PAR1")
    found = find_data({}, package, load=False)
    assert found is not None
    assert found.pack is not None
    assert found.pack.path == included / "packs" / "reflectance.parquet"
    assert found.pack.note == "included with the application"


def test_data_installed_later_is_looked_for_again(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l addition: what ORSS put into the environment follows what is installed; the
    user's own variables stay."""
    data = tmp_path / "user"
    monkeypatch.setattr(finding, "data_dir", lambda: data)
    environ = {"ORSS_SOLAR_SPECTRUM": "synthetic"}
    _served(package, environ)
    assert not finding.refresh_data(environ, package)
    table = _gas_at(data / "hitran" / "gas_table.npz")
    (data / finding.CHANGE_MARK).write_text("1")
    assert finding.refresh_data(environ, package)
    assert environ["ORSS_GAS_TABLE"] == str(table)
    assert environ["ORSS_SOLAR_SPECTRUM"] == "synthetic"
    table.unlink()
    (data / finding.CHANGE_MARK).write_text("2")
    assert finding.refresh_data(environ, package)
    assert "ORSS_GAS_TABLE" not in environ
    assert not finding.refresh_data({}, package)  # nothing ORSS put there: left alone


def test_commands_take_the_sun_and_the_gas_table_as_serve_does(package: Path) -> None:
    """WP-2.14l AC5: run, check and mcp find both and name them."""
    root = package.parents[2]
    sun, table = _sun_file(root), _table(root)
    environ: dict[str, str] = {}
    lines = finding.use_data(environ, package)
    assert environ == {"ORSS_SOLAR_SPECTRUM": str(sun), "ORSS_GAS_TABLE": str(table)}
    assert [line.split("[")[1] for line in lines] == ["ORSS_SOLAR_SPECTRUM]", "ORSS_GAS_TABLE]"]
    off = {"ORSS_SOLAR_SPECTRUM": "", "ORSS_GAS_TABLE": ""}
    lines = finding.use_data(off, package)
    assert lines == (
        "Data: no measured sun [ORSS_SOLAR_SPECTRUM]",
        "Data: no gas table [ORSS_GAS_TABLE]",
    )


def test_an_empty_or_unset_sun_variable_means_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC5: the current directory is not looked in; only the variable names a file."""
    monkeypatch.chdir(tmp_path)
    named = _sun_file(tmp_path)
    for value in ("", None):
        if value is None:
            monkeypatch.delenv("ORSS_SOLAR_SPECTRUM")
        else:
            monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", value)
        assert open_solar().spectrum.is_synthetic
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(named))
    assert not open_solar().spectrum.is_synthetic


def test_with_a_material_pack_nothing_says_there_are_no_spectra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.17e, point 3: a fresh installation after ``orss data get``: ``orss serve`` and
    ``orss doctor`` say what a run uses."""
    packs = tmp_path / "data" / "data-v1" / "packs"
    packs.mkdir(parents=True)
    for name in ("spectra.parquet", "leaves.parquet"):
        (packs / name).write_bytes(b"PAR1")
    monkeypatch.setattr(finding, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(finding, "included_dir", lambda: tmp_path / "nothing-included")
    package = tmp_path / "site-packages" / "orss" / "__init__.py"
    environ: dict[str, str] = {}
    finding.use_spectra(environ, package)
    assert environ["ORSS_MATERIAL_PACK"] == str(packs)  # what a run uses
    said: list[str] = []
    assert use_found_data(said.append, {}, package) is None
    assert any(line.startswith(f"Data: material pack {packs}") for line in said)
    assert not any("no spectra" in line for line in said)
    assert any("spectra: a run takes them from the material pack" in line for line in said)
    listed = {c.name: c for c in components(find_data({}, package))}
    assert listed["Material spectra"].available
    assert "material pack" in listed["Material spectra"].detail


def test_what_is_missing_is_to_be_had_with_orss_data_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.17e, point 3: no line and no row asks for a variable to be set."""
    monkeypatch.setattr(finding, "included_dir", lambda: tmp_path / "nothing-included")
    package = tmp_path / "site-packages" / "orss" / "__init__.py"
    found = find_data({}, package)
    assert found is not None
    said = "\n".join(found.lines())
    details = [c.detail for c in components(found)]
    for command in ("`orss data get`", "`orss data get solar`", "`orss data get gas-table`"):
        assert command in said
        assert any(command in d for d in details)
    assert not any("set ORSS_" in d or "serve" in d for d in details)


@pytest.mark.parametrize("variable", ["ORSS_OPENSPECLIB_DIR", "ORSS_GAS_TABLE"])
def test_wp217j_the_line_of_a_set_variable_does_not_say_there_is_none(
    package: Path, variable: str
) -> None:
    """The user's own setting is used, so "no spectra (set by ...)" was untrue."""
    findings = find_data({variable: "/somewhere"}, package, load=False)
    assert findings is not None
    line = next(line for line in findings.lines() if line.endswith(f"[{variable}]"))
    assert " as " in line
    assert "no " not in line


def test_wp217j_an_empty_variable_still_says_there_is_none(package: Path) -> None:
    findings = find_data({"ORSS_OPENSPECLIB_DIR": ""}, package, load=False)
    assert findings is not None
    assert any(
        line.startswith("Data: no spectra (turned off by ORSS_OPENSPECLIB_DIR)")
        for line in findings.lines()
    )
