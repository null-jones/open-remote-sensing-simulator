"""WP-2.14h: ``orss data``, and that what it fetched is found."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.services.dataserver import CONTENT, Script, catalogue, serving
from typer.testing import CliRunner, Result

from orss.cli.main import build_app
from orss.materials.starter import load_starter_definition
from orss.scene.recipes.model_index import shipped_index
from orss.services import data, data_setup, find_data
from orss.services.run import plan


@pytest.fixture
def server() -> Iterator[Script]:
    with serving() as script:
        yield script


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(data, "data_dir", lambda: tmp_path / "data")
    return tmp_path / "data"


def orss(server: Script, *args: str, answer: str | None = None) -> Result:
    app = build_app(catalogue=catalogue(server))
    return CliRunner().invoke(app, ["data", *args], input=answer)


def test_list_get_remove(server: Script, root: Path) -> None:
    """WP-2.14h AC2: list, get after a yes, remove; JSON for machines."""
    listed = orss(server, "list")
    assert listed.exit_code == 0
    assert listed.stdout.splitlines()[0].split()[:2] == ["tiny", "missing"]
    assert "Fetch these yourself" in orss(server, "list", "--long").stdout

    said_no = orss(server, "get", "tiny", answer="n\n")
    assert said_no.exit_code == 1
    for text in (
        "example.invalid/page",
        "licence of a.bin",
        "citations: orss data list --json",
        str(root / "sets" / "v1.0.0"),
        "nothing was downloaded",
    ):
        assert text in said_no.stderr
    assert not server.requests

    got = orss(server, "get", "tiny", answer="y\n")
    assert got.exit_code == 0, got.stderr
    assert "Installed tiny" in got.stdout
    assert "find it without a setting" in got.stdout
    found = json.loads(orss(server, "list", "--json").stdout)
    assert found[0]["state"] == "installed"
    assert found[0]["files"][0]["licence"] == "licence of a.bin"
    assert "tiny is already in" in orss(server, "get", "tiny").stdout

    assert orss(server, "remove", "tiny", answer="n\n").exit_code == 1
    removed = orss(server, "remove", "tiny", "--yes", "--json")
    assert sorted(json.loads(removed.stdout)["removed"]) == sorted(CONTENT)
    nothing = orss(server, "remove", "tiny")  # and no question
    assert (nothing.exit_code, "nothing of tiny is installed" in nothing.stdout) == (0, True)


def test_a_damaged_file_is_not_replaced_unasked(server: Script, root: Path) -> None:
    """WP-2.14h AC2: a file of the right size and wrong content is asked about like a download."""
    assert orss(server, "get", "tiny", "-y").exit_code == 0
    (root / "sets" / "v1.0.0" / "b.bin").write_bytes(bytes(len(CONTENT["b.bin"])))
    asked = len(server.requests)
    refused = orss(server, "get", "tiny", answer="n\n")
    assert refused.exit_code == 1
    assert "nothing was downloaded" in refused.stderr
    assert "replaces: b.bin" in refused.stderr
    assert len(server.requests) == asked
    assert orss(server, "get", "tiny", "-y").exit_code == 0
    assert len(server.requests) == asked + 1


def test_import_asks_before_replacing_and_remove_names_what_it_keeps(
    server: Script, root: Path, tmp_path: Path
) -> None:
    """WP-2.14h AC2: import says what it replaces and asks; without an answer it says --yes."""
    source = tmp_path / "usb"
    source.mkdir()
    for name, content in CONTENT.items():
        (source / name).write_bytes(content)
    folder = root / "sets" / "v1.0.0"
    folder.mkdir(parents=True)
    (folder / "a.bin").write_bytes(b"my own")
    silent = orss(server, "import", "tiny", str(source))
    assert silent.exit_code == 1
    assert "replaces: a.bin" in silent.stderr
    assert "Add --yes" in silent.stderr
    assert (folder / "a.bin").read_bytes() == b"my own"
    kept = orss(server, "remove", "tiny", "-y", "--json")
    assert json.loads(kept.stdout) == {"name": "tiny", "removed": [], "kept": ["a.bin"]}
    assert "not installed by ORSS: a.bin" in orss(server, "remove", "tiny").stdout
    assert orss(server, "import", "tiny", str(source), "--yes").exit_code == 0
    assert (folder / "a.bin").read_bytes() == CONTENT["a.bin"]


def test_get_json_and_import(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC2: with --json only JSON is on stdout, for get and import."""
    got = orss(server, "get", "tiny", "--yes", "--json")
    assert json.loads(got.stdout)["state"] == "installed"
    source = tmp_path / "usb"
    source.mkdir()
    for name, content in CONTENT.items():
        (source / name).write_bytes(content)
    orss(server, "remove", "tiny", "-y")
    imported = orss(server, "import", "tiny", str(source), "--json")
    assert json.loads(imported.stdout)["state"] == "installed"


def test_errors_and_exit_codes(server: Script, root: Path) -> None:
    """WP-2.14h AC3: a wrong name exits 1, a failure 2, both with what to do."""
    unknown = orss(server, "get", "nothing")
    assert (unknown.exit_code, "there are: tiny" in unknown.stderr) == (1, True)
    by_hand = orss(server, "get", "byhand")
    assert (by_hand.exit_code, "their terms" in by_hand.stderr) == (1, True)
    server.plan["a.bin"] = ["html"]
    failed = orss(server, "get", "tiny", "-y")
    assert (failed.exit_code, "web page" in failed.stderr) == (2, True)


def test_ctrl_c(server: Script, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC6: Ctrl+C says the download is kept and exits 130."""

    def stop(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(data_setup, "get_data", stop)
    stopped = orss(server, "get", "tiny", "-y")
    assert (stopped.exit_code, "kept" in stopped.stderr) == (130, True)


def _fetched(data_folder: Path) -> Path:
    release = data_folder / "openspeclib" / "v0.3.0"
    release.mkdir(parents=True)
    for name in load_starter_definition().collections:
        (release / f"{name}.parquet").write_bytes(b"PAR1")
    return release


@pytest.fixture
def unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(find_data, "data_dir", lambda: tmp_path / "data")
    for variable in ("ORSS_OPENSPECLIB_DIR", "ORSS_MATERIAL_PACK", "ORSS_LEAF_PACK"):
        monkeypatch.delenv(variable, raising=False)
    return tmp_path / "data"


def _package(tmp_path: Path, kind: str) -> Path:
    """``orss/__init__.py`` of an installed ORSS or of a checkout at ``tmp_path/work``."""
    package = tmp_path / ("lib" if kind == "installed" else "work/src") / "orss" / "__init__.py"
    package.parent.mkdir(parents=True)
    if kind == "checkout":
        (tmp_path / "work" / "pyproject.toml").write_text('[project]\nname = "orss"\n')
    return package


@pytest.mark.parametrize("kind", ["installed", "checkout"])
def test_serve_and_commands_use_the_same_spectra(unset: Path, tmp_path: Path, kind: str) -> None:
    """WP-2.14h AC4: one rule for `orss serve`, `doctor` and the other commands: a variable,
    the checkout's data/, the data folder; a saved pack there beats the release (review S5)."""
    package = _package(tmp_path, kind)
    fetched = _fetched(unset)
    (unset / "packs").mkdir()
    (unset / "packs" / "reflectance.parquet").write_bytes(b"PAR1")
    own = _fetched(tmp_path / "work" / "data") if kind == "checkout" else None
    found = find_data.find_data({}, package, load=False)
    assert found is not None
    environ: dict[str, str] = {}
    lines = find_data.use_spectra(environ, package)
    wanted = found.environment()
    assert environ == {
        k: v
        for k, v in wanted.items()
        if k in ("ORSS_MATERIAL_PACK", "ORSS_LEAF_PACK", "ORSS_OPENSPECLIB_DIR")
    }
    assert environ["ORSS_OPENSPECLIB_DIR"] == str(own or fetched)
    assert ("ORSS_MATERIAL_PACK" in environ) is (kind == "installed")
    assert len(lines) == len(environ)


@pytest.mark.parametrize("variable", ["ORSS_OPENSPECLIB_DIR", "ORSS_MATERIAL_PACK"])
@pytest.mark.parametrize("value", ["", "/somewhere"])
def test_a_set_variable_wins(unset: Path, tmp_path: Path, variable: str, value: str) -> None:
    """WP-2.14h AC4: a variable that is set, even to nothing, wins."""
    package = _package(tmp_path, "installed")
    _fetched(unset)
    (unset / "packs").mkdir()
    (unset / "packs" / "reflectance.parquet").write_bytes(b"PAR1")
    environ = {variable: value}
    find_data.use_spectra(environ, package)
    if variable == "ORSS_OPENSPECLIB_DIR":
        assert environ == {variable: value}
    else:
        assert environ[variable] == value
        assert "ORSS_OPENSPECLIB_DIR" not in environ


def test_nothing_to_find(unset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC4: without data or a home nothing changes."""
    package = _package(tmp_path, "installed")
    assert find_data.use_spectra({}, package) == ()
    monkeypatch.setattr(find_data, "data_dir", lambda: None)
    assert find_data.use_spectra({}, package) == ()
    assert find_data.data_in_use({}, package) == {}


def test_list_shows_what_is_in_use(
    server: Script, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14h AC2: a checkout or variable with the release does not read "missing", and
    files to fetch by hand have a place (review S5)."""
    monkeypatch.setattr(
        data,
        "data_in_use",
        lambda: {"spectra": ("/r/v0.3.0", "from the main checkout of this worktree")},
    )
    shipped = CliRunner().invoke(build_app(), ["data", "list", "--long"]).stdout
    assert "openspeclib  in use from elsewhere" in shipped
    assert "in use: /r/v0.3.0 (from the main checkout of this worktree)" in shipped
    assert f"data folder: {root / 'data-v1' / 'hitran'}" in shipped
    assert "gas-table  missing" in shipped


@pytest.mark.parametrize(
    ("command", "scene_takes_spectra"), [("check", True), ("check", False), ("run", True)]
)
def test_the_line_is_said_only_when_the_run_takes_spectra(
    unset: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    scene_takes_spectra: bool,
) -> None:
    """WP-2.14h AC4: the commands take the fetched spectra and say so only when used."""
    release = _fetched(unset)
    monkeypatch.setattr(find_data, "_checkout", lambda _: None)  # as an installed ORSS
    monkeypatch.setattr(plan, "run_needs_spectra", lambda _: scene_takes_spectra)
    result = CliRunner().invoke(build_app(), [command, str(tmp_path / "none.yaml"), "--verbose"])
    assert (f"Data: spectra {release}" in result.stderr) is scene_takes_spectra
    assert os.environ["ORSS_OPENSPECLIB_DIR"] == str(release)


def test_run_needs_spectra(tmp_path: Path) -> None:
    """WP-2.14h AC4: the examples that name library materials need spectra; a document that
    cannot be read does not."""
    examples = Path(__file__).resolve().parents[2] / "examples"
    assert plan.run_needs_spectra(examples / "car_park_demo.run.yaml")
    assert not plan.run_needs_spectra(tmp_path / "none.yaml")


def test_the_first_message_names_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC4: what a new user is told when spectra are missing names the command."""
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", "")
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    assert "material spectra" in str(plan.materials_problem())


def test_the_list_is_one_line_each(root: Path) -> None:
    """WP-2.14n2: name, state, size and what for, on one line each; the rest with --long."""
    short = CliRunner().invoke(build_app(), ["data", "list"]).stdout.splitlines()
    names = [line.split()[0] for line in short[:-1]]
    assert names == ["spectra", "solar", "openspeclib", "ozone", "gas-table", "models"]
    assert all(len(line) <= 100 and " MB " in line for line in short[:-1])
    assert "--long" in short[-1]
    long = CliRunner().invoke(build_app(), ["data", "list", "-l"]).stdout
    assert "licence: " in long
    assert "data folder: " in long


def test_what_was_fetched_and_is_used_reads_in_use(
    server: Script, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14n2: after a get, "in use", not "there"."""
    orss(server, "get", "tiny", "--yes")
    assert orss(server, "list").stdout.split()[:2] == ["tiny", "there"]
    folder = root / "sets" / "v1.0.0"
    monkeypatch.setattr(data, "data_in_use", lambda: {"spectra": (str(folder), "in the folder")})
    tiny = catalogue(server)
    provider = tiny.datasets[0].model_copy(update={"provides": "spectra"})
    app = build_app(catalogue=tiny.model_copy(update={"datasets": [provider]}))
    listed = CliRunner().invoke(app, ["data", "list"]).stdout
    assert listed.split()[:3] == ["tiny", "in", "use"]


def test_the_list_has_a_line_for_the_3d_models(root: Path) -> None:
    """WP-2.17e, point 6: how many are here, how many there are, and their size."""
    published = shipped_index().models
    size = sum(a.bytes for m in published for a in (m.base, m.l1) if a is not None)
    listed = CliRunner().invoke(build_app(), ["data", "list"]).stdout.splitlines()
    (line,) = [x for x in listed if x.startswith("models ")]
    assert f"0 of {len(published)} here" in line
    assert f"{size / 1e6:.1f} MB" in line
    long = CliRunner().invoke(build_app(), ["data", "list", "--long"]).stdout
    assert f"0 of {len(published)} here" in long
