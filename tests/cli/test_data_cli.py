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
from orss.services import data, find_data
from orss.services.run.plan import materials_problem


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
    assert "tiny  missing" in listed.stdout
    assert "Fetch these yourself" in listed.stdout

    said_no = orss(server, "get", "tiny", answer="n\n")
    assert said_no.exit_code == 1
    for text in (
        "example.invalid/page",
        "licence of a.bin",
        "citation of b.bin",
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
    assert "Already" in orss(server, "get", "tiny").stdout

    assert orss(server, "remove", "tiny", answer="n\n").exit_code == 1
    removed = orss(server, "remove", "tiny", "--yes", "--json")
    assert sorted(json.loads(removed.stdout)["removed"]) == sorted(CONTENT)
    assert "deleted 0" in orss(server, "remove", "tiny", "-y").stdout


def test_a_damaged_file_is_not_replaced_unasked(server: Script, root: Path) -> None:
    """WP-2.14h AC2: a file of the right size and wrong content is asked about like a download."""
    assert orss(server, "get", "tiny", "-y").exit_code == 0
    (root / "sets" / "v1.0.0" / "b.bin").write_bytes(bytes(len(CONTENT["b.bin"])))
    asked = len(server.requests)
    refused = orss(server, "get", "tiny", answer="n\n")
    assert refused.exit_code == 1
    assert "nothing was downloaded" in refused.stderr
    assert len(server.requests) == asked
    assert orss(server, "get", "tiny", "-y").exit_code == 0
    assert len(server.requests) == asked + 1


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
    assert (unknown.exit_code, "can fetch: tiny" in unknown.stderr) == (1, True)
    by_hand = orss(server, "get", "byhand")
    assert (by_hand.exit_code, "their terms" in by_hand.stderr) == (1, True)
    server.plan["a.bin"] = ["html"]
    failed = orss(server, "get", "tiny", "-y")
    assert (failed.exit_code, "web page" in failed.stderr) == (2, True)


def test_ctrl_c(server: Script, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC6: Ctrl+C says the download is kept and exits 130."""

    def stop(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(data, "get_data", stop)
    stopped = orss(server, "get", "tiny", "-y")
    assert (stopped.exit_code, "kept" in stopped.stderr) == (130, True)


def _fetched(root: Path) -> Path:
    release = root / "openspeclib" / "v0.3.0"
    release.mkdir(parents=True)
    for name in load_starter_definition().collections:
        (release / f"{name}.parquet").write_bytes(b"PAR1")
    return release


@pytest.fixture
def unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(find_data, "data_dir", lambda: tmp_path / "data")
    for variable in ("ORSS_OPENSPECLIB_DIR", "ORSS_MATERIAL_PACK"):
        monkeypatch.delenv(variable, raising=False)
    return tmp_path / "data"


def test_commands_find_fetched_spectra(unset: Path, tmp_path: Path) -> None:
    """WP-2.14h AC4: a command finds what was fetched without a variable, and says so."""
    release = _fetched(unset)
    result = CliRunner().invoke(build_app(), ["check", str(tmp_path / "none.yaml")])
    assert f"Data: spectra {release}" in result.stderr
    assert os.environ["ORSS_OPENSPECLIB_DIR"] == str(release)


@pytest.mark.parametrize("variable", ["ORSS_OPENSPECLIB_DIR", "ORSS_MATERIAL_PACK"])
def test_a_set_variable_wins(unset: Path, variable: str) -> None:
    """WP-2.14h AC4: a variable that is set, even to nothing, wins."""
    _fetched(unset)
    assert find_data.use_fetched_spectra({variable: ""}) is None
    assert find_data.use_fetched_spectra({}) is not None


def test_nothing_fetched(unset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC4: without fetched data or a home nothing changes."""
    assert find_data.use_fetched_spectra({}) is None
    monkeypatch.setattr(find_data, "data_dir", lambda: None)
    assert find_data.use_fetched_spectra({}) is None


@pytest.mark.parametrize("installed", [False, True])
def test_the_server_finds_fetched_spectra(unset: Path, tmp_path: Path, installed: bool) -> None:
    """WP-2.14h AC4: `orss serve`, installed or from a checkout, finds what was fetched."""
    release = _fetched(unset)
    package = tmp_path / ("lib" if installed else "work/src") / "orss" / "__init__.py"
    package.parent.mkdir(parents=True)
    if not installed:
        (tmp_path / "work" / "pyproject.toml").write_text('[project]\nname = "orss"\n')
    found = find_data.find_data({}, package, load=False)
    assert found is not None
    assert found.spectra.path == release


def test_the_first_message_names_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC4: what a new user is told when spectra are missing names the command."""
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", "")
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    assert "orss data get openspeclib" in str(materials_problem())
