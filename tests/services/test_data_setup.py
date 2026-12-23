"""WP-2.14l: fetching everything that is missing, the ready-made file, the build and the key."""

import errno
import hashlib
import io
import json
import logging
import os
import time
import urllib.error
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.services.dataserver import CONTENT, Script, serving
from tests.services.run.test_gas_hook import transparent_table
from typer.testing import CliRunner

from orss._fsutil import try_lock
from orss.atmosphere.gas import load_gas_table, save_gas_table
from orss.atmosphere.gas_build import build, hitran, lines
from orss.cli.main import build_app
from orss.errors import DataBusyError, DataCancelledError, GasBuildError, UnknownDataError
from orss.services import data, data_jobs, data_setup, datasets, find_data
from orss.services.data import Catalogue
from orss.services.jobs._child import _failure
from orss.services.run.pipeline import _gas_record

KEY = "secret-key-0123456789-abcdef"
TABLE = "gas_table.npz"
OZONE = b"made-up ozone\n" * 100


@pytest.fixture
def source(monkeypatch: pytest.MonkeyPatch) -> Iterator[Script]:
    monkeypatch.setitem(CONTENT, "o3.dat", OZONE)
    with serving() as script:
        yield script


def _file(source: Script, name: str, **extra: object) -> dict[str, object]:
    return {
        "file": name,
        "url": source.url(name),
        "bytes": len(CONTENT[name]),
        "sha256": hashlib.sha256(CONTENT[name]).hexdigest(),
        "licence": "l",
        "citation": "c",
        **extra,
    }


def _catalogue(source: Script, *, ready: dict[str, object] | None = None) -> Catalogue:
    def one(name: str, *files: str) -> dict[str, object]:
        return {
            "name": name,
            "title": f"the {name}",
            "purpose": "testing",
            "folder": name,
            "page": "https://example.invalid/page",
            "licence": f"terms of {name}",
            "files": [_file(source, f) for f in files],
        }

    return Catalogue.model_validate(
        {
            "schema_version": "1.0.0",
            "hosts": ["127.0.0.1"],
            "schemes": ["http"],
            "datasets": [one("packs", "a.bin", "b.bin"), one("ozone", "o3.dat")],
            "built": [
                {
                    "name": "gas-table",
                    "title": "the gas table",
                    "purpose": "testing",
                    "folder": "hitran",
                    "file": TABLE,
                    "page": "https://example.invalid/gas",
                    "licence": "made up",
                    "needs": ["ozone"],
                    "provides": "gas",
                    "download_bytes": 1000,
                    "minutes": 30,
                    "ready": ready,
                }
            ],
        }
    )


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    found = tmp_path / "data"
    for module in (data, find_data):
        monkeypatch.setattr(module, "data_dir", lambda: found)
    monkeypatch.setattr(find_data, "_checkout", lambda _: None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HITRAN_API_KEY", raising=False)
    monkeypatch.delenv("ORSS_GAS_TABLE")
    monkeypatch.delenv("ORSS_SOLAR_SPECTRUM")
    return found


@pytest.fixture
def catalogue(source: Script, root: Path, monkeypatch: pytest.MonkeyPatch) -> Catalogue:
    found = _catalogue(source)
    for module in (data, data_setup):
        monkeypatch.setattr(module, "load_catalogue", lambda: found)
    return found


def _write_table(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    table = replace(transparent_table(1e-27), water_line_wings="cut_25cm")
    save_gas_table(table, directory / TABLE)


def _build(directory: Path, report: Callable[[float, str], None], check: object) -> None:
    report(0.5, "half")
    _write_table(directory)


def _outcomes(result: data_setup.SetupResult) -> dict[str, str]:
    return {i.name: i.outcome for i in result.items}


def test_everything_missing_is_fetched_and_one_failure_stops_nothing(
    source: Script, root: Path, catalogue: Catalogue
) -> None:
    """WP-2.14l AC1: a failure leaves the rest; what is there stays; the gas table is not built
    unasked."""
    plan = data_setup.plan_setup(None, catalogue)
    assert [s.name for s in plan] == ["packs"]  # ozone is only for building
    source.plan["a.bin"] = ["status:500"]
    seen: list[data_setup.SetupProgress] = []
    failed = data_setup.fetch_data(["packs", "ozone"], catalogue, progress=seen.append)
    assert _outcomes(failed) == {"packs": "failed", "ozone": "fetched"}
    assert not failed.ok
    assert "500" in failed.items[0].detail
    assert [i.reason for i in failed.items] == ["unreachable", None]
    assert [p.fraction for p in seen] == sorted(p.fraction for p in seen)
    seen.clear()
    again = data_setup.fetch_data(None, catalogue, progress=seen.append)
    assert _outcomes(again) == {"packs": "fetched"}
    assert seen[-1].fraction == pytest.approx(1.0)
    asked = len(source.requests)
    assert data_setup.fetch_data(None, catalogue).items == ()
    assert len(source.requests) == asked


def test_a_fallback_address_is_used(source: Script, root: Path) -> None:
    """WP-2.14l AC2: the next address is asked when the first one fails."""
    first = _catalogue(source)
    files = [
        f.model_copy(update={"url": source.url("gone"), "fallback": [f.url]})
        for f in first.datasets[0].files
    ]
    catalogue = first.model_copy(
        update={
            "datasets": [first.datasets[0].model_copy(update={"files": files}), first.datasets[1]]
        }
    )
    source.plan["gone"] = ["status:404", "status:404"]
    assert data_setup.fetch_data(["packs"], catalogue).ok
    assert (root / "packs" / "a.bin").read_bytes() == CONTENT["a.bin"]
    raw = first.model_dump(mode="json")
    raw["datasets"][0]["files"][0]["fallback"] = ["https://evil.example/x"]
    assert not Catalogue.model_validate(raw).allows("https://evil.example/x")


def test_a_ready_made_table_replaces_the_build(
    source: Script, root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """WP-2.14l AC3: with an address and checksum in the catalogue the table is downloaded."""
    _write_table(tmp_path)
    monkeypatch.setitem(CONTENT, TABLE, (tmp_path / TABLE).read_bytes())
    catalogue = _catalogue(source, ready=_file(source, TABLE))
    assert [s.name for s in data_setup.plan_setup(None, catalogue)] == ["packs", "gas-table"]
    assert data_setup.fetch_data(None, catalogue).ok
    assert load_gas_table(root / "hitran" / TABLE).source_terms == "none; invented"
    (status,) = [s for s in data.list_data(catalogue) if s.name == "gas-table"]
    assert (status.state, status.needed, status.notice) == ("installed", False, "none; invented")
    with pytest.raises(ValueError, match=r"ready\.file"):
        _catalogue(source, ready=_file(source, "a.bin"))


def test_building_when_asked_checks_and_runs_again(root: Path, catalogue: Catalogue) -> None:
    """WP-2.14l AC3: built only by name; the ozone file comes first; a failed build can be run
    again; a table that would not be used is a failure."""
    with pytest.raises(UnknownDataError, match="comes with the application"):
        data_setup.fetch_data(["gas-table"], catalogue)

    def broken(directory: Path, *_: object) -> None:
        raise GasBuildError("stopped half way")

    first = data_setup.fetch_data(["gas-table"], catalogue, build=True, builder=broken)
    assert _outcomes(first) == {"ozone": "fetched", "gas-table": "failed"}
    assert "half way" in first.items[-1].detail

    def old(directory: Path, *_: object) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_gas_table(transparent_table(1e-27), directory / TABLE)  # without ozone

    refused = data_setup.fetch_data(["gas-table"], catalogue, build=True, builder=old)
    assert "not used" in refused.items[-1].detail
    done = data_setup.fetch_data(["gas-table"], catalogue, build=True, builder=_build)
    assert _outcomes(done) == {"ozone": "present", "gas-table": "fetched"}
    present = data_setup.fetch_data(["gas-table"], catalogue, build=True, builder=broken)
    assert _outcomes(present) == {"ozone": "present", "gas-table": "present"}


def test_cancelled_and_one_at_a_time(root: Path, catalogue: Catalogue) -> None:
    """WP-2.14l AC4."""
    with pytest.raises(DataCancelledError):
        data_setup.fetch_data(None, catalogue, cancelled=lambda: True)
    held = try_lock(root / ".fetch.lock")
    assert held is not None
    with pytest.raises(DataBusyError):
        data_setup.fetch_data(None, catalogue)


def test_the_key_is_never_shown(
    root: Path,
    catalogue: Catalogue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """WP-2.14l AC3: HITRAN refuses with the address, key and all, in its answer; the key is in
    no message, output, log or file, and goes to hitran.org only."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("HITRAN_API_KEY", KEY)
    asked: list[str] = []

    def refuse(url: str) -> io.BytesIO:
        asked.append(url)
        raise urllib.error.HTTPError(url, 403, url, {}, io.BytesIO(url.encode()))  # type: ignore[arg-type]

    monkeypatch.setattr(data_setup, "_builder_installed", lambda: True)
    monkeypatch.setattr(lines, "HitranClient", lambda: hitran.HitranClient(opener=refuse))
    monkeypatch.setattr(data_setup, "HitranClient", lines.HitranClient)
    app = build_app(catalogue=catalogue)
    result = CliRunner().invoke(app, ["data", "get", "gas-table", "--build", "--yes", "--json"])
    assert result.exit_code == 2, result.output
    assert "HTTP 403" in result.stdout
    assert [u.startswith("https://hitran.org/") and KEY in u for u in asked] == [True]
    assert KEY not in result.stdout + result.stderr + caplog.text
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path


def test_the_build_downloads_then_builds_with_progress(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC3: the builder calls the download and the resumable build, with an estimate."""
    calls: list[str] = []

    def download(directory: Path, client: object, report, *, check) -> None:  # type: ignore[no-untyped-def]
        check()
        for name in lines.MOLECULES:
            report(f"{name.name}: 5 lines, 1.0 to 2.0 cm-1")
        calls.append("download")

    def built(directory: Path, *, jobs, report, progress, check) -> None:  # type: ignore[no-untyped-def]
        progress(1, 2, 7.4)
        check()
        calls.append("build")

    monkeypatch.setattr(lines, "download_all", download)
    monkeypatch.setattr(build, "build_table", built)
    seen: list[tuple[float, str]] = []
    data_setup._gas_builder(root, lambda f, t: seen.append((f, t)), lambda: None)
    assert calls == ["download", "build"]
    assert seen[-1] == (pytest.approx(0.65), "building, part 1 of 2, about 7 min left")
    assert [f for f, _ in seen] == sorted(f for f, _ in seen)


def test_get_without_a_name(source: Script, root: Path, catalogue: Catalogue) -> None:
    """WP-2.14l AC1: one list with size, source and terms, one total, one question; a failure
    gives exit code 2 and the rest is fetched."""
    app = build_app(catalogue=catalogue)
    run = CliRunner().invoke
    no = run(app, ["data", "get"], input="n\n")
    assert no.exit_code == 1
    for text in ("the packs", "terms of packs", "example.invalid/page", "total to fetch"):
        assert text in no.stderr
    assert not source.requests
    source.plan["a.bin"] = ["status:500"]
    failed = run(app, ["data", "get"], input="y\n")
    assert failed.exit_code == 2
    assert "packs: failed" in failed.stderr
    assert "go on" in failed.stderr
    done = run(app, ["data", "get", "--yes"])
    assert done.exit_code == 0, done.output
    assert "Installed packs" in done.stdout
    # the table is not here: how to build it is named, the key only where it is built
    assert "--build" in done.stdout
    assert "HITRAN key" not in done.stdout
    nothing = run(app, ["data", "get"])
    assert (nothing.exit_code, "Everything ORSS can fetch is here" in nothing.stdout) == (0, True)


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("status:404", "unreachable"),
        ("cut:10", "interrupted"),
        ("changed", "wrong_content"),
        ("html", "unreachable"),
    ],
)
def test_the_reason_of_a_failure(
    source: Script, root: Path, catalogue: Catalogue, answer: str, reason: str
) -> None:
    """WP-2.14l: a client can tell one failure from another without reading the text."""
    source.plan["a.bin"] = [answer]
    (item,) = data_setup.fetch_data(["packs"], catalogue).items
    assert (item.outcome, item.reason) == ("failed", reason), item.detail


def test_a_full_disk_and_an_unknown_failure(root: Path, catalogue: Catalogue) -> None:
    for error, reason in ((OSError(errno.ENOSPC, "full"), "disk_full"), (OSError("odd"), "other")):

        def fail(*_: object, error: OSError = error) -> None:
            raise error

        done = data_setup.fetch_data(["gas-table"], catalogue, build=True, builder=fail)
        assert done.items[-1].reason == reason


def test_the_record_of_a_run_carries_the_tables_notice() -> None:
    """WP-2.14l: the run's record names the gas table and the notice it carries."""
    table = transparent_table(1e-27)
    plan = SimpleNamespace(atmosphere=SimpleNamespace(backend=SimpleNamespace(gas_table=table)))
    assert _gas_record(plan) == {  # type: ignore[arg-type]
        "gas_table": {"sha256": table.content_sha256, "source_terms": "none; invented"}
    }
    bare = SimpleNamespace(atmosphere=SimpleNamespace(backend=SimpleNamespace()))
    assert _gas_record(bare) == {}  # type: ignore[arg-type]


def test_an_interrupted_download_of_lines_stops_at_once(tmp_path: Path) -> None:
    """WP-2.14l AC3: cancelling is looked at between the line files."""

    def stop() -> None:
        raise DataCancelledError("stop")

    with pytest.raises(DataCancelledError):
        lines.download_all(tmp_path, None, lambda _: None, check=stop)  # type: ignore[arg-type]


def test_get_with_the_shipped_catalogue_offers_data_v1_and_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14n2 AC2: in an empty home ``orss data get`` offers the files of data-v1 alone."""
    for module in (data, find_data):
        monkeypatch.setattr(module, "data_dir", lambda: tmp_path / "user")
        monkeypatch.setattr(module, "included_dir", lambda: tmp_path / "none")
    monkeypatch.setattr(find_data, "_checkout", lambda _: None)
    for name in ("MATERIAL_PACK", "LEAF_PACK", "OPENSPECLIB_DIR", "SOLAR_SPECTRUM", "GAS_TABLE"):
        monkeypatch.delenv(f"ORSS_{name}", raising=False)
    no = CliRunner().invoke(build_app(), ["data", "get"], input="n\n")
    assert no.exit_code == 1
    said = no.stdout + no.stderr
    assert "total to fetch: 21.8 MB" in said
    assert "HITRAN key" not in said
    assert "openspeclib" not in said
    assert [line.split(":")[0] for line in no.stderr.splitlines() if not line.startswith(" ")][
        :3
    ] == ["spectra", "solar", "gas-table"]
    wrong = CliRunner().invoke(build_app(), ["data", "get", "solar", "--build"])
    assert wrong.exit_code == 1
    assert "--build needs" in wrong.stderr


def test_a_damaged_installed_file_is_repaired_and_said_so(
    source: Script, root: Path, catalogue: Catalogue
) -> None:
    """WP-2.14l AC1: getting everything compares checksums, by name or not."""
    assert data_setup.fetch_data(["packs"], catalogue).ok
    for names in (None, ["packs"]):
        (root / "packs" / "a.bin").write_bytes(bytes(len(CONTENT["a.bin"])))
        assert [s.name for s in data_setup.plan_setup(names, catalogue)] == ["packs"]
        assert _outcomes(data_setup.fetch_data(names, catalogue)) == {"packs": "fetched"}
        assert (root / "packs" / "a.bin").read_bytes() == CONTENT["a.bin"]


def test_a_damaged_ozone_file_is_found_before_the_build(root: Path, catalogue: Catalogue) -> None:
    """WP-2.14l AC3."""
    assert data_setup.fetch_data(["ozone"], catalogue).ok
    (root / "ozone" / "o3.dat").write_bytes(bytes(len(OZONE)))
    seen: list[bytes] = []

    def builder(directory: Path, *rest: object) -> None:
        seen.append((root / "ozone" / "o3.dat").read_bytes())
        _write_table(directory)

    assert data_setup.fetch_data(["gas-table"], catalogue, build=True, builder=builder).ok
    assert seen == [OZONE]


def test_what_a_build_left_can_be_removed(root: Path, catalogue: Catalogue) -> None:
    """WP-2.14l AC3: the table and the lines the manifest lists; anything else is kept."""
    folder = root / "hitran"
    _write_table(folder)
    for name, text in (("H2O.data", "lines"), ("mine.txt", "mine")):
        (folder / name).write_text(text)
    (folder / "H2O.header").write_text("{}")
    (folder / "build").mkdir()
    listed = {"H2O.data": {"sha256": hashlib.sha256(b"lines").hexdigest()}}
    (folder / "manifest.json").write_text(json.dumps({"files": listed}))
    app = build_app(catalogue=catalogue)
    done = CliRunner().invoke(app, ["data", "remove", "gas-table", "--yes"])
    assert done.exit_code == 0, done.output
    assert [p.name for p in folder.iterdir()] == ["mine.txt"]


def test_a_table_of_no_bytes_is_not_a_crash(root: Path, catalogue: Catalogue) -> None:
    """WP-2.14l AC4: a cut-off copy is listed as it is, with no notice."""
    (root / "hitran").mkdir(parents=True)
    (root / "hitran" / TABLE).write_bytes(b"")
    (status,) = [s for s in data.list_data(catalogue) if s.name == "gas-table"]
    assert status.notice == ""
    assert CliRunner().invoke(build_app(catalogue=catalogue), ["data", "list"]).exit_code == 0


def test_a_folder_in_the_way_of_the_change_mark_fails_nothing(
    root: Path, catalogue: Catalogue
) -> None:
    """WP-2.14l AC4."""
    (root / ".changed").mkdir(parents=True)
    assert data_setup.fetch_data(["packs"], catalogue).ok


def test_cancel_is_seen_while_the_server_has_not_answered(
    source: Script, root: Path, catalogue: Catalogue
) -> None:
    """WP-2.14l AC4."""
    source.plan["a.bin"] = ["slow:20"]
    began = time.monotonic()
    with pytest.raises(DataCancelledError):
        data_setup.fetch_data(["packs"], catalogue, cancelled=lambda: time.monotonic() > began + 1)
    assert time.monotonic() - began < 10


def test_a_job_keeps_the_code_of_a_data_error_and_gives_no_path(root: Path) -> None:
    """WP-2.14l AC4."""
    assert _failure(DataBusyError("busy")).code == "data_busy"
    said = data_jobs._without_paths(f"cannot write {root / 'x'} or {Path.home() / 'y'}")
    assert str(root) not in said
    assert str(Path.home()) not in said


def test_a_key_file_is_read_with_a_mark_and_never_waited_on(tmp_path: Path) -> None:
    """WP-2.14l AC3."""
    path = tmp_path / "key"
    path.write_bytes(b"\xef\xbb\xbf" + KEY.encode() + b"\n")
    path.chmod(0o600)
    assert hitran.read_api_key({}, path) == KEY
    path.write_text("short")
    with pytest.raises(GasBuildError, match=r"key in .*key") as caught:
        hitran.read_api_key({}, path)
    assert "short" not in str(caught.value)
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "pipe", 0o600)
        with pytest.raises(GasBuildError, match="not a plain file"):
            hitran.read_api_key({}, tmp_path / "pipe")


def test_switched_off_missing_and_rejected_are_told_apart(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC5: the sentences name no variable or command; the command line adds them."""
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", "")
    said = {kind: (state, text) for kind, state, text in datasets.input_gaps()}
    assert (said["sun"][0], said["gas"][0]) == ("off", "missing")
    (root / "hitran").mkdir(parents=True)
    (root / "hitran" / TABLE).write_bytes(b"junk")
    states = {kind: state for kind, state, _ in datasets.input_gaps()}
    assert states["gas"] == "rejected"
    for text in datasets.input_warnings():
        assert "ORSS_" not in text
        assert "orss " not in text
