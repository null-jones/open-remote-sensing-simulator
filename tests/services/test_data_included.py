"""WP-2.14n2: the data release data-v1 in the catalogue, what comes with the application, and
which of several copies is used. Made-up files; no network."""

import hashlib
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import pytest
from tests.services.run.test_gas_hook import transparent_table

from orss.atmosphere.gas import save_gas_table
from orss.materials import parts
from orss.services import data, data_files
from orss.services import find_data as finding
from orss.services.data import list_data, load_catalogue
from orss.services.data_setup import data_overview
from orss.services.find_data import find_data

PACKS = (*data_files.SPECTRA_FOUND, *data_files.LEAVES_FOUND)
NEEDED = ("spectra", "solar", "gas-table")


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """An installed ORSS: its package file, the user's data folder and the included data."""
    user, included = tmp_path / "user", tmp_path / "app-data"
    package = tmp_path / "lib" / "site-packages" / "orss" / "__init__.py"
    package.parent.mkdir(parents=True)
    package.touch()
    for module in (finding, data):
        monkeypatch.setattr(module, "data_dir", lambda: user)
        monkeypatch.setattr(module, "included_dir", lambda: included)
    for name in ("MATERIAL_PACK", "LEAF_PACK", "OPENSPECLIB_DIR", "SOLAR_SPECTRUM", "GAS_TABLE"):
        monkeypatch.delenv(f"ORSS_{name}", raising=False)
    monkeypatch.setattr(finding, "_checkout", lambda _: None)
    return package, user, included


def _put(base: Path, *relative: str) -> None:
    for name in relative:
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(b"made up")


def _table(path: Path, **changes: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = replace(transparent_table(1e-27), water_line_wings="cut_25cm")
    save_gas_table(replace(table, **changes), path)  # type: ignore[arg-type]
    return path


def test_the_catalogue_pins_the_files_of_data_v1_with_their_notices() -> None:
    """WP-2.14n2 AC2: the sets that are needed are data-v1, each file with its notice, from the
    release; the notices are those the package holds."""
    catalogue = load_catalogue()
    sets = {name: catalogue.get(name) for name in NEEDED}
    address = "https://github.com/null-jones/open-remote-sensing-simulator/releases/download/"
    listed: list[str] = []
    for name in NEEDED:
        entry = sets[name]
        assert entry.folder.startswith(f"{data_files.DATA_VERSION}/")
        assert not getattr(entry, "optional", False)
        for file in entry.files:
            assert file.url == f"{address}{data_files.DATA_VERSION}/{file.file}"
            listed.append(file.file)
    expected = {*PACKS, data_files.SUN_FILE, data_files.GAS_FILE}
    notices = {data_files.notice_name(name) for name in expected}
    assert sorted(listed) == sorted(expected | notices)
    for name in NEEDED:
        for file in sets[name].files:
            if file.file.endswith(".NOTICE.txt"):
                text = (files("orss.services") / "notices" / file.file).read_bytes()
                assert (len(text), hashlib.sha256(text).hexdigest()) == (file.bytes, file.sha256)
    (sun,) = [f for f in sets["solar"].files if f.file == data_files.SUN_FILE]
    assert sun.sha256 == data_files.SUN_SHA256
    assert sun.fallback[0].startswith("https://lasp.colorado.edu/")
    assert tuple(parts.SPECTRA_FILES) == data_files.SPECTRA_FOUND
    assert data_files.LEAVES_FOUND == (parts.LEAVES_FILE,)


def test_only_data_v1_is_needed(places: tuple[Path, Path, Path]) -> None:
    """WP-2.14n2 AC2: with nothing there, "everything missing" is data-v1; not all of
    OpenSpecLib, the ozone file or a table of one's own."""
    assert [s.name for s in list_data() if s.needed] == list(NEEDED)


def test_what_came_with_the_application_is_included_and_used(
    places: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14n2 AC2: the four places; the included files need nothing fetched."""
    package, _, included = places
    monkeypatch.setattr(data, "gas_table_rejected", lambda _: False)  # the stub is no table
    for entry in map(load_catalogue().get, NEEDED):
        for file in entry.files:
            path = included / entry.folder / file.file
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.truncate(file.bytes)  # sparse: the size is what is looked at
    found = find_data({}, package, load=False)
    assert found is not None
    version = included / data_files.DATA_VERSION
    assert found.pack is not None
    assert found.leaves is not None
    assert found.pack.path == version / "packs"
    assert found.leaves.path == version / "packs" / "leaves.parquet"
    assert found.sun.path in (version / "solar" / data_files.SUN_FILE, None)  # None: no h5py
    assert found.gas.path == version / "hitran" / data_files.GAS_FILE
    assert found.pack.note == "included with the application"
    (openspeclib,) = [s for s in list_data() if s.name == "openspeclib"]
    assert (openspeclib.state, openspeclib.in_use) == ("missing", None)
    assert [s.name for s in list_data() if s.needed] == []


def test_a_taken_out_file_makes_the_set_needed_again(places: tuple[Path, Path, Path]) -> None:
    """WP-2.14n2 (design AC4): with one spectra file deleted the rest is used, and the set can
    be fetched again."""
    package, _, included = places
    _put(included, *(f"{data_files.DATA_VERSION}/packs/{name}" for name in PACKS[1:]))
    found = find_data({}, package, load=False)
    assert found is not None
    assert found.pack is not None
    assert found.pack.path == included / data_files.DATA_VERSION / "packs"
    status = {s.name: s for s in list_data()}
    assert status["spectra"].needed


def test_the_users_file_wins_then_the_fetched_then_the_included(
    places: tuple[Path, Path, Path],
) -> None:
    """WP-2.14n2 AC5: an earlier release's fetched files do not hide what comes with ORSS."""
    package, user, included = places
    name = data_files.GAS_FILE

    def used() -> tuple[Path | None, Path | None]:
        found = find_data({}, package, load=False)
        assert found is not None
        assert found.pack is not None
        return found.gas.path, found.pack.path

    own_release = f"{data_files.DATA_VERSION}"
    _put(included, f"{own_release}/hitran/{name}", f"{own_release}/packs/spectra.parquet")
    # what an ORSS with another data release fetched is not looked at
    _put(user, f"data-v0/hitran/{name}", "data-v0/packs/spectra.parquet")
    assert used() == (included / own_release / "hitran" / name, included / own_release / "packs")
    _put(user, f"{own_release}/hitran/{name}", f"{own_release}/packs/spectra.parquet")
    assert used() == (user / own_release / "hitran" / name, user / own_release / "packs")
    _put(user, f"hitran/{name}", "packs/reflectance.parquet")
    assert used() == (user / "hitran" / name, user / "packs" / "reflectance.parquet")


def test_a_gas_table_that_cannot_be_used_is_passed_over(
    places: tuple[Path, Path, Path],
) -> None:
    """WP-2.14n2 AC5: an old table in the data folder does not leave runs without gas."""
    package, user, included = places
    old = _table(user / "hitran" / data_files.GAS_FILE, water_line_wings="unrecorded")
    found = find_data({}, package)
    assert found is not None
    assert found.gas.path is None
    assert "without ozone" in found.gas.note
    assert {s.name for s in list_data() if s.needed} >= {"gas-table"}
    good = _table(included / data_files.DATA_VERSION / "hitran" / data_files.GAS_FILE)
    found = find_data({}, package)
    assert found is not None
    assert found.gas.path == good
    assert f"{old} is passed over" in found.gas.note
    assert "gas-table" not in {s.name for s in list_data() if s.needed}


def test_needed_never_contains_an_optional_item(
    places: tuple[Path, Path, Path],
) -> None:
    """WP-2.14n2: ``optional`` comes from the catalogue; "needed" and the total size of "get
    everything" leave it out, also where a build would want it."""
    catalogue = load_catalogue()
    listed = list_data()
    assert {s.name for s in listed if s.optional} == {"openspeclib", "ozone"}
    assert not any(s.needed for s in listed if s.optional)
    needed = sum(catalogue.get(name).bytes for name in NEEDED)
    assert data_overview().total_bytes == needed
    # were the table to be built unasked, its ozone file would still not be needed if optional
    built = catalogue.built[0].model_copy(update={"ready": None, "ready_notice": None})
    unready = catalogue.model_copy(update={"built": [built]})
    assert not any(s.needed for s in list_data(unready) if s.optional)
