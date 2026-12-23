"""WP-2.14n1: the script that makes the folder of release data-v1. Made-up data; no network."""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from orss.atmosphere.gas import GasTable, load_gas_table, save_gas_table
from orss.materials import MaterialPack
from orss.services.data_files import GAS_FILE, SUN_FILE, notice_name, notice_of

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent / "materials"))
from partskit import pack_of  # noqa: E402


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "orss_data_release", _ROOT / "scripts/build_data_release.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


release = _load()


@pytest.fixture
def made_up(tmp_path: Path) -> dict[str, object]:
    source = tmp_path / "source"
    source.mkdir()
    values = np.random.default_rng(5).uniform(1e-30, 1e-22, (4, 4, 3))
    table = GasTable(
        cell_edges_nm=[500.0, 501.0],
        point_cell=[0, 0, 0],
        wavelength_nm=[500.2, 500.5, 500.8],
        weight=[0.25, 0.5, 0.25],
        pressure_hpa=[1.0, 10.0, 100.0, 1000.0],
        temperature_k=[200.0, 230.0, 260.0, 290.0],
        water_mole_fraction=[0.0],
        cross_section_cm2={"O2": values},
        wavelength_medium="vacuum",
        provenance="made up",
        source_terms="made up terms",
    )
    save_gas_table(table, source / GAS_FILE)
    (source / SUN_FILE).write_bytes(b"a made-up sun")
    return {
        "gas_table": source / GAS_FILE,
        "sun": source / SUN_FILE,
        "packs": {
            "spectra.parquet": pack_of(source, "usgs_splib07"),
            "spectra_slum.parquet": pack_of(source, "slum"),
            "spectra_ecostress.parquet": pack_of(source, "ecostress"),
        },
        "leaves": pack_of(source, "usgs_splib07", licence="LicenseRef-EcoSIS-CC-BY"),
    }


def _bytes(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def _sum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files if name != "metadata"}


def test_the_same_input_gives_the_same_bytes(made_up: dict[str, object], tmp_path: Path) -> None:
    release.build(tmp_path / "one", **made_up)
    release.build(tmp_path / "two", **made_up)
    assert _bytes(tmp_path / "one") == _bytes(tmp_path / "two")


def test_the_table_gets_the_notice_and_keeps_its_arrays(
    made_up: dict[str, object], tmp_path: Path
) -> None:
    release.build(tmp_path / "out", **made_up)
    table = load_gas_table(tmp_path / "out" / GAS_FILE)
    assert table.source_terms == notice_of(GAS_FILE)
    assert (tmp_path / "out" / "gas_table.NOTICE.txt").read_text("utf-8") == table.source_terms
    before, after = _raw(made_up["gas_table"]), _raw(tmp_path / "out" / GAS_FILE)  # type: ignore[arg-type]
    assert before.keys() == after.keys()
    for name, array in before.items():
        assert (array.dtype, array.shape, array.tobytes()) == (
            after[name].dtype,
            after[name].shape,
            after[name].tobytes(),
        )


def test_the_folder_holds_each_file_with_its_notice_and_sum(
    made_up: dict[str, object], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    release.build(out, **made_up)
    assert (out / SUN_FILE).read_bytes() == b"a made-up sun"
    data = [GAS_FILE, SUN_FILE, "spectra.parquet", "spectra_slum.parquet",
            "spectra_ecostress.parquet", "leaves.parquet"]  # fmt: skip
    assert {p.name for p in out.iterdir()} == {
        "SHA256SUMS",
        *data,
        *(notice_name(n) for n in data),
    }
    sums = dict(
        line.split("  ")[::-1] for line in (out / "SHA256SUMS").read_text("utf-8").splitlines()
    )
    assert sums == {p.name: _sum(p) for p in out.iterdir() if p.name != "SHA256SUMS"}
    assert release.check(out) == []
    assert MaterialPack.load(out / "spectra_slum.parquet").ids == ("slum:s0", "slum:s1")


def test_a_file_without_a_notice_is_a_problem(made_up: dict[str, object], tmp_path: Path) -> None:
    out = tmp_path / "out"
    release.build(out, **made_up)
    (out / "spectra_slum.NOTICE.txt").unlink()
    assert "spectra_slum.parquet has no notice" in release.check(out)
    (out / "extra.bin").write_bytes(b"x")
    assert "extra.bin has no notice" in release.check(out)


def test_a_licence_no_notice_names_is_a_problem(made_up: dict[str, object], tmp_path: Path) -> None:
    packs = dict(made_up["packs"])  # type: ignore[call-overload]
    packs["spectra_slum.parquet"] = pack_of(tmp_path, "slum", licence="CC-BY-4.0")
    release.build(tmp_path / "out", **{**made_up, "packs": packs})
    problems = release.check(tmp_path / "out")
    assert len(problems) == 2  # both spectra
    assert "slum:s0 is under CC-BY-4.0, which spectra_slum.NOTICE.txt does not name" in problems[0]


def test_each_part_can_be_left_out(made_up: dict[str, object], tmp_path: Path) -> None:
    packs = dict(made_up["packs"])  # type: ignore[call-overload]
    del packs["spectra_ecostress.parquet"]
    release.build(tmp_path / "out", **{**made_up, "packs": packs})
    assert not any("ecostress" in p.name for p in (tmp_path / "out").iterdir())
    assert release.check(tmp_path / "out") == []


def test_a_folder_that_holds_something_is_not_written_into(
    made_up: dict[str, object], tmp_path: Path
) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "mine.txt").write_text("keep", "utf-8")
    with pytest.raises(SystemExit, match="not empty"):
        release.build(tmp_path / "out", **made_up)
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["mine.txt"]


def test_another_table_is_not_given_the_notice_of_data_v1(
    made_up: dict[str, object], tmp_path: Path
) -> None:
    data = tmp_path / "data"
    (data / "hitran").mkdir(parents=True)
    (data / "solar").mkdir()
    (data / "hitran" / GAS_FILE).write_bytes(made_up["gas_table"].read_bytes())  # type: ignore[attr-defined]
    with pytest.raises(SystemExit, match="not the table the notice of data-v1 describes"):
        release.main(["--data", str(data), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.mark.external
@pytest.mark.slow
def test_the_release_from_the_real_data(tmp_path: Path) -> None:
    data = Path(os.environ.get("ORSS_DATA_DIR_FOR_RELEASE", _ROOT / "data"))
    if not (data / "hitran" / GAS_FILE).is_file():
        pytest.skip("set ORSS_DATA_DIR_FOR_RELEASE to a folder with hitran/, solar/, openspeclib/")
    from orss.materials import load_pack_folder, starter_pack, starter_transmittance_pack

    for name in ("one", "two"):
        assert release.main(["--data", str(data), "--out", str(tmp_path / name)]) == 0
    assert _bytes(tmp_path / "one") == _bytes(tmp_path / "two")
    out, openspeclib = tmp_path / "one", data / "openspeclib" / "v0.3.0"

    before, after = _raw(data / "hitran" / GAS_FILE), _raw(out / GAS_FILE)
    assert before.keys() == after.keys()
    for name, array in before.items():
        assert array.dtype == after[name].dtype
        assert array.tobytes() == after[name].tobytes()
    table = load_gas_table(out / GAS_FILE)
    # what the notice says of the table
    assert (table.n_points, table.pressure_hpa.size, table.temperature_k.size) == (9635, 13, 6)
    assert (table.cell_edges_nm[0], table.cell_edges_nm[-1]) == (399.5, 2529.5)

    assert (out / SUN_FILE).read_bytes() == (data / "solar" / SUN_FILE).read_bytes()
    merged = load_pack_folder(out)
    assert merged == starter_pack(openspeclib)
    assert merged.content_sha256 == starter_pack(openspeclib).content_sha256
    assert MaterialPack.load(out / "leaves.parquet") == starter_transmittance_pack(openspeclib)
    # the numbers of spectra that the notices state
    counts = {p.name: len(MaterialPack.load(p)) for p in sorted(out.glob("*.parquet"))}
    assert counts == {
        "leaves.parquet": 39,
        "spectra.parquet": 119,
        "spectra_ecostress.parquet": 53,
        "spectra_slum.parquet": 43,
    }
