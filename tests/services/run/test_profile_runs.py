"""WP-1.4m: runs that differ only in the atmosphere's profile."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from tests.services.run.conftest import RunWriter, band_list, plate_scene, sensor_document
from tests.services.test_profiles import SIGMA_CM2, water_table

from orss.atmosphere.gas import save_gas_table
from orss.io import read_zarr
from orss.services.geometry import check_run_file, render_check
from orss.services.run import plan as plan_module
from orss.services.run import run_file
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle


@pytest.fixture(autouse=True)
def _gas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "gas.npz"
    save_gas_table(water_table(), path)
    monkeypatch.setenv("ORSS_GAS_TABLE", str(path))
    monkeypatch.setenv("ORSS_TABLE_CACHE", "off")
    monkeypatch.setenv("ORSS_ATMOSPHERE_WORKERS", "1")


def run_of(write_run: RunWriter, profile: str, name: str) -> Path:
    path = write_run(
        plate_scene(),
        {
            **sensor_document(pixels=4, gsd_m=10.0, altitude_m=786_000.0),
            "bands": band_list([(880.0, 10.0), (940.0, 10.0)]),
        },
        atmosphere="midlatitude_winter_clear",
        name=name,
        samples_per_pixel=4,
    )
    air = {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {"type": "standard_profile", "profile": profile, "aod_550nm": 0.0},
    }
    (path.parent / "atmosphere.yaml").write_text(yaml.safe_dump(air))
    document = yaml.safe_load(path.read_text())
    document["atmosphere"] = {"path": "atmosphere.yaml"}
    path.write_text(yaml.safe_dump(document))
    return path


def test_wp14m_ac1_two_runs_differ_in_the_940_nm_band_only(
    write_run: RunWriter, tmp_path: Path
) -> None:
    cubes, lines = [], []
    for profile in ("midlatitude_winter", "tropical"):
        path = run_of(write_run, profile, profile)
        report = run_file(path, tmp_path / f"out-{profile}")
        product = read_zarr(tmp_path / f"out-{profile}" / report.product)
        cubes.append(np.asarray(product["radiance"].read_block(slice(None), slice(None))))
        lines.append(product.provenance.to_dict()["extra"]["assembly"]["gas_absorption"])
    winter, tropical = cubes
    mean = [c.reshape(-1, 2).mean(axis=0) for c in cubes]
    assert tropical[..., 0] == pytest.approx(winter[..., 0], rel=1e-3, abs=0)
    # sun at 40 degrees, nadir view; a band of 10 nm FWHM inside the 20 nm absorbing region
    # sees most, not all, of the monochromatic ratio
    molecules = (4.11 - 0.85) * 6.02214076e23 / 18.01528
    monochromatic = math.exp(-SIGMA_CM2 * molecules * (1 / math.cos(math.radians(40.0)) + 1))
    ratio = mean[1][1] / mean[0][1]
    assert monochromatic - 0.01 < ratio < 1 - 0.8 * (1 - monochromatic)
    assert "water vapour 0.85 cm (of the profile)" in lines[0]
    assert "water vapour 4.11 cm (of the profile)" in lines[1]


def test_wp14m_ac4_check_says_what_the_profile_does(write_run: RunWriter) -> None:
    text = render_check(check_run_file(run_of(write_run, "tropical", "checked")))
    assert "air: profile tropical" in text
    assert "water vapour 4.11 cm (of the profile)" in text


def test_wp14m_ac5_the_input_hash_is_new_for_the_profiles_that_changed(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    def old_hash(path: Path) -> str:
        """The hash as it was taken before this work: without the mark for the profile."""
        with monkeypatch.context() as patched:
            patched.setattr(plan_module, "StandardProfileAtmosphere", type("Never", (), {}))
            return plan_run(load_run_bundle(path), path.parent).input_hash

    standard = run_of(write_run, "us_standard_1976", "standard")
    tropical = run_of(write_run, "tropical", "tropical")
    for path, same in ((standard, True), (tropical, False)):
        current = plan_run(load_run_bundle(path), path.parent).input_hash
        assert (current == old_hash(path)) is same


@pytest.mark.parametrize(
    ("profile", "model", "gas", "same"),
    [
        ("us_standard_1976", {}, True, True),
        ("us_standard_1976", {"surface_elevation_m": 2000.0}, True, False),
        (
            "us_standard_1976",
            {"surface_elevation_m": 2000.0, "water_vapour_cm": 1.0, "ozone_du": 300.0},
            True,
            True,
        ),
        ("us_standard_1976", {"surface_elevation_m": 2000.0}, False, True),
        ("tropical", {}, False, False),
        ("tropical", {"surface_pressure_hpa": 900.0}, False, True),
    ],
)
def test_wp14n_the_input_hash_is_new_only_where_the_image_is(
    write_run: RunWriter,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    model: dict[str, float],
    gas: bool,
    same: bool,
) -> None:
    if not gas:
        monkeypatch.delenv("ORSS_GAS_TABLE")
    path = run_of(write_run, profile, "hashed")
    air = yaml.safe_load((path.parent / "atmosphere.yaml").read_text())
    air["model"].update(model)
    (path.parent / "atmosphere.yaml").write_text(yaml.safe_dump(air))
    current = plan_run(load_run_bundle(path), path.parent).input_hash
    with monkeypatch.context() as patched:
        patched.setattr(plan_module, "StandardProfileAtmosphere", type("Never", (), {}))
        before = plan_run(load_run_bundle(path), path.parent).input_hash
    assert (current == before) is same
