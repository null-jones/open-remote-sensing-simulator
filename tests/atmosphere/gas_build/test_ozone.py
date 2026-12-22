"""The ozone reader and its path through the build, on synthetic files in the documented
layout, and on the measured file where it is (it is not in the repository)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import constants

from orss.atmosphere.gas import layer_columns, load_gas_table, standard_profile
from orss.atmosphere.gas_build import build, engine, ozone, reduce
from orss.errors import GasBuildError


def write_ozone(path: Path, wavelengths, at_293_to_193, header: int = 45) -> None:
    lines = ["synthetic ozone", f"NUMBER OF HEADER LINES: {header}"]
    lines += ["filler"] * (header - 2)
    for wavelength, row in zip(wavelengths, at_293_to_193, strict=True):
        lines.append(" ".join(f"{v:.6E}" for v in (wavelength, *row)))
    path.write_text("\n".join(lines) + "\n")


def linear_rows(wavelengths) -> np.ndarray:
    """1e-21 cm2 at 293 K falling by 1e-23 per kelvin downwards, times (wavelength / 600)."""
    temperatures = np.arange(293.0, 192.0, -10.0)
    return np.array(
        [(1e-21 - 1e-23 * (293 - temperatures)) * w / 600 for w in wavelengths]
    )  # fmt: skip


def test_the_columns_run_from_293_k_down_and_are_reordered(tmp_path: Path) -> None:
    wavelengths = [599.0, 600.0, 601.0]
    write_ozone(tmp_path / ozone.O3_FILE, wavelengths, linear_rows(wavelengths))
    data = ozone.read_ozone(tmp_path / ozone.O3_FILE)
    assert data.temperature_k[[0, -1]].tolist() == [193.0, 293.0]
    assert data.cross_section_cm2[[0, -1], 1] == pytest.approx([0.0, 1e-21], abs=1e-27)


def test_cross_sections_interpolate_and_vanish_outside_the_measurement(tmp_path: Path) -> None:
    wavelengths = np.arange(500.0, 700.001, 0.5)
    write_ozone(tmp_path / "o3", wavelengths, linear_rows(wavelengths) + 1e-22)
    data = ozone.read_ozone(tmp_path / "o3")
    nu = 1e7 / np.array([800.0, 650.0, 400.0])
    got = ozone.ozone_cross_section(data, nu, np.array([248.0, 150.0, 340.0]))

    def expected(t: float) -> float:
        # Linear in wavelength, so the mean of the samples around 650 nm is the value there.
        return (1e-21 - 1e-23 * (293 - t)) * 650 / 600 + 1e-22

    # The file holds 7 digits. Outside 193 to 293 K the end values are held.
    assert got[:, 1] == pytest.approx(
        [expected(248), expected(193), expected(293)], rel=1e-5, abs=0
    )
    assert not got[:, [0, 2]].any()


def test_noise_is_averaged_before_it_is_cut(tmp_path: Path) -> None:
    """Around 900 nm samples alternating +3 and -1 have the mean 1, where clipping each would
    give 1.5; a negative mean is zero; from 1025 nm ozone is zero whatever the file says."""
    wavelengths = np.round(np.arange(899.0, 1040.001, 0.01), 2)
    value = np.where(np.arange(wavelengths.size) % 2 == 0, 3e-24, -1e-24)
    value[(wavelengths > 950) & (wavelengths < 970)] = -1e-25
    rows = np.repeat(value[:, np.newaxis], 11, axis=1)
    write_ozone(tmp_path / "o3", wavelengths, rows)
    data = ozone.read_ozone(tmp_path / "o3")
    assert data.cross_section_cm2.min() < 0
    nu = 1e7 / np.array([900.0, 960.0, 1024.0, 1030.0])
    got = ozone.ozone_cross_section(data, nu, np.array([253.0]))[0]
    # 101 alternating samples: the mean is 1e-24 to within 2e-24 / 101.
    assert got[[0, 2]] == pytest.approx([1e-24, 1e-24], abs=2.1e-26)
    assert got[[1, 3]].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("no header here\n1 2\n", "header lines"),
        ("NUMBER OF HEADER LINES: 1\n500 1 2\n501 1 2\n", "cross-sections per row"),
        ("NUMBER OF HEADER LINES: 1\nx y\n", "cannot read"),
    ],
)
def test_other_files_are_refused(tmp_path: Path, content: str, message: str) -> None:
    (tmp_path / "o3").write_text(content)
    with pytest.raises(GasBuildError, match=message):
        ozone.read_ozone(tmp_path / "o3")


class _Ozone:
    """The real engine's ozone path; nothing else absorbs."""

    water_line_wings = "cut_25cm"

    def __init__(self, directory: Path) -> None:
        self.real = engine.SasktranEngine(directory)

    def cross_sections(self, gas, wavenumber_cm1, pressure_hpa, temperature_k, water):
        if gas == "O3":
            return self.real.cross_sections(gas, wavenumber_cm1, pressure_hpa, temperature_k, water)
        return np.zeros((pressure_hpa.size, wavenumber_cm1.size))


def test_the_build_includes_ozone_when_the_file_is_there(tmp_path: Path) -> None:
    lines = tmp_path / "hitran"
    lines.mkdir()
    ozone.ozone_path(lines).parent.mkdir()
    wavelengths = np.arange(590.0, 611.0, 0.5)
    write_ozone(ozone.ozone_path(lines), wavelengths, linear_rows(wavelengths))
    default = reduce.Grid.default()
    grid = reduce.Grid(
        cell_edges_nm=np.array([599.5, 600.5]),
        step_cm1=1.0,
        pressure_hpa=default.pressure_hpa,
        temperature_k=default.temperature_k,
        water_mole_fraction=default.water_mole_fraction,
    )
    build.build_table(
        lines, grid=grid, jobs=1, gases=("H2O",), make_engine=_Ozone, report=lambda _: None
    )
    table = load_gas_table(lines / build.TABLE_NAME)
    assert set(table.cross_section_cm2) == {"H2O", "O3"}
    assert not any(item.startswith("O3") for item in table.absent)
    assert "CC BY 4.0" in table.source_terms
    assert "10.5281/zenodo.5793207" in table.provenance


MEASURED = Path(__file__).parents[3] / "data" / "ozone" / ozone.O3_FILE
measured = pytest.mark.skipif(not MEASURED.is_file(), reason="the ozone file is not here")


@pytest.mark.external
@measured
@pytest.mark.parametrize(
    ("wavelength_nm", "cm2"),
    [(543.52, 3.075e-21), (594.10, 4.569e-21), (604.13, 5.125e-21), (611.97, 4.633e-21),
     (632.82, 3.383e-21)],
)  # fmt: skip
def test_the_chappuis_band_matches_laser_measurements(wavelength_nm: float, cm2: float) -> None:
    """Anderson and Mauersberger 1992, Geophys. Res. Lett. 19, 933, doi:10.1029/92GL00780,
    He-Ne laser wavelengths at 298 K (values as tabulated in the MPI-Mainz UV/VIS Spectral
    Atlas). Another instrument and method than the file's; 3 % is the file's stated systematic
    uncertainty."""
    data = ozone.read_ozone(MEASURED)
    got = ozone.ozone_cross_section(data, np.array([1e7 / wavelength_nm]), np.array([298.0]))
    assert got[0, 0] == pytest.approx(cm2, rel=0.03, abs=0)


@pytest.mark.external
@measured
def test_300_dobson_units_give_the_optical_depth_worked_by_hand() -> None:
    """One Dobson unit is 1e-5 m of pure ozone at 273.15 K and 101325 Pa, so its column is
    p/(kT) * 1e-5 = 2.687e20 molecules per m2 (2.687e16 per cm2), and 300 DU are 8.06e18 per
    cm2. The Chappuis maximum near 603 nm is 5.15e-21 cm2 (5.11e-21 at 293 K rising to
    5.17e-21 at 193 K in the file; 5.16e-21 from lasers), so the vertical optical depth is
    8.06e18 * 5.15e-21 = 0.0415."""
    per_du = constants.atm / (constants.k * 273.15) * 1e-5 / 1e4
    assert per_du == pytest.approx(2.687e16, rel=1e-3, abs=0)
    profile = standard_profile(ozone_du=300.0)
    columns = layer_columns(profile)
    assert columns.gas_per_cm2["O3"].sum() == pytest.approx(300 * per_du, rel=1e-3, abs=0)
    data = ozone.read_ozone(MEASURED)
    sigma = ozone.ozone_cross_section(data, np.array([1e7 / 603.0]), columns.temperature_k["O3"])
    depth = float((sigma[:, 0] * columns.gas_per_cm2["O3"]).sum())
    # 1 %: the cross-section's temperature and 1 nm averaging around the quoted 5.15e-21.
    assert depth == pytest.approx(0.0415, rel=0.01, abs=0)
