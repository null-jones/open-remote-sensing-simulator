"""The ozone reader and its path through the build, on a synthetic file in the documented
layout (the measured file is not in the repository)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orss.atmosphere.gas import load_gas_table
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
    wavelengths = [500.0, 700.0]
    write_ozone(tmp_path / ozone.O3_FILE, wavelengths, linear_rows(wavelengths) + 1e-22)
    built = engine.SasktranEngine(tmp_path)
    nu = 1e7 / np.array([800.0, 650.0, 400.0])
    temperature = np.array([248.0, 150.0, 340.0])
    got = built.cross_sections("O3", nu, np.ones(3), temperature, np.zeros(3))

    def expected(t: float) -> float:
        return (1e-21 - 1e-23 * (293 - t)) * 650 / 600 + 1e-22

    # 1e-27 cm2: the file holds 7 digits. Outside 193 to 293 K the end values are held.
    assert got[:, 1] == pytest.approx(
        [expected(248), expected(193), expected(293)], rel=1e-5, abs=0
    )
    assert not got[:, [0, 2]].any()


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
    wavelengths = np.arange(590.0, 611.0, 0.5)
    write_ozone(tmp_path / ozone.O3_FILE, wavelengths, linear_rows(wavelengths))
    default = reduce.Grid.default()
    grid = reduce.Grid(
        cell_edges_nm=np.array([599.5, 600.5]),
        step_cm1=1.0,
        pressure_hpa=default.pressure_hpa,
        temperature_k=default.temperature_k,
        water_mole_fraction=default.water_mole_fraction,
    )
    build.build_table(
        tmp_path, grid=grid, jobs=1, gases=("H2O",), make_engine=_Ozone, report=lambda _: None
    )
    table = load_gas_table(tmp_path / build.TABLE_NAME)
    assert set(table.cross_section_cm2) == {"H2O", "O3"}
    assert not any(item.startswith("O3") for item in table.absent)
    assert "CC BY 4.0" in table.source_terms
