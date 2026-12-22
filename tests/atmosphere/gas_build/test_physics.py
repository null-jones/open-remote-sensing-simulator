"""Line wings, collision-induced absorption and the unit conversion, against closed forms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orss.atmosphere.gas_build import cia, engine
from orss.errors import GasBuildError

C2 = 1.4387768775  # cm K, CODATA 2018 second radiation constant
K_B = 1.380649e-23


def write_lines(path: Path, records, *rows: str) -> engine.LineList:
    path.write_text("\n".join(rows) + "\n")
    return engine.read_lines(path)


def test_the_pedestal_is_the_lorentz_value_at_25_cm1(tmp_path: Path, records) -> None:
    lines = write_lines(
        tmp_path / "H2O.data",
        records,
        records.par_line(1, "1", 5000.0, 1e-22, gamma_air=0.1, gamma_self=0.5),
    )
    nu = np.array([4974.0, 4975.5, 5000.0, 5024.5, 5026.0])
    got = engine.pedestal(lines, {1: 1.0}, nu, 1013.25, 296.0, 0.1)
    gamma = 0.1 * 0.9 + 0.5 * 0.1
    value = 1e-22 * gamma / (np.pi * (625 + gamma**2))
    # Exact arithmetic of a few operations; the running sum adds rounding near 1e-16 of value.
    assert got == pytest.approx([0, value, value, value, 0], rel=1e-12, abs=1e-40)


def test_the_pedestal_follows_temperature(tmp_path: Path, records) -> None:
    lines = write_lines(
        tmp_path / "H2O.data",
        records,
        records.par_line(1, "A", 5000.0, 1e-22, gamma_air=0.1, energy=500.0, n_air=0.5),
    )
    assert lines.isotopologue.tolist() == [11]
    t = 250.0
    got = engine.pedestal(lines, {11: 1.2}, np.array([5000.0]), 506.625, t, 0.0)
    strength = 1e-22 * 1.2 * np.exp(-C2 * 500 * (1 / t - 1 / 296))
    strength *= (1 - np.exp(-C2 * 5000 / t)) / (1 - np.exp(-C2 * 5000 / 296))
    gamma = 0.1 * 0.5 * (296 / t) ** 0.5
    assert got[0] == pytest.approx(strength * gamma / (np.pi * (625 + gamma**2)), rel=1e-12, abs=0)


def test_lines_far_from_the_range_give_no_pedestal(tmp_path: Path, records) -> None:
    lines = write_lines(tmp_path / "a", records, records.par_line(1, "1", 9000.0, 1e-22))
    assert engine.pedestal(lines, {1: 1.0}, np.array([5000.0]), 1000.0, 296.0, 0.0)[0] == 0


@pytest.mark.parametrize("content", ["", "nonsense\n"])
def test_bad_line_files_are_refused(tmp_path: Path, content: str) -> None:
    (tmp_path / "a").write_text(content)
    with pytest.raises(GasBuildError):
        engine.read_lines(tmp_path / "a")


def write_cia(tmp_path: Path, records) -> tuple[Path, Path]:
    band = [(7000.0, 2e-45), (8000.0, 4e-45)]
    air = records.cia_block("O2-Air", 7000, 8000, 200.0, band)
    air += records.cia_block("O2-Air", 7000, 8000, 300.0, [(n, 2 * v) for n, v in band])
    o2 = records.cia_block("O2-O2", 7000, 8000, 296.0, [(7000.0, 9e-45), (8000.0, 9e-45)])
    visible = [(15000.0, 1e-45), (16000.0, -1e-46), (17000.0, 1e-45)]
    o2 += records.cia_block("O2-O2", 15000, 17000, 293.0, visible)
    o2 += records.cia_block("O2-O2", 16000, 30000, 293.0, [(16000.0, 5e-45), (30000.0, 5e-45)])
    (tmp_path / "O2-air_2024.cia").write_text(air)
    (tmp_path / "O2-O2_2024.cia").write_text(o2)
    return tmp_path / "O2-air_2024.cia", tmp_path / "O2-O2_2024.cia"


def test_cia_is_a_cross_section_proportional_to_pressure(tmp_path: Path, records) -> None:
    air_file, o2_file = write_cia(tmp_path, records)
    air, o2 = cia.read_cia(air_file), cia.read_cia(o2_file)
    nu = np.array([6000.0, 7500.0, 15500.0, 16500.0, 20000.0])
    got = cia.o2_cia_cross_section(air, o2, nu, 500.0, 250.0)
    density = 500e2 / (K_B * 250.0) * 1e-6
    expected = density * np.array(
        [
            0.0,
            4.5e-45,  # halfway in wavenumber (3e-45) and in temperature (x 1.5)
            0.20946 * 0.5e-45,  # O2-O2 only; the negative value is taken as zero
            0.20946 * 0.5e-45,  # the first band that covers it, not the sum
            0.20946 * 5e-45,
        ]
    )
    assert got == pytest.approx(expected, rel=1e-6, abs=0)
    assert cia.o2_cia_cross_section(air, o2, nu, 1000.0, 250.0) == pytest.approx(
        2 * got, rel=1e-12, abs=0
    )
    # Outside the tabulated temperatures the nearest one is used.
    cold = cia.o2_cia_cross_section(air, o2, nu[1:2], 500.0, 100.0)
    assert cold[0] == pytest.approx(3e-45 * 500e2 / (K_B * 100.0) * 1e-6, rel=1e-6, abs=0)


@pytest.mark.parametrize("content", ["x\n", f"{'O2':>20} 1 2 5 200\n1 2\n"])
def test_bad_cia_files_are_refused(tmp_path: Path, content: str) -> None:
    (tmp_path / "a.cia").write_text(content)
    with pytest.raises(GasBuildError, match="CIA"):
        cia.read_cia(tmp_path / "a.cia")


class FakeAbsorber:
    """Returns a constant in m2, as SASKTRAN2 does, and keeps what it was given."""

    def __init__(self, value_m2: float) -> None:
        self.value = value_m2
        self._internal = self
        self.given: list[tuple[np.ndarray, ...]] = []

    def cross_section(self, nu, temperature, pressure, p_self):
        assert nu.flags.c_contiguous
        self.given.append((nu.copy(), temperature.copy(), pressure.copy(), p_self.copy()))
        return np.full((temperature.size, nu.size), self.value)


def fake_engine(tmp_path: Path, records, **options) -> engine.SasktranEngine:
    write_cia(tmp_path, records)
    lines = [
        records.par_line(1, "1", 7500.0, 1e-22, gamma_air=0.07, energy=100.0),
        records.par_line(1, "4", 7500.0, 3e-22, gamma_air=0.07, energy=100.0),
    ]
    (tmp_path / "H2O.data").write_text("\n".join(lines) + "\n")
    built = engine.SasktranEngine(tmp_path, **options)
    built._absorbers = {g: FakeAbsorber(1e-28) for g in ("H2O", "O2", "CO2")}
    return built


@pytest.mark.usefixtures("fake_hapi")
def test_the_line_code_is_given_pascals_and_the_water_self_pressure(
    tmp_path: Path, records
) -> None:
    built = fake_engine(tmp_path, records)
    nu = np.linspace(7490.0, 7510.0, 6)[::2]  # a strided view
    pressure_hpa = np.array([1013.25, 200.0])
    temperature = np.array([296.0, 220.0])
    water = np.array([0.03, 0.0])
    for gas in ("H2O", "CO2"):
        got = built.cross_sections(gas, nu, pressure_hpa, temperature, water)
        # 1e-28 m2 is 1e-24 cm2; no continuum, so nothing is taken from the water lines.
        assert got == pytest.approx(np.full((2, 3), 1e-24), rel=1e-12, abs=0)
        given_nu, given_t, pascal, self_pascal = built._absorbers[gas].given[-1]
        np.testing.assert_array_equal(given_nu, nu)
        np.testing.assert_array_equal(given_t, temperature)
        assert pascal == pytest.approx([101325.0, 20000.0], rel=1e-12, abs=0)
        assert self_pascal == pytest.approx([3039.75, 0.0], rel=1e-12, abs=0)
    assert built.water_line_wings == "cut_25cm"
    oxygen = built.cross_sections("O2", nu, pressure_hpa, temperature, water)
    assert (oxygen > 1e-24).all()


@pytest.mark.usefixtures("fake_hapi")
def test_the_local_line_form_takes_each_isotopologues_own_pedestal(tmp_path: Path, records) -> None:
    built = fake_engine(tmp_path, records, water_line_wings="cut_25cm_minus_pedestal")
    t = 250.0
    got = built.cross_sections(
        "H2O", np.array([7500.0]), np.array([1013.25]), np.array([t]), np.array([0.0])
    )
    gamma = 0.07 * (296 / t) ** 0.7
    stimulated = (1 - np.exp(-C2 * 7500 / t)) / (1 - np.exp(-C2 * 7500 / 296))
    boltzmann = np.exp(-C2 * 100 * (1 / t - 1 / 296))
    below = 0.0
    for iso, intensity in ((1, 1e-22), (4, 3e-22)):
        ratio = (296 / t) ** (1 + iso / 10)  # the fake partition sum of this isotopologue
        strength = intensity * ratio * boltzmann * stimulated
        below += strength * gamma / (np.pi * (625 + gamma**2))
    assert got[0, 0] == pytest.approx(1e-24 - below, rel=1e-9, abs=0)


def test_an_unknown_line_wing_form_is_refused(tmp_path: Path) -> None:
    with pytest.raises(GasBuildError, match="cut_25cm"):
        engine.SasktranEngine(tmp_path, water_line_wings="none")


def test_a_missing_line_list_says_to_download(tmp_path: Path) -> None:
    with pytest.raises(GasBuildError, match="run the download"):
        engine._Folder(tmp_path).path("CO")
