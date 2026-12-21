"""The reduction and the whole build on a tiny synthetic problem, against closed forms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orss.atmosphere.gas import (
    cell_mean,
    layer_optical_depth,
    load_gas_table,
    standard_profile,
)
from orss.atmosphere.gas_build import build, reduce, report, scenarios
from orss.errors import GasBuildError, GasFitError

GREY_CM2 = 2e-22


class Lines:
    """Water: Lorentz lines whose width follows pressure. CO2: grey (the closed form).
    Everything else: nothing."""

    def __init__(self, directory: Path) -> None:
        self.centres = np.linspace(9990.0, 10110.0, 31)

    def cross_sections(self, gas, wavenumber_cm1, pressure_hpa, temperature_k, water):
        assert (np.diff(wavenumber_cm1) > 0).all()
        out = np.zeros((pressure_hpa.size, wavenumber_cm1.size))
        if gas == "CO2":
            out[:] = GREY_CM2
        if gas == "H2O":
            width = 0.07 * pressure_hpa[:, None] / 1013.25 + 0.01
            for centre in self.centres:
                distance = wavenumber_cm1[None, :] - centre
                out += 2e-23 * width / (np.pi * (distance**2 + width**2))
        return out


def small_grid() -> reduce.Grid:
    default = reduce.Grid.default()
    return reduce.Grid(
        cell_edges_nm=np.array([991.0, 992.0, 993.0, 994.0]),
        step_cm1=0.05,
        pressure_hpa=default.pressure_hpa,
        temperature_k=default.temperature_k,
        water_mole_fraction=default.water_mole_fraction,
    )


def test_the_default_grid_matches_the_run_grid_bins() -> None:
    grid = reduce.Grid.default()
    assert grid.cell_edges_nm.size == 2102
    assert grid.cell_edges_nm[[0, -1]] == pytest.approx([399.5, 2500.5], abs=1e-9)
    chunks = reduce.chunk_cells(grid)
    assert [c for chunk in chunks for c in chunk] == list(range(2101))
    for chunk in chunks:
        span = 1e7 / grid.cell_edges_nm[chunk.start] - 1e7 / grid.cell_edges_nm[chunk.stop]
        assert len(chunk) <= 48
        assert span <= 401 or len(chunk) == 1
    nu, cell = grid.samples(10, 12)
    assert set(cell) == {10, 11}
    assert (np.diff(nu) > 0).all()


def test_atmospheres_vary_and_held_out_ones_are_separate() -> None:
    training = scenarios.training_atmospheres()
    held = scenarios.held_out_atmospheres()
    assert training == scenarios.training_atmospheres()
    assert not set(training) & set(held)
    assert len({a.co2_scale for a in training}) > 5
    grid = reduce.Grid.default()
    for atmosphere in (*training, *held):
        profile = scenarios.make_profile(atmosphere)
        assert profile.temperature_k.min() >= grid.temperature_k[0]
        assert profile.temperature_k.max() <= grid.temperature_k[-1]
        assert profile.pressure_hpa[0] <= grid.pressure_hpa[-1]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    directory = tmp_path_factory.mktemp("gas")
    said: list[str] = []
    build.build_table(directory, grid=small_grid(), jobs=1, make_engine=Lines, report=said.append)
    return directory, said


def test_the_table_reproduces_a_grey_gas_exactly(built) -> None:
    table = load_gas_table(built[0] / build.TABLE_NAME)
    profile = standard_profile(water_vapour_cm=0.0)
    optical = layer_optical_depth(table, profile)
    got = cell_mean(optical, np.exp(-optical.optical_depth.sum(axis=0)))
    expected = np.exp(-profile.column_per_cm2("CO2") * GREY_CM2)
    # float32 storage of the cross-sections: 6e-8 relative, times an optical depth near 2.
    # The 4 ppm of water left in the profile is negligible but not zero.
    assert got == pytest.approx(expected, rel=2e-3, abs=0)


def test_the_table_matches_line_by_line_on_an_atmosphere_it_never_saw(built) -> None:
    with np.load(built[0] / "held_out.npz") as held:
        error = np.abs(held["approximate"] - held["reference"])
        assert held["reference"].shape == (18, 3)
        assert held["reference"].min() < 0.8  # the test is not trivially clear air
    # Three cells of synthetic lines; the fit asks 0.004 on its own atmospheres.
    assert error.max() < 0.02
    assert "points" in (built[0] / "accuracy.txt").read_text()
    table = load_gas_table(built[0] / build.TABLE_NAME)
    assert table.n_cells == 3
    assert any("O3" in item for item in table.absent)
    assert "do not commit" in table.source_terms
    assert "25 cm-1" in table.provenance


def test_a_second_run_reuses_the_chunks(built) -> None:
    def refuse(directory: Path):
        class Broken(Lines):
            def cross_sections(self, *args):
                raise AssertionError("recomputed")

        return Broken(directory)

    said: list[str] = []
    build.build_table(built[0], grid=small_grid(), jobs=1, make_engine=refuse, report=said.append)
    assert "1 already done" in said[0]


def test_a_stalled_fit_is_retried_with_other_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[int] = []
    real = reduce.fit_cell

    def stalls_at_first(values, weight, *, tolerance, max_candidates):
        tried.append(max_candidates)
        if len(tried) == 1:
            raise GasFitError("stalled")
        return real(values, weight, tolerance=tolerance, max_candidates=max_candidates)

    monkeypatch.setattr(reduce, "fit_cell", stalls_at_first)
    values = np.exp(-np.outer([0.5, 1.0, 2.0], np.linspace(0.1, 3.0, 40)))
    _, weight, error = reduce._fit(values, np.full(40, 1 / 40))
    assert tried == [150, 100]
    assert error <= 0.004
    assert weight.sum() == pytest.approx(1)


@pytest.mark.parametrize("jobs", [0, 4])
def test_at_most_three_processes(tmp_path: Path, jobs: int) -> None:
    with pytest.raises(GasBuildError, match="1 to 3"):
        build.build_table(tmp_path, jobs=jobs)


def test_band_accuracy_separates_windows_absorption_and_opaque_bands() -> None:
    reference = np.array([1.0, 0.5, 0.01])
    approximate = np.array([0.996, 0.53, 0.02])
    result = report.band_accuracy(reference, approximate)
    assert result.window_max == pytest.approx(0.004)
    assert result.window_met == 1.0
    assert result.absorption_max == pytest.approx(0.06)
    assert result.absorption_met == pytest.approx(0.5)  # 0.01 absolute is met, 6 % is not
    assert result.absolute_max == pytest.approx(0.03)
