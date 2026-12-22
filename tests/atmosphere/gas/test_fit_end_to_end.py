"""WP-1.9a: choosing representative points, and the whole chain against line-by-line."""

import numpy as np
import pytest

from orss.atmosphere.gas import (
    cell_mean,
    direct_beam,
    fit_cell,
    layer_columns,
    layer_optical_depth,
    standard_profile,
)
from orss.errors import GasFitError, InvalidGasArgumentError

NU0 = 5000.0
CELL = (1e7 / (NU0 + 5.0), 1e7 / (NU0 - 5.0))  # nm


def random_lines(syn, seed, count, strength, mass):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return [
        syn.Line(
            float(rng.uniform(NU0 - 7, NU0 + 7)),
            float(strength * 10 ** rng.uniform(-1.5, 0.5)),
            0.07, 0.3, 0.7, float(rng.uniform(100, 1500)), -0.005, mass,
        )
        for _ in range(count)
    ]  # fmt: skip


@pytest.fixture(scope="module")
def lines(syn):
    return {
        "H2O": random_lines(syn, 3, 12, 3e-23, 18.0),
        "CO2": random_lines(syn, 4, 15, 2e-22, 44.0),
    }


def vertical_depths(syn, lines, nu, profile, levels_m):
    """Independent line by line: thin layers of 250 m at their own pressure and temperature,
    gas columns from the library's hydrostatics on the split profile (tested separately).
    Returns the depth above the surface of everything below each of ``levels_m``."""
    fine = profile.with_levels(np.arange(0.0, 30000.0, 250.0))
    columns = layer_columns(fine)
    top = fine.altitude_m[1:]
    per_layer = []
    for i in range(top.size):
        layer = 0.0
        for gas, gas_lines in lines.items():
            x = columns.mole_fraction[gas][i] if gas == "H2O" else 0.0
            layer = layer + columns.gas_per_cm2[gas][i] * syn.cross_section(
                nu, columns.pressure_hpa[gas][i], columns.temperature_k[gas][i], gas_lines, x
            )
        per_layer.append(layer)
    return np.array(
        [sum(d for d, t in zip(per_layer, top, strict=True) if t <= level + 1e-6)
         for level in levels_m]
    )  # fmt: skip


def scenarios(syn, lines, nu, waters, air_masses, pressures):
    rows = []
    for pressure in pressures:
        for water in waters:
            profile = standard_profile(water_vapour_cm=water, surface_pressure_hpa=pressure)
            total = vertical_depths(syn, lines, nu, profile, [1e5, 2000.0, 8000.0])
            paths = [total[0], total[0] - total[1], total[0] - total[2], total[1]]
            rows += [np.exp(-path * m) for path in paths for m in air_masses]
    return np.array(rows)


@pytest.fixture(scope="module")
def fitted(syn, lines):
    nu, _ = syn.uniform_points(*CELL, 0.005)
    train = scenarios(syn, lines, nu, (0.3, 1.4, 4.0), (1.0, 2.0, 3.5, 6.0), (1013.25, 700.0))
    return nu, train, fit_cell(train, np.ones(nu.size), tolerance=3e-3)


def test_fit_reaches_its_tolerance_on_the_training_set(fitted):
    _nu, train, fit = fitted
    assert (fit.weight > 0).all()
    assert fit.weight.sum() == pytest.approx(1.0, abs=1e-12)
    error = np.abs(train[:, fit.index] @ fit.weight - train.mean(axis=1))
    assert error.max() == pytest.approx(fit.max_error, rel=1e-9, abs=0)
    assert error.max() <= 3e-3
    assert fit.index.size <= 12


def test_fitted_points_hold_on_atmospheres_not_used_in_the_fit(syn, lines, fitted):
    nu, _, fit = fitted
    held_out = scenarios(syn, lines, nu, (0.8, 2.5), (1.3, 2.7, 4.5), (900.0,))
    error = np.abs(held_out[:, fit.index] @ fit.weight - held_out.mean(axis=1))
    assert error.max() < 6e-3  # twice the training tolerance


def test_whole_chain_two_way_and_sensor_inside_against_line_by_line(syn, lines, fitted):
    """Table built at the fitted points, standard profile, solver-style coarse layers."""
    nu, _, fit = fitted
    table = syn.build_table(CELL, [nu[fit.index]], [fit.weight], lines)
    profile = standard_profile(water_vapour_cm=2.0, surface_pressure_hpa=950.0)
    depth = layer_optical_depth(table, profile, [0.0, 2000.0, 9000.0, 1e5])
    truth = vertical_depths(syn, lines, nu, profile, [1e5, 2000.0])
    for sensor, path in ((np.inf, truth[0]), (2000.0, truth[1])):
        beam = direct_beam(
            depth, [1.0], cos_solar_zenith=0.6, cos_view_zenith=0.9, sensor_altitude_m=sensor
        )
        two_way = np.exp(-truth[0] / 0.6 - path / 0.9).mean()
        assert beam.two_way_direct_w_m2_nm[0] == pytest.approx(two_way, abs=6e-3)
        assert beam.direct_irradiance_normal_w_m2_nm[0] == pytest.approx(
            np.exp(-truth[0] / 0.6).mean(), abs=6e-3
        )
        assert beam.transmittance_up[0] == pytest.approx(np.exp(-path / 0.9).mean(), abs=6e-3)


def test_scattering_depth_multiplies_each_point(syn, lines, fitted):
    nu, _, fit = fitted
    table = syn.build_table(CELL, [nu[fit.index]], [fit.weight], lines)
    depth = layer_optical_depth(table, standard_profile())
    clear = direct_beam(depth, [1.0], cos_solar_zenith=0.5, cos_view_zenith=1.0)
    hazy = direct_beam(
        depth, [1.0], cos_solar_zenith=0.5, cos_view_zenith=1.0, other_optical_depth=0.2
    )
    assert hazy.two_way_direct_w_m2_nm[0] == pytest.approx(
        clear.two_way_direct_w_m2_nm[0] * np.exp(-0.2 / 0.5 - 0.2), rel=1e-12, abs=0
    )


def test_the_points_do_not_turn_on_rounding(fitted):
    """Relative noise of 1e-15, larger than the last-bit differences between machines."""
    nu, train, fit = fitted
    for seed in np.random.SeedSequence(11).spawn(5):
        noise = np.random.default_rng(seed).standard_normal(train.shape)
        again = fit_cell(
            np.clip(train * (1 + 1e-15 * noise), 0, 1), np.ones(nu.size), tolerance=3e-3
        )
        np.testing.assert_array_equal(again.index, fit.index)
        np.testing.assert_allclose(again.weight, fit.weight, rtol=0, atol=1e-6)


def test_the_fit_finds_the_two_samples_that_make_the_mean():
    """300 samples of two grey states in proportion 1 to 2, under 40 amounts of gas: two
    points with weights 1/3 and 2/3 are exact, and one point is not."""
    amounts = np.linspace(0.05, 3.0, 40)[:, np.newaxis]
    depth = np.repeat([0.2, 2.0], [100, 200])
    values = np.exp(-amounts * depth)
    fit = fit_cell(values, np.ones(300), tolerance=1e-4)
    assert sorted(depth[fit.index].tolist()) == [0.2, 2.0]
    np.testing.assert_allclose(fit.weight[np.argsort(depth[fit.index])], [1 / 3, 2 / 3], rtol=1e-6)
    with pytest.raises(GasFitError, match="1 points reach"):
        fit_cell(values, np.ones(300), tolerance=1e-4, max_points=1)


def test_solar_weighting_changes_the_target(syn):
    """A spectrum of two samples: the weights must follow the sample weights."""
    train = np.array([[1.0, 0.2], [1.0, 0.04]])
    fit = fit_cell(train, [3.0, 1.0], tolerance=1e-9)
    np.testing.assert_allclose(train[:, fit.index] @ fit.weight, [0.8, 0.76], rtol=1e-9)


def test_fit_fails_loudly_when_too_few_points_are_allowed(fitted):
    nu, train, _ = fitted
    with pytest.raises(GasFitError, match="1 points reach"):
        fit_cell(train, np.ones(nu.size), tolerance=1e-3, max_points=1)


@pytest.mark.parametrize(
    ("transmittance", "weight", "tolerance"),
    [([1.0], [1.0], 0.1), ([[2.0]], [1.0], 0.1), ([[0.5]], [0.0], 0.1), ([[0.5]], [1.0], 0.0)],
)
def test_fit_refuses_bad_arguments(transmittance, weight, tolerance):
    with pytest.raises(InvalidGasArgumentError):
        fit_cell(transmittance, weight, tolerance=tolerance)


def test_cell_mean_of_a_constant_is_the_constant(syn, lines, fitted):
    nu, _, fit = fitted
    table = syn.build_table(CELL, [nu[fit.index]], [fit.weight], lines)
    got = cell_mean(table, np.full((2, table.n_points), 0.7))
    np.testing.assert_allclose(got, 0.7, rtol=1e-12)
