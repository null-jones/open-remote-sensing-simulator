"""WP-1.9a: the gas run time against closed forms and independent integrations."""

import numpy as np
import pytest
from scipy import constants, special
from scipy.integrate import quad

from orss.atmosphere.gas import (
    AtmosphereProfile,
    GasOpticalDepth,
    cell_mean,
    cross_sections,
    direct_beam,
    layer_columns,
    layer_optical_depth,
    standard_profile,
)

NU0 = 5000.0
CELL = (1e7 / (NU0 + 5.0), 1e7 / (NU0 - 5.0))  # nm: a 10 cm-1 cell about NU0
# Lorentz-only line: a mass of 1e12 u makes the Doppler width negligible.
HEAVY = 1e12


def lorentz_line(syn, *, strength=1e-22, gamma=0.07, centre=NU0, shift=0.0, mass=HEAVY):
    return syn.Line(centre, strength, gamma, 5 * gamma, 0.7, 500.0, shift, mass)


def slab(p_low, p_high, mole_fraction, gas="CO2", temperature=296.0):
    """An isothermal layer between two pressures."""
    return AtmosphereProfile(
        [0.0, 1000.0], [p_high, p_low], [temperature] * 2, {gas: [mole_fraction] * 2}
    )


def equivalent_width_cm(column, strength, gamma):
    """Ladenburg-Reiche: W = 2 pi gamma x e^-x (I0(x) + I1(x)), x = S u / (2 pi gamma)."""
    x = strength * column / (2 * np.pi * gamma)
    return 2 * np.pi * gamma * x * (special.i0e(x) + special.i1e(x))


@pytest.mark.parametrize("target_x", [0.01, 1.0, 100.0])
def test_isolated_lorentz_line_band_transmittance_matches_ladenburg_reiche(syn, target_x):
    """Weak, intermediate and saturated line through table, profile, layers and averaging."""
    gamma_296, strength = 0.07, 1e-22
    profile = slab(495.0, 505.0, 1.0)  # thin in pressure: a nearly homogeneous path
    columns = layer_columns(profile)
    column = columns.gas_per_cm2["CO2"].sum()
    gamma = gamma_296 * 500.0 / 1013.25
    nu, weight = syn.uniform_points(*CELL, 0.002)
    table = syn.build_table(CELL, [nu], [weight], {"CO2": [lorentz_line(syn)]})
    depth = layer_optical_depth(table, profile)
    # The column of the path is set by the slant factor, to reach the wanted x.
    factor = target_x * 2 * np.pi * gamma / (strength * column)
    transmittance = cell_mean(table, np.exp(-depth.optical_depth.sum(axis=0) * factor))[0]

    half = 0.5 * (nu[-1] - nu[0] + 0.002)
    total = column * factor
    # Wings beyond the cell are optically thin: their share of W is S u 2 gamma / (pi half).
    inside = equivalent_width_cm(total, strength, gamma) - total * strength * 2 * gamma / (
        np.pi * half
    )
    # 0.5 % of the absorptance: table interpolation in p (0.2 %) and the thin-wing correction.
    assert 1 - transmittance == pytest.approx(inside / (2 * half), rel=5e-3, abs=0)


def test_saturated_line_follows_the_square_root_law(syn):
    nu, weight = syn.uniform_points(*CELL, 0.002)
    table = syn.build_table(CELL, [nu], [weight], {"CO2": [lorentz_line(syn)]})
    depth = layer_optical_depth(table, slab(495.0, 505.0, 1.0)).optical_depth.sum(axis=0)
    column = layer_columns(slab(495.0, 505.0, 1.0)).gas_per_cm2["CO2"].sum()
    gamma = 0.07 * 500.0 / 1013.25
    unit = 2 * np.pi * gamma / (1e-22 * column)
    widths = [1 - cell_mean(table, np.exp(-depth * unit * x))[0] for x in (4.0, 16.0)]
    # Quadrupling a saturated column doubles the equivalent width; at x = 4 and 16 the
    # Ladenburg-Reiche ratio is 2.05 (still approaching 2), less the wings outside the cell.
    half = 0.5 * (nu[-1] - nu[0] + 0.002)

    def inside(x):
        total = 2 * np.pi * gamma * x  # S u
        return equivalent_width_cm(x, 2 * np.pi * gamma, gamma) - 2 * total * gamma / (np.pi * half)

    assert inside(16.0) / inside(4.0) == pytest.approx(2.0, rel=0.03, abs=0)
    assert widths[1] / widths[0] == pytest.approx(inside(16.0) / inside(4.0), rel=5e-3, abs=0)


def elsasser_optical_depth(phase, column, strength, spacing, gamma):
    """Regular Lorentz lines: k = (S/d) sinh(beta) / (cosh(beta) - cos(phase))."""
    beta = 2 * np.pi * gamma / spacing
    return column * strength / spacing * np.sinh(beta) / (np.cosh(beta) - np.cos(phase))


def test_elsasser_band_reproduces_the_strong_and_weak_line_limits():
    """The oracle used below, checked against its textbook limits."""
    spacing, gamma, strength = 1.0, 0.01, 1.0

    def mean(column):
        return quad(
            lambda f: np.exp(-elsasser_optical_depth(f, column, strength, spacing, gamma)),
            0, np.pi, limit=200,
        )[0] / np.pi  # fmt: skip

    assert 1 - mean(1e-5) == pytest.approx(1e-5, rel=1e-3, abs=0)
    assert mean(10.0) == pytest.approx(
        special.erfc(np.sqrt(np.pi * strength * gamma * 10.0) / spacing), rel=5e-3, abs=0
    )


def test_two_way_product_is_formed_per_point_not_from_mean_transmittances(syn):
    """Strong regular lines with mean transmittance near one half: the product of the means is
    about a quarter too low (erfc(z)^2 against erfc(sqrt(2) z)); the library forms it right."""
    spacing, strength, gamma = 2.0, 1e-22, 0.035
    lines = [syn.Line(NU0 + spacing * i, strength, gamma * 1013.25 / 500, 0.3, 0.7, 0.0, 0.0,
                      HEAVY) for i in range(-400, 401)]  # fmt: skip
    cell = (1e7 / (NU0 + 1.0), 1e7 / (NU0 - 1.0))
    nu, weight = syn.uniform_points(*cell, 0.001)
    table = syn.build_table(cell, [nu], [weight], {"CO2": lines})
    profile = slab(499.0, 501.0, 1.0)
    depth = layer_optical_depth(table, profile)
    column = layer_columns(profile).gas_per_cm2["CO2"].sum()
    z = special.erfcinv(0.5)
    wanted = (z * spacing) ** 2 / (np.pi * strength * gamma)  # column with mean near 0.5
    depth = GasOpticalDepth(
        depth.level_altitude_m, depth.optical_depth * wanted / column, depth.wavelength_nm,
        depth.weight, depth.point_cell,
    )  # fmt: skip
    beam = direct_beam(depth, [2.0], cos_solar_zenith=1.0, cos_view_zenith=1.0)

    def mean(u):
        phase_integral = quad(
            lambda f: np.exp(-elsasser_optical_depth(f, u, strength, spacing, gamma)),
            0, np.pi, limit=400,
        )  # fmt: skip
        return phase_integral[0] / np.pi

    # 0.5 %: interpolation of the table in pressure near the line cores.
    assert beam.two_way_direct_w_m2_nm[0] == pytest.approx(2.0 * mean(2 * wanted), rel=5e-3, abs=0)
    wrong = beam.direct_irradiance_normal_w_m2_nm[0] * beam.transmittance_up[0]
    assert wrong / beam.two_way_direct_w_m2_nm[0] - 1 < -0.20


def test_two_overlapping_gases_multiply_per_point(syn):
    lines = {
        "CO2": [lorentz_line(syn, strength=2e-22, centre=NU0 - 0.05)],
        "H2O": [lorentz_line(syn, strength=3e-22, centre=NU0 + 0.05)],
    }
    nu, weight = syn.uniform_points(*CELL, 0.002)
    table = syn.build_table(CELL, [nu], [weight], lines)
    profile = AtmosphereProfile(
        [0.0, 1000.0], [505.0, 495.0], [296.0, 296.0],
        {"CO2": [0.5, 0.5], "H2O": [0.02, 0.02]},
    )  # fmt: skip
    columns = layer_columns(profile)
    u = {g: columns.gas_per_cm2[g].sum() for g in lines}
    depth = layer_optical_depth(table, profile).optical_depth.sum(axis=0) * 100
    exact = sum(
        100 * u[g] * syn.cross_section(nu, 500.0, 296.0, lines[g], 0.02 if g == "H2O" else 0.0)
        for g in lines
    )
    together = cell_mean(table, np.exp(-depth))[0]
    assert together == pytest.approx(np.exp(-exact).mean(), rel=2e-3, abs=0)
    # The product of each gas's own band transmittance is a different number.
    separate = np.prod(
        [np.exp(-100 * u[g] * syn.cross_section(nu, 500.0, 296.0, lines[g])).mean() for g in lines]
    )
    assert abs(separate / together - 1) > 0.01


def test_one_thick_layer_uses_the_curtis_godson_pressure(syn):
    """Pressure from 800 to 200 hPa. The exact optical depth of a Lorentz line with width
    proportional to p is S u ln((d^2+a2^2)/(d^2+a1^2)) / (2 pi (a2-a1)); the equivalent widths
    of one Curtis-Godson layer match it in the weak and strong limits."""
    gamma_296, strength = 0.07, 1e-22
    nu, weight = syn.uniform_points(*CELL, 0.002)
    table = syn.build_table(CELL, [nu], [weight], {"CO2": [lorentz_line(syn)]})
    profile = slab(200.0, 800.0, 1.0)
    column = layer_columns(profile).gas_per_cm2["CO2"].sum()
    assert layer_columns(profile).pressure_hpa["CO2"][0] == pytest.approx(500.0, rel=1e-12, abs=0)
    a1, a2 = gamma_296 * 200 / 1013.25, gamma_296 * 800 / 1013.25
    d = nu - NU0
    exact = strength * column / (2 * np.pi * (a2 - a1)) * np.log((d**2 + a2**2) / (d**2 + a1**2))
    depth = layer_optical_depth(table, profile).optical_depth.sum(axis=0)
    for factor in (1e-6, 1e2):  # weak; strong
        got = 1 - cell_mean(table, np.exp(-depth * factor))[0]
        want = 1 - np.exp(-exact * factor).mean()
        assert got == pytest.approx(want, rel=0.01, abs=0)


def test_requested_layers_keep_the_fine_structure_and_the_column(syn):
    nu, weight = syn.uniform_points(*CELL, 0.01)
    table = syn.build_table(CELL, [nu], [weight], {"CO2": [lorentz_line(syn)]})
    profile = standard_profile()
    fine = layer_optical_depth(table, profile)
    coarse = layer_optical_depth(table, profile, [0.0, 2000.0, 9000.0, 1e5])
    assert coarse.level_altitude_m.tolist() == [100000.0, 9000.0, 2000.0, 0.0]
    # A solver's layers above the profile's 80 km top are kept, and are empty.
    high = layer_optical_depth(table, profile, [0.0, 85000.0, 100000.0])
    assert high.optical_depth.shape[0] == 2
    assert high.optical_depth[0].max() == 0.0
    assert coarse.optical_depth.shape == (3, table.n_points)
    np.testing.assert_allclose(
        coarse.optical_depth.sum(axis=0), fine.optical_depth.sum(axis=0), rtol=1e-12
    )
    below = fine.optical_depth[fine.level_altitude_m[1:] < 2000.0].sum(axis=0)
    np.testing.assert_allclose(coarse.optical_depth[-1], below, rtol=1e-12)
    np.testing.assert_allclose(coarse.below(2000.0), below, rtol=1e-12)
    # A level between the profile's own splits a layer and leaves the total unchanged.
    split = layer_optical_depth(table, profile, [0.0, 1234.0, 1e5])
    np.testing.assert_allclose(
        split.optical_depth.sum(axis=0), fine.optical_depth.sum(axis=0), rtol=2e-3
    )
    assert split.optical_depth[-1].max() > 0


def test_columns_are_hydrostatic_and_conserved_on_splitting():
    profile = standard_profile()
    columns = layer_columns(profile)
    # p / (g0 M) per cm2; 0.5 % covers the fall of gravity with height (about 0.25 %).
    expected = 101325.0 / (9.80665 * 0.0289644) * constants.N_A * 1e-4
    assert columns.air_per_cm2.sum() == pytest.approx(expected, rel=5e-3, abs=0)
    assert columns.gas_per_cm2["O2"].sum() == pytest.approx(
        0.20946 * columns.air_per_cm2.sum(), rel=1e-12, abs=0
    )
    split = layer_columns(profile.with_levels(np.linspace(0, 79000, 97)))
    for gas, amount in columns.gas_per_cm2.items():
        assert split.gas_per_cm2[gas].sum() == pytest.approx(amount.sum(), rel=1e-5, abs=0)


def test_dry_column_and_mean_pressure_of_a_linear_absorber():
    """x from 0.2 at 800 hPa to 0 at 400 hPa: the x-weighted mean pressure is 2/3 of the way
    up the triangle, 666.67 hPa."""
    profile = AtmosphereProfile([0.0, 1000.0], [800.0, 400.0], [300.0, 200.0], {"CO2": [0.2, 0.0]})
    columns = layer_columns(profile)
    assert columns.pressure_hpa["CO2"][0] == pytest.approx(2000 / 3, rel=1e-12, abs=0)
    assert columns.temperature_k["CO2"][0] == pytest.approx(800 / 3, rel=1e-12, abs=0)


def test_requested_water_and_ozone_columns_and_surface_pressure():
    profile = standard_profile(water_vapour_cm=3.0, ozone_du=250.0, surface_pressure_hpa=700.0)
    assert profile.water_vapour_cm() == pytest.approx(3.0, rel=1e-10, abs=0)
    assert profile.ozone_du() == pytest.approx(250.0, rel=1e-10, abs=0)
    # 1 cm of precipitable water is 1 g/cm2.
    assert profile.column_per_cm2("H2O") == pytest.approx(
        3.0 / 18.01528 * constants.N_A, rel=1e-9, abs=0
    )
    # 1 DU = 2.687e16 molecules per cm2.
    assert profile.column_per_cm2("O3") == pytest.approx(250 * 2.6868e16, rel=1e-3, abs=0)
    assert profile.pressure_hpa[0] == pytest.approx(700.0, rel=1e-9, abs=0)
    # U.S. Standard Atmosphere 1976: 701.21 hPa and 268.66 K at 3 km.
    assert profile.surface_elevation_m == pytest.approx(3012.0, abs=2.0)
    assert profile.temperature_k[0] == pytest.approx(268.58, abs=0.05)
    assert standard_profile(water_vapour_cm=0.0).water_vapour_cm() == 0.0


def test_standard_profile_matches_published_standard_atmosphere_points():
    profile = standard_profile()
    for altitude_m, pressure_hpa, temperature_k in ((11000.0, 226.32, 216.65),
                                                    (20000.0, 54.75, 216.65)):  # fmt: skip
        index = int(np.flatnonzero(profile.altitude_m == altitude_m)[0])
        assert profile.pressure_hpa[index] == pytest.approx(pressure_hpa, rel=2e-4, abs=0)
        assert profile.temperature_k[index] == pytest.approx(temperature_k, rel=1e-6, abs=0)


@pytest.mark.parametrize("lower_energy_cm", [100.0, 1500.0, 3000.0])
def test_interpolation_error_of_the_recommended_grid(syn, lower_energy_cm):
    """30 pressures from 0.01 to 1100 hPa, 20 K temperatures: below 0.4 % everywhere sampled,
    line centre to 10 cm-1 out, states drawn at random."""
    line = syn.Line(NU0, 1e-22, 0.07, 0.35, 0.7, lower_energy_cm, -0.01, 18.0)
    offsets = NU0 + np.array([0.0, 0.005, 0.02, 0.05, 0.15, 0.5, 2.0, 9.0])
    wide = (1e7 / (NU0 + 10), 1e7 / NU0)
    table = syn.build_table(
        wide, [offsets], [np.full(offsets.size, 1 / offsets.size)], {"CO2": [line]}
    )
    rng = np.random.default_rng(np.random.SeedSequence(19).spawn(1)[0])
    pressure = np.exp(rng.uniform(np.log(1.0), np.log(1100.0), 100))
    temperature = rng.uniform(190.0, 320.0, 100)
    got = cross_sections(table, "CO2", pressure, temperature)
    states = zip(pressure, temperature, strict=True)
    want = np.array([syn.cross_section(offsets, p, t, [line]) for p, t in states])
    np.testing.assert_allclose(got, want, rtol=4e-3)


def test_water_self_broadening_and_low_pressure_clamp(syn):
    line = lorentz_line(syn)
    offsets = NU0 + np.array([0.0, 0.3])
    table = syn.build_table(CELL, [offsets], [[0.5, 0.5]], {"H2O": [line]})
    got = cross_sections(table, "H2O", 700.0, 290.0, 0.03)
    want = syn.cross_section(offsets, 700.0, 290.0, [line], 0.03)
    np.testing.assert_allclose(got[0], want, rtol=5e-3)
    dry = syn.cross_section(offsets, 700.0, 290.0, [line])
    assert abs(want[1] / dry[1] - 1) > 0.05  # self-broadening matters in this case
    np.testing.assert_array_equal(
        cross_sections(table, "H2O", 1e-4, 250.0), cross_sections(table, "H2O", 0.01, 250.0)
    )


def test_absent_values_interpolate_without_overshoot(syn):
    table = syn.build_table(CELL, [[NU0]], [[1.0]], {"CO2": [lorentz_line(syn)]})
    values = np.array(table.cross_section_cm2["CO2"])
    values[:10] = 0.0  # no absorption below the tenth pressure node
    patched = syn.build_table(
        CELL, [[NU0]], [[1.0]], {"CO2": [lorentz_line(syn)]},
        cross_section_cm2={"CO2": values},
    )  # fmt: skip
    nodes = patched.pressure_hpa
    between = np.exp(np.linspace(np.log(nodes[8]), np.log(nodes[12]), 41))
    got = cross_sections(patched, "CO2", between, 296.0)[:, 0]
    # The line centre rises as pressure falls, so the bound is over the whole stencil range.
    assert got.max() <= values[10:14].max() * (1 + 1e-6)
    assert got.min() >= 0
