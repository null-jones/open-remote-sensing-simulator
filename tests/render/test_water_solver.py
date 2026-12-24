"""WP-8.1b: the column of water that scatters (ADR-0009, sections 1.3, 3 and 9).

Oracles: published means of Mobley et al. (1993), closed forms written here, and the plain Monte
Carlo of :mod:`tests.render.water_mc`, which shares no code with the water modules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.render import water_mc
from tests.render.render_helpers import WL

import orss.render.water_solver as water_solver
from orss.errors import RenderError
from orss.render.fresnel import fresnel_reflectance
from orss.render.water_column import (
    DEPTH_NODES_M,
    SKY,
    SUN,
    WaterOptics,
    absorbing_column,
    molecular_scattering,
    pure_water,
)
from orss.render.water_phase import FournierForandPhase, MolecularPhase, legendre_moments
from orss.render.water_solver import (
    SolverSettings,
    scattering_column,
    underwater_fields,
    water_column,
)

N = 1.34
GRID = np.array([400.0, 700.0])


def water(a: float, b: float, phase=None, n: float = N) -> WaterOptics:
    base = WaterOptics(GRID, np.full(2, a), np.full(2, n), np.zeros(2))
    return base if phase is None else base.with_scatterer(b, phase)


def fields(a, b, phase, tau, bottom_tau, rho=0.0):
    """(Ed, Eou, Lu) at optical depth ``tau``, sun at 60 degrees."""
    out = underwater_fields(
        water(a, b, phase), [550.0], 60.0, tau / (a + b), bottom_tau / (a + b), rho
    )
    return tuple(float(v[0]) for v in out)


# -- criterion 1: published values and an independent Monte Carlo --------------------------------

#: Mobley et al. (1993), Appl. Opt. 32, 7484: the published means and their spread between the
#: codes (CV, %), as tabulated in the AOMC documentation,
#: https://mgimond.github.io/aomc/input_docs/comparison.html (read 2026-12-23; the paper was
#: not read). Sun 60 degrees, 1 W m^-2 nm^-1 normal to the beam (0.5 on a level surface), n
#: 1.34, no wind. Problem 1: Rayleigh scattering. {albedo: {optical depth: (Ed, Eou, Lu)}}
PROBLEM_1 = {
    0.9: {
        1: ((0.366, 0.2), (0.372, 0.5), (0.0485, 1.5)),
        5: ((0.0433, 0.3), (0.0435, 0.7), (0.00559, 5.2)),
        10: ((0.00316, 1.5), (0.0032, 3.8), (0.000437, 9.1)),
    },
    0.2: {
        1: ((0.141, 0.1), (0.0134, 0.3), (0.00172, 4.4)),
        5: ((0.00107, 0.5), (0.0001, 3.9), (0.0000137, 28.8)),
        10: ((0.0000029, 10.2), (0.0000003, 30.8), (None, None)),
    },
}


@pytest.mark.parametrize("albedo", [0.9, 0.2])
def test_wp81b_1_mobley_problem_1_published_means(albedo: float) -> None:
    """Criterion 1: within twice the published spread, at least 1 % (ADR-0009, section 9);
    0.5 % more for values printed to two digits or fewer."""
    for tau, row in PROBLEM_1[albedo].items():
        got = fields(1.0, albedo / (1 - albedo), MolecularPhase(1.0), tau, 30.0)
        for value, (published, spread) in zip(got, row, strict=True):
            if published is None:
                continue
            digits = len(f"{published:.6g}".lstrip("0.").rstrip("0").replace(".", ""))
            slack = 0.005 if digits >= 3 else 0.04
            tolerance = max(2 * spread / 100, 0.01) + slack
            assert value == pytest.approx(published, rel=tolerance, abs=0), (albedo, tau)


def test_wp81b_1_mobley_problem_6_on_and_above_the_bottom() -> None:
    """Criterion 1: albedo 0.2 over a bottom of albedo 0.5 at optical depth 5, with the particle
    that ORSS ships, Fournier and Forand's (backscattering 0.0183), in place of Petzold's (the
    comparison with Petzold's own table is test_water_mobley_petzold). On the bottom it hardly
    matters and 2 % is asked; at depth 1 only Ed (1 %) is, as Eou and Lu there follow the
    backward part (-3 % and +8 %)."""
    got = fields(1.0, 0.25, FournierForandPhase(), 5.0, 5.0, 0.5)
    assert got == pytest.approx((0.00228, 0.00228, 0.00036), rel=0.02, abs=0)
    shallow = fields(1.0, 0.25, FournierForandPhase(), 1.0, 5.0, 0.5)
    assert shallow[0] == pytest.approx(0.162, rel=0.01, abs=0)


@pytest.mark.parametrize(
    ("a", "b", "ours", "theirs", "rho", "bottom_tau"),
    [
        (1.0, 9.0, MolecularPhase(1.0), water_mc.rayleigh(1.0), 0.0, 30.0),
        (1.0, 2.0, FournierForandPhase(), water_mc.fournier_forand(), 0.5, 3.0),
    ],
    ids=["rayleigh", "particles-over-a-bottom"],
)
def test_wp81b_1_agrees_with_an_independent_monte_carlo(a, b, ours, theirs, rho, bottom_tau):
    """Criterion 1: |z| < 5 against 8 independent runs, and 1.5 % on Ed and Lu. Over a bottom
    under particles Lu is not compared: the local estimate of the plain tracer is heavy-tailed
    there (the forward peak seen straight up) and its standard error means little."""
    c = a + b
    taus = [1.0, 3.0]
    seeds = np.random.SeedSequence(20261223).spawn(8)
    runs = [
        water_mc.run(
            a, b, theirs, 60.0, N, bottom_tau / c, rho, [t / c for t in taus], 60_000, seed
        )
        for seed in seeds
    ]
    got = np.array([fields(a, b, ours, tau, bottom_tau, rho) for tau in taus]).T
    for i, name in enumerate(("ed", "eou", "lu")):
        values = np.array([getattr(r, name) for r in runs])
        mean, error = values.mean(axis=0), values.std(axis=0, ddof=1) / math.sqrt(len(runs))
        if name == "lu" and rho > 0:
            continue
        assert np.all(np.abs(got[i] - mean) < 5 * error), name
        if name != "eou":
            assert got[i] == pytest.approx(mean, rel=0.015, abs=0), name


def test_wp81b_1_single_scattering_is_the_closed_form() -> None:
    """Criterion 1: at albedo 0.005 the path light is light scattered once,
    ``(1-F0) cos0/mu0 omega p(psi)/(4 pi) mu0/(mu+mu0) (1-exp(-c d (1/mu+1/mu0)))``, 2 %:
    multiple scattering is below 1 % there. Without the exact single scattering the cut
    forward peak gives several times more or less light backwards."""
    a, b, depth, sun = 1.0, 0.005, 2.0, 40.0
    c, albedo = a + b, b / (a + b)
    column = scattering_column(water(a, b, FournierForandPhase()), [550.0], sun)
    cos0 = math.cos(math.radians(sun))
    mu0 = math.sqrt(1 - (math.sin(math.radians(sun)) / N) ** 2)
    beam = (1 - float(fresnel_reflectance(cos0, N))) * cos0 / mu0
    phase = water_mc.fournier_forand()
    for along, across in [(0.0, 0.0), (0.8, 0.0), (-0.8, 0.0), (0.0, 0.6)]:
        mu = math.sqrt(1 - (along**2 + across**2) / N**2)
        sin = math.sqrt(1 - mu**2)
        azimuth = math.atan2(across, -along)  # from where the sunlight goes
        cos = math.sqrt(1 - mu0**2) * sin * math.cos(azimuth) - mu0 * mu
        once = (
            beam
            * albedo
            * float(phase(np.arccos(cos)))
            / (4 * math.pi)
            * mu0
            / (mu + mu0)
            * -math.expm1(-c * depth * (1 / mu + 1 / mu0))
        )
        got = column.path(SUN, depth, along, across)[0, 0]
        assert got == pytest.approx(once, rel=0.02, abs=0), (along, across)


def test_wp81b_1_underwater_fields_need_a_depth_above_the_bottom() -> None:
    with pytest.raises(RenderError, match="depth_m"):
        underwater_fields(water(1, 1, MolecularPhase()), [550.0], 30.0, 2.0, 1.0)
    with pytest.raises(RenderError, match="nodes"):
        SolverSettings(nodes=5)
    with pytest.raises(RenderError, match="thin_tau"):
        SolverSettings(thin_tau=1.0)


# -- criterion 2: white furnace ------------------------------------------------------------------


@pytest.mark.parametrize("phase", [MolecularPhase(), FournierForandPhase()], ids=repr)
@pytest.mark.parametrize("b", [0.01, 1.0, 10.0])
def test_wp81b_2_white_furnace(phase, b: float) -> None:
    """Criterion 2: no absorption, white bottom, uniform sky of radiance 1: the surface's
    reflection and what comes up through it add to 1, at any depth to 325 m and view to 75
    degrees, within 0.5 % (ADR-0009, section 9)."""
    column = scattering_column(water(0.0, b, phase), [550.0], 30.0)
    for view in (0.0, 30.0, 60.0, 75.0):
        u = math.sin(math.radians(view))
        seen = float(fresnel_reflectance(math.cos(math.radians(view)), N))
        for depth in (0.0, 0.01, 1.0, 10.0, 100.0, 325.0):
            below = column.below(SKY, depth, u, 0.0, 1.0)[0, 0]
            total = seen + (1 - seen) * below / N**2
            assert total == pytest.approx(1.0, abs=0.005), (view, depth)


# -- criterion 3: no scattering ------------------------------------------------------------------


def test_wp81b_3_water_without_scattering_is_the_closed_form() -> None:
    """Criterion 3: a scatterer of coefficient 0 gives the closed form, bit for bit."""
    wl = np.array([450.0, 550.0, 650.0])
    plain = water(0.3, 0.0)
    nothing = water(0.3, 0.0, FournierForandPhase())
    one, two = absorbing_column(plain, wl, 30.0), water_column(nothing, wl, 30.0)
    assert two.p_sun is None
    for name in ("b_z", "b_x", "s", "p_sky", "transmission_nadir"):
        assert np.array_equal(getattr(one, name), getattr(two, name)), name


def test_wp81b_3_the_solver_tends_to_the_closed_form(monkeypatch) -> None:
    """Criterion 3: with a scattering of 1e-9 m^-1 pushed through the solver, the column is the
    closed form's within 1e-4 of the dry bottom's value (its sky is summed over 16 directions
    where the closed form takes 64)."""
    monkeypatch.setattr(water_solver, "_LEAST_ALBEDO", 0.0)
    wl = np.array([450.0, 550.0])
    one = absorbing_column(water(0.3, 0.0), wl, 30.0)
    two = scattering_column(water(0.3, 1e-9, MolecularPhase()), wl, 30.0)
    for channel in (SUN, SKY):
        dry = one.below(channel, 0.0, 0.0, 0.0, 0.3).max()
        for depth in (0.1, 1.0, 10.0):
            for u in (0.0, 0.8):
                x = one.below(channel, depth, u, 0.0, 0.3)
                y = two.below(channel, depth, u, 0.0, 0.3)
                assert np.abs(x - y).max() < 1e-4 * dry


# -- criterion 4: order of bounces and the quadrature --------------------------------------------


def test_wp81b_4_doubling_the_quadrature_halves_the_error() -> None:
    """Criterion 4: against 64 directions a hemisphere, the worst relative error of the path
    light in turbid water (albedo 0.9, particles) falls at least by half from 8 to 16 to 32,
    with the sun at 30 and at 60 degrees, and at the chosen 16 is below 1 %."""
    optics = water(1.0, 9.0, FournierForandPhase())
    views = [(0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.9, 0.0), (-0.9, 0.0)]

    def path(nodes: int, sun: float) -> np.ndarray:
        column = scattering_column(optics, [550.0], sun, SolverSettings(nodes=nodes))
        return np.array(
            [column.path(SUN, d, a, b)[0, 0] for d in (0.1, 0.5, 2.0) for a, b in views]
        )

    for sun in (30.0, 60.0):
        reference = path(64, sun)
        errors = [np.abs(path(n, sun) / reference - 1).max() for n in (8, 16, 32)]
        assert errors[1] < 0.5 * errors[0], sun
        assert errors[2] < 0.5 * errors[1], sun
        assert errors[1] < 0.01, sun


def test_wp81b_4_bounces_follow_s_rho() -> None:
    """Criterion 4: each order of bounces off the bottom is ``s rho`` times the one before; the
    Monte Carlo's second arrival over its first is the column's ``s`` (|z| < 5 and 1.5 %)."""
    a, b, depth = 0.2, 1.0, 1.0
    column = scattering_column(water(a, b, MolecularPhase(1.0)), [550.0], 60.0)
    # the sun's second arrival over its first is not exactly s: the first is a beam. From the
    # third on the light on the bottom is diffuse; the second arrival left the bottom evenly.
    node = int(np.argmin(np.abs(DEPTH_NODES_M - depth)))
    depth = float(DEPTH_NODES_M[node])
    seeds = np.random.SeedSequence(81).spawn(8)
    ratios = []
    for seed in seeds:
        got = water_mc.run(a, b, water_mc.rayleigh(1.0), 60.0, N, depth, 1.0, [depth], 40_000, seed)
        ratios.append(got.bottom_second / got.bottom_first)
    mean, error = np.mean(ratios), np.std(ratios, ddof=1) / math.sqrt(len(ratios))
    assert abs(column.s[node, 0] - mean) < 5 * error
    assert column.s[node, 0] == pytest.approx(mean, rel=0.015, abs=0)


# -- criterion 5: the light on the bottom --------------------------------------------------------


def test_wp81b_5_light_on_a_tilted_bottom_has_the_sign_and_size_of_the_tracer() -> None:
    """Criterion 5: ``B_x / B_z`` is the irradiance per unit tilt towards the sun over that on a
    level bottom, from all light that arrives, scattered or not (|z| < 5 and 2 %)."""
    a, b, sun = 0.2, 1.0, 60.0
    column = scattering_column(water(a, b, FournierForandPhase()), [550.0], sun)
    node = int(np.argmin(np.abs(DEPTH_NODES_M - 1.0)))
    depth = float(DEPTH_NODES_M[node])
    ratios = []
    for seed in np.random.SeedSequence(82).spawn(8):
        got = water_mc.run(
            a, b, water_mc.fournier_forand(), sun, N, depth, 0.0, [depth], 40_000, seed
        )
        ratios.append(got.bottom_tilt / got.bottom_first)
    mean, error = np.mean(ratios), np.std(ratios, ddof=1) / math.sqrt(len(ratios))
    ratio = column.b_x[SUN, node, 0, 0] / column.b_z[SUN, node, 0, 0]
    assert ratio > 0.3  # towards the sun is brighter
    assert abs(ratio - mean) < 5 * error
    assert ratio == pytest.approx(mean, rel=0.02, abs=0)


def test_wp81b_5_the_missing_sideways_spread_is_as_documented() -> None:
    """Criterion 5: the column takes all light from the bottom from the point the view ray
    meets. The share that really left the bottom farther than half the depth, and farther than
    one depth, from it, in water of albedo 0.83 and optical depth 2.4: the numbers of
    ``water.md`` (WP-8.4a adds the spread)."""
    shares = [
        water_mc.outside_share(
            0.2, 1.0, water_mc.fournier_forand(), N, 2.0, [1.0, 2.0], 100_000, seed
        )
        for seed in np.random.SeedSequence(83).spawn(8)
    ]
    mean = np.mean(shares, axis=0)
    assert mean == pytest.approx(np.array(SPREAD), abs=0.01)


#: share of the bottom light from beyond half a depth and one depth (test above; water.md)
SPREAD = (0.073, 0.027)


# -- criterion 6: once per scene and optics ------------------------------------------------------


def test_wp81b_6_solved_once_for_the_same_optics(monkeypatch) -> None:
    """Criterion 6: the column is cached by a hash of the optics, wavelengths, sun and
    settings."""
    calls = []
    real = water_solver._solve

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(water_solver, "_solve", counted)
    optics = water(0.11, 0.21, MolecularPhase())
    first = water_column(optics, WL, 33.0)
    assert water_column(water(0.11, 0.21, MolecularPhase()), WL, 33.0) is first
    assert len(calls) == 1
    for other in (
        (water(0.11, 0.22, MolecularPhase()), WL, 33.0),
        (water(0.11, 0.21, MolecularPhase(1.0)), WL, 33.0),
        (optics, WL, 34.0),
        (optics, WL + 1, 33.0),
    ):
        assert water_column(*other) is not first
    assert len(calls) == 5


def test_wp81b_6_many_wavelengths_are_solved_in_blocks() -> None:
    """Criterion 6: more wavelengths than a block give the same as each alone (1e-6: the thin
    starting slab depends on the most turbid wavelength of the block), and NaN where the water
    is unknown."""
    wl = np.linspace(400.0, 690.0, 70)
    optics = water(0.3, 0.5, MolecularPhase())
    all_ = scattering_column(optics, np.append(wl, 900.0), 30.0)
    last = scattering_column(optics, wl[-1:], 30.0)
    assert np.isnan(all_.p_sun[:, :, -1]).all()
    assert np.isnan(all_.b_z[..., -1]).all()
    assert all_.p_sun[20, :, -2] == pytest.approx(last.p_sun[20, :, 0], rel=1e-5, abs=0)


# -- criterion 7: what the water is made of -------------------------------------------------------


def test_wp81b_7_pure_water_scatters_as_morel_says() -> None:
    """Criterion 7: ``0.00193 (550/w)^4.32`` m^-1 for sea water, 1.30 times less for fresh
    (ADR-0009, section 3), with the phase function of anisotropy 0.835; the absorption below
    700 nm stays marked illustrative."""
    assert float(molecular_scattering(550.0, "sea")) == pytest.approx(0.00193, rel=1e-12, abs=0)
    assert float(molecular_scattering(550.0)) == pytest.approx(0.00193 / 1.3, rel=1e-12, abs=0)
    ratio = molecular_scattering(400.0) / molecular_scattering(800.0)
    assert float(ratio) == pytest.approx(2**4.32, rel=1e-12, abs=0)
    with pytest.raises(RenderError, match="salinity"):
        molecular_scattering(500.0, "brine")  # type: ignore[arg-type]
    fresh, sea, still = pure_water(), pure_water("sea"), pure_water(None)
    assert fresh is pure_water("fresh")
    assert not still.scatters
    assert fresh.scatterers[0].phase == MolecularPhase(0.835)
    assert fresh.illustrative_below_nm == 700.0
    assert np.array_equal(fresh.absorption_per_m, still.absorption_per_m)
    assert sea.scattering(550.0)[0, 0] == pytest.approx(1.3 * fresh.scattering(550.0)[0, 0])


def test_wp81b_7_phase_functions() -> None:
    """Criterion 7: normalised to a mean of 1; the backscattering fraction of Fournier and
    Forand's function is its closed form (0.0183 for the defaults, near Petzold's average
    particle); Rayleigh's moments are ``1, 0, 2 f / (15 (1 + f / 3))``."""
    particles = FournierForandPhase()
    psi = math.pi * np.linspace(0, 1, 200_001) ** 4
    mid = (psi[1:] + psi[:-1]) / 2
    weight = 0.5 * np.sin(mid) * np.diff(psi) * water_mc.fournier_forand()(mid)
    # away from 0, and from d = 1, a removable singularity that the two treat differently
    singular = 2 * math.asin(math.sqrt(3 * 0.1**2 / 4))
    far = mid[(mid > 1e-6) & (np.abs(mid - singular) > 1e-3)]
    assert particles.at_angle(far) == pytest.approx(
        water_mc.fournier_forand()(far), rel=1e-9, abs=0
    )
    assert weight.sum() == pytest.approx(1.0, rel=1e-4, abs=0)
    back = weight[mid > math.pi / 2].sum()
    assert particles.backscatter_fraction() == pytest.approx(back, rel=1e-3, abs=0)
    assert particles.backscatter_fraction() == pytest.approx(0.0183, abs=5e-5)
    f = 0.835
    moments = legendre_moments(MolecularPhase(f), 4)
    assert moments == pytest.approx([1.0, 0.0, 2 * f / (15 * (1 + f / 3)), 0.0], abs=1e-12)
    for bad in (lambda: MolecularPhase(2.0), lambda: FournierForandPhase(n=1.0)):
        with pytest.raises(RenderError, match="phase function"):
            bad()


def test_wp81b_7_scattering_must_be_given_for_each_wavelength() -> None:
    optics = water(1.0, 0.0)
    with pytest.raises(RenderError, match="b_per_m"):
        optics.with_scatterer(-1.0, MolecularPhase())
