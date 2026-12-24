"""WP-8.4a: the reference tracer of flat water (``validation/reference_water.py``).

First the tracer against closed forms (``wp84a_closed``), then against published values
(``wp84a_mobley``), then ORSS against the tracer (``wp84a_column``), then the stored table of
sideways spread (``wp84a_spread``). Every Monte Carlo test is a z score (|z| < 5, standard error
from independent batches seeded by ``SeedSequence``) beside an absolute tolerance.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from validation import reference_water as rw
from validation import reference_water_spread as spread_table

N = 1.34
PURE = rw.Molecular()
PARTICLES = rw.FournierForand()


def seeded(*key: int) -> np.random.SeedSequence:
    return np.random.SeedSequence((8404, *key))


def agrees(value: np.ndarray, error: np.ndarray, expected: np.ndarray, allowed: np.ndarray) -> None:
    """|z| < 5 and within ``allowed``; a path with no noise has no z score to fail."""
    value, error, expected = np.broadcast_arrays(value, error, expected)
    off = np.abs(value - expected)
    assert np.all(off <= 5 * error + 1e-9 * np.abs(expected)), (value, error, expected)
    assert np.all(off <= allowed), (value, expected, off)


def test_wp84a_tracer_imports_nothing_of_orss() -> None:
    """Its worth is that it shares no code with the product."""
    for module in (rw, spread_table):
        tree = ast.parse(Path(module.__file__).read_text("utf-8"))
        names = [
            a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names
        ]
        names += [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        assert not [n for n in names if n.split(".")[0] == "orss"]


# -- closed forms ------------------------------------------------------------------------------


def test_wp84a_closed_fresnel() -> None:
    assert rw.fresnel(1.0, N) == pytest.approx(((N - 1) / (N + 1)) ** 2, rel=1e-12, abs=0)
    assert rw.fresnel(0.0, N) == pytest.approx(1.0, rel=1e-12, abs=0)
    # Brewster's angle: no p light comes back, and s light has ((n^2 - 1) / (n^2 + 1))^2
    brewster = math.cos(math.atan(N))
    s_only = 0.5 * ((N**2 - 1) / (N**2 + 1)) ** 2
    assert rw.fresnel(brewster, N) == pytest.approx(s_only, rel=1e-12, abs=0)
    # from below: everything beyond the critical angle, else the value of the angle in air
    critical = math.sqrt(1 - 1 / N**2)
    assert rw.fresnel_from_below(critical - 1e-3, N) == 1.0
    in_water = math.sqrt(1 - (math.sin(math.radians(50)) / N) ** 2)
    assert rw.fresnel_from_below(in_water, N) == pytest.approx(
        rw.fresnel(math.cos(math.radians(50)), N), rel=1e-12, abs=0
    )


def test_wp84a_closed_beam_keeps_the_flux() -> None:
    for sun in (0.0, 30.0, 60.0, 80.0):
        irradiance, mu, direction = rw.beam_in_water(sun, N)
        c = math.cos(math.radians(sun))
        assert irradiance * mu == pytest.approx((1 - rw.fresnel(c, N)) * c, rel=1e-12, abs=0)
        assert N * math.hypot(*direction[:2]) == pytest.approx(
            math.sin(math.radians(sun)), abs=1e-12
        )


def test_wp84a_closed_n_squared_law() -> None:
    """A uniform sky seen from inside the water: n^2 (1 - F) of it within Snell's circle, and
    none beyond (the mirrored ray sees the endless black below)."""
    water = rw.Water(0.0)
    for cos in (1.0, 0.9, 0.75, 0.5, 0.2):
        heading = [[math.sqrt(1 - cos**2), 0.0, -cos]]
        got = rw.trace(water, [30.0], [[0, 0, 2.0]], heading, np.random.default_rng(0))[0, 1, 0]
        expected = N**2 * (1 - float(rw.fresnel_from_below(cos, N)))
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert (got == 0) == (cos < math.sqrt(1 - 1 / N**2))


def test_wp84a_closed_phase_functions() -> None:
    psi = np.linspace(0.02, math.pi - 0.02, 40)
    # the cumulative of Fournier and Forand's function is the integral of its density
    h = 1e-6
    slope = (PARTICLES.cumulative_at_angle(psi + h) - PARTICLES.cumulative_at_angle(psi - h)) / (
        2 * h
    )
    density = PARTICLES.value(np.cos(psi)) * np.sin(psi) / 2
    assert slope == pytest.approx(density, rel=1e-5, abs=0)
    assert PARTICLES.cumulative_at_angle(math.pi) == pytest.approx(1.0, abs=1e-12)
    # the backscattering fraction of Petzold's average particle, 0.0183 (Ocean Optics Web Book)
    assert 1 - PARTICLES.cumulative_at_angle(math.pi / 2) == pytest.approx(0.0183, abs=5e-5)
    assert PURE.cumulative(1.0) == pytest.approx(1.0, rel=1e-12, abs=0)
    # the samplers draw from these: the share within a few angles, 5 standard errors of a
    # binomial count
    count = 400_000
    for phase, share in (
        (PARTICLES, lambda x: 1 - PARTICLES.cumulative_at_angle(np.arccos(x))),
        (PURE, PURE.cumulative),
    ):
        drawn = phase.sample(np.random.default_rng(seeded(1)), count)
        for below in (-0.5, 0.0, 0.5, 0.99):
            p = float(share(below))
            assert abs(np.mean(drawn < below) - p) < 5 * math.sqrt(p * (1 - p) / count)


@pytest.mark.parametrize("phase", [PURE, PARTICLES], ids=["molecules", "particles"])
def test_wp84a_closed_energy_uniform_sky(phase: rw.Phase) -> None:
    """Nothing absorbs and the bottom is white: what leaves and what the surface reflects add
    up to the sky, in every direction."""
    water = rw.Water(0.0, ((0.5, phase),), 3.0)
    for i, view in enumerate((0.0, 60.0)):
        got, error = rw.water_leaving(
            water, [], view, 0.0, 64_000, seeded(2, i), rw.uniform_bottom(1.0)
        )
        expected = 1 - float(rw.fresnel(math.cos(math.radians(view)), N))
        agrees(got[0, 0], error[0, 0], np.float64(expected), np.float64(0.006))


def test_wp84a_closed_energy_under_the_sun() -> None:
    """The same under the sun: the flux that leaves is the flux that entered. Views drawn with
    the cosine, so the mean of L_w times pi is the flux."""
    water = rw.Water(0.0, ((0.3, PARTICLES),), 2.0)

    def batch(rng: np.random.Generator) -> np.ndarray:
        count = 20_000
        sin = np.sqrt(rng.random(count))
        azimuth = 2 * math.pi * rng.random(count)
        heading = np.stack(
            [sin * np.cos(azimuth) / N, sin * np.sin(azimuth) / N, np.sqrt(1 - (sin / N) ** 2)], 1
        )
        below = rw.trace(water, [40.0], np.zeros((count, 3)), heading, rng, rw.uniform_bottom(1.0))
        out = (1 - rw.fresnel(np.sqrt(1 - sin**2), N)) / N**2
        return np.array(math.pi * np.mean(below[:, 0, 0] * out))

    got, error = rw.estimate(batch, seeded(3))
    c = math.cos(math.radians(40.0))
    expected = (1 - float(rw.fresnel(c, N))) * c
    agrees(got, error, np.float64(expected), np.float64(0.01 * expected))


def beer_lambert(a: float, depth: float, rho: float, sun: float, view: float) -> float:
    """Water-leaving radiance factor of water that only absorbs, by hand: down to the bottom,
    up to the eye, and every further round between bottom and surface, ``1 / (1 - s rho)`` with
    ``s = 2 int_0^1 R(m) exp(-2 a d / m) m dm``."""
    cos_sun, cos_view = math.cos(math.radians(sun)), math.cos(math.radians(view))
    mu_sun = math.sqrt(1 - (1 - cos_sun**2) / N**2)
    mu_view = math.sqrt(1 - (1 - cos_view**2) / N**2)
    critical = math.sqrt(1 - 1 / N**2)
    x, w = np.polynomial.legendre.leggauss(200)
    s = 0.0
    for low, high in ((0.0, critical), (critical, 1.0)):  # R has a kink at the critical angle
        m = low + (high - low) * (x + 1) / 2
        s += float(
            np.sum(w * (high - low) * rw.fresnel_from_below(m, N) * np.exp(-2 * a * depth / m) * m)
        )
    through = (1 - float(rw.fresnel(cos_sun, N))) * (1 - float(rw.fresnel(cos_view, N))) / N**2
    path = math.exp(-a * depth * (1 / mu_sun + 1 / mu_view))
    return through * rho * path / (1 - s * rho)


def test_wp84a_closed_beer_lambert() -> None:
    for i, (a, depth, rho, sun, view) in enumerate(
        [(0.1, 3.0, 0.4, 30.0, 0.0), (0.45, 2.0, 0.9, 60.0, 40.0), (0.02, 10.0, 1.0, 0.0, 70.0)]
    ):
        water = rw.Water(a, depth_m=depth)
        got, error = rw.water_leaving(
            water, [sun], view, 30.0, 160_000, seeded(4, i), rw.uniform_bottom(rho)
        )
        expected = beer_lambert(a, depth, rho, sun, view)
        agrees(got[0, 0], error[0, 0], np.float64(expected), np.float64(0.005 * expected))


def single_scattering(
    a: float, b: float, phase: rw.Phase, depth: float, sun: float, view: float, azimuth: float
) -> float:
    """Factor of light scattered once, black bottom: ``b p(psi) E / (4 pi c (1 + mu_v / mu_0))
    (1 - exp(-c d (1/mu_v + 1/mu_0)))`` below the surface."""
    cos_sun, cos_view = math.cos(math.radians(sun)), math.cos(math.radians(view))
    sin0, sinv = math.sin(math.radians(sun)) / N, math.sin(math.radians(view)) / N
    mu0, muv = math.sqrt(1 - sin0**2), math.sqrt(1 - sinv**2)
    # 180 degrees less the difference of the zenith angles towards the sun's side (azimuth 0)
    cos_psi = -(muv * mu0 + sinv * sin0 * math.cos(math.radians(azimuth)))
    irradiance = (1 - float(rw.fresnel(cos_sun, N))) * cos_sun / mu0
    c = a + b
    below = b * float(phase.value(np.float64(cos_psi))) * irradiance / (4 * math.pi)
    below *= -math.expm1(-c * depth * (1 / muv + 1 / mu0)) / (c * (1 + muv / mu0))
    out = (1 - float(rw.fresnel(cos_view, N))) / N**2
    return math.pi * below * out / cos_sun


@pytest.mark.parametrize("phase", [PURE, PARTICLES], ids=["molecules", "particles"])
def test_wp84a_closed_single_scattering(phase: rw.Phase) -> None:
    """b of 0.001 beside a of 0.5: higher orders are about b / c, 0.2 %."""
    cases = [(math.inf, 30.0, 0.0, 0.0), (2.0, 60.0, 40.0, 0.0), (2.0, 60.0, 40.0, 180.0)]
    for i, (depth, sun, view, azimuth) in enumerate(cases):
        water = rw.Water(0.5, ((0.001, phase),), depth)
        got, error = rw.water_leaving(water, [sun], view, azimuth, 64_000, seeded(5, i))
        expected = single_scattering(0.5, 0.001, phase, depth, sun, view, azimuth)
        assert got[0, 0] == pytest.approx(expected, rel=0.006, abs=0)
        assert abs(got[0, 0] - expected) < 5 * error[0, 0] + 0.003 * expected


def test_wp84a_closed_the_ray_meets_the_bottom_where_snell_says() -> None:
    """No scattering, a bottom of two halves: the view from azimuth phi meets it
    ``d tan(theta_water)`` beyond the point of entry, away from the viewer."""
    water = rw.Water(0.0, depth_m=2.0)
    shift = 2.0 * math.tan(math.asin(math.sin(math.radians(40)) / N))

    def halves(x: np.ndarray, y: np.ndarray, path: np.ndarray) -> np.ndarray:
        return np.stack([np.where(x < 0, 0.5, 0.0), np.where(y < 0, 0.5, 0.0)], axis=1)

    for azimuth, column in ((0.0, 0), (90.0, 1)):
        for entry, lit in ((shift - 0.01, True), (shift + 0.01, False)):
            where = (entry, 0.0) if column == 0 else (0.0, entry)
            heading, _ = rw.view_directions(40.0, azimuth, N)
            origin = [[*where, 0.0]]
            got = rw.trace(water, [0.0], origin, [heading], np.random.default_rng(1), halves)
            # the first meeting with the bottom; later rounds of so few paths add at most 3 %
            assert (got[0, 0, column] > 0.1) == lit


def test_wp84a_closed_the_suns_size_does_not_matter() -> None:
    """Turbid water, where the disc of :func:`rw.trace` is used most: radii of 2.5 and 10
    degrees give the radiance of 5, which the tests use, within 1.5 % and |z| < 5."""
    water = rw.Water(0.2, ((1.0, PARTICLES),), 2.0)
    got = {}
    for i, radius in enumerate((2.5, 5.0, 10.0)):
        got[radius] = rw.water_leaving(
            water,
            [30.0],
            0.0,
            0.0,
            96_000,
            seeded(8, i),
            rw.uniform_bottom(0.4),
            sun_radius_deg=radius,
        )
    middle, middle_error = (x[0, 0] for x in got[5.0])
    for radius in (2.5, 10.0):
        value, error = (x[0, 0] for x in got[radius])
        assert abs(value - middle) < 5 * math.hypot(error, middle_error)
        assert abs(value - middle) < 0.015 * middle


# -- published values ---------------------------------------------------------------------------

#: Mobley et al. (1993), canonical problem 1: Rayleigh scattering, sun 60 degrees, 0.5 W m-2 nm-1
#: on the level surface, n = 1.34, endlessly deep. Means of several codes and their spread (CV)
#: as the AOMC documentation tabulates them,
#: https://mgimond.github.io/aomc/input_docs/comparison.html (read 2026-12-24). The page names
#: the three depths in metres; they are the optical depths 1, 5 and 10 of the problem.
#: albedo, optical depth: (Ed, Eou, Lu), (CV of each)
MOBLEY_1 = {
    (0.9, 1): ((0.366, 0.372, 0.0485), (0.002, 0.005, 0.015)),
    (0.9, 5): ((0.0433, 0.0435, 0.00559), (0.003, 0.007, 0.052)),
    (0.9, 10): ((0.00316, 0.00320, 0.000437), (0.015, 0.038, 0.091)),
    (0.2, 1): ((0.141, 0.0134, 0.00172), (0.001, 0.003, 0.044)),
    (0.2, 5): ((1.07e-3, 1.00e-4, 1.37e-5), (0.005, 0.039, 0.288)),
}


def fields(
    albedo: float, tau: float, photons: int, key: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """``(Ed, Eou, Lu)`` at optical depth ``tau`` in water of extinction 1 m^-1, per unit
    irradiance on a plane normal to the sun's beam (so 0.5 on the level surface at 60 degrees)."""
    water = rw.Water(1 - albedo, ((albedo, rw.Molecular(1.0)),))
    irradiance, mu, _ = rw.beam_in_water(60.0, N)

    def batch(rng: np.random.Generator) -> np.ndarray:
        count = photons // 16
        origin = np.zeros((count, 3))
        origin[:, 2] = tau
        azimuth = 2 * math.pi * rng.random(count)

        def radiance(cos: np.ndarray) -> np.ndarray:
            sin = np.sqrt(1 - cos**2)
            heading = np.stack([sin * np.cos(azimuth), sin * np.sin(azimuth), cos], axis=1)
            return rw.trace(water, [60.0], origin, heading, rng)[:, 0, 0]

        # downward: paths that go up, drawn with the cosine; and the sun's direct beam
        down = math.pi * radiance(-np.sqrt(rng.random(count))).mean()
        down += irradiance * mu * math.exp(-tau / mu)
        # upward scalar: paths that go down, drawn evenly over the half sphere
        up = 2 * math.pi * radiance(rng.random(count)).mean()
        nadir = radiance(np.ones(count)).mean()
        return np.array([down, up, nadir])

    return rw.estimate(batch, seeded(6, *key))


def check_published(
    got: np.ndarray, error: np.ndarray, value: tuple[float, ...], cv: tuple[float, ...]
) -> None:
    """Within twice the published spread (at least 1 %) and 3 standard errors, and half a unit
    of the last printed digit."""
    for g, e, v, c in zip(got, error, value, cv, strict=True):
        last = 0.5 * 10 ** (math.floor(math.log10(v)) - 2)
        assert abs(g - v) <= max(2 * c, 0.01) * v + 3 * e + last, (g, e, v, c)


def test_wp84a_mobley_problem_1() -> None:
    got, error = fields(0.9, 1, 64_000, (0,))
    check_published(got, error, *MOBLEY_1[0.9, 1])
    assert np.all(error < 0.02 * got)


@pytest.mark.slow  # about 2 minutes
def test_wp84a_mobley_every_published_value() -> None:
    for i, ((albedo, tau), expected) in enumerate(MOBLEY_1.items()):
        got, error = fields(albedo, tau, 640_000, (1, i))
        check_published(got, error, *expected)


# -- ORSS against the tracer --------------------------------------------------------------------

#: name: (a, b in m^-1, particles or molecules)
WATERS = {
    "clear": (0.07, 0.3, "particles"),
    "coastal": (0.15, 2.0, "particles"),
    "turbid": (0.3, 6.0, "particles"),
    "pure": (0.06, 0.0019, "molecules"),
}
DEPTHS_M = (1.0, 3.0, 10.0)
#: (view zenith, azimuth from the sun's)
VIEWS = ((0.0, 0.0), (40.0, 0.0), (40.0, 90.0), (40.0, 180.0))
SUNS = (30.0, 60.0)
RHO = 0.4
#: Two tolerances, each beside |z| < 5, plus 0.0002 in radiance factor for values near zero.
#: 1 %: the column's quadrature is within 0.65 % of one of 64 directions (water.md,
#: "Quadrature"), and the rest allows for the cut forward peak and its depth and direction nodes.
#: 3 % for the waters of :data:`NOISY`, where the tracer's own standard error at 640 000 paths
#: (up to 1.6 %) cannot see 1 %: there the test says no more than that.
RELATIVE, RELATIVE_NOISY, ABSOLUTE = 0.01, 0.03, 2e-4
NOISY = {("clear", 10.0), ("coastal", 3.0), ("coastal", 10.0)} | {("turbid", d) for d in DEPTHS_M}


def column_factors(water: str, depth: float, view: float, azimuth: float) -> np.ndarray:
    """ORSS's water-leaving radiance factor, (sun 30, sun 60, sky), over a bottom of 0.4."""
    from orss.render.water_column import SKY, SUN, WaterOptics, facet_factor
    from orss.render.water_phase import FournierForandPhase, MolecularPhase
    from orss.render.water_solver import water_column

    a, b, kind = WATERS[water]
    grid = np.array([500.0, 600.0])
    optics = WaterOptics(grid, np.full(2, a), np.full(2, N), np.zeros(2))
    optics = optics.with_scatterer(
        b, FournierForandPhase() if kind == "particles" else MolecularPhase()
    )
    sin = math.sin(math.radians(view))
    along = sin * math.cos(math.radians(azimuth))
    across = sin * math.sin(math.radians(azimuth))
    facet = float(facet_factor(math.cos(math.radians(view))))
    out = []
    for i, sun in enumerate((*SUNS, SUNS[0])):
        channel = SKY if i == len(SUNS) else SUN
        column = water_column(optics, [550.0], sun)
        below = column.below(channel, depth, along, across, RHO)[0, 0]
        leaving = float(column.transmission_nadir[0]) * facet * below
        # per unit beam to factor; the sky's table is already a factor
        out.append(leaving if channel == SKY else math.pi * leaving / math.cos(math.radians(sun)))
    return np.array(out)


def traced_factors(
    water: str, depth: float, view: float, azimuth: float, photons: int
) -> tuple[np.ndarray, np.ndarray]:
    a, b, kind = WATERS[water]
    phase = PARTICLES if kind == "particles" else PURE
    key = (
        7,
        list(WATERS).index(water),
        DEPTHS_M.index(depth),
        VIEWS.index((view, azimuth)),
    )
    got, error = rw.water_leaving(
        rw.Water(a, ((b, phase),), depth),
        SUNS,
        view,
        azimuth,
        photons,
        seeded(*key),
        rw.uniform_bottom(RHO),
    )
    return got[:, 0], error[:, 0]


def check_column(water: str, depth: float, view: float, azimuth: float, photons: int) -> None:
    expected = column_factors(water, depth, view, azimuth)
    got, error = traced_factors(water, depth, view, azimuth, photons)
    z = (expected - got) / error
    allowed = (RELATIVE_NOISY if (water, depth) in NOISY else RELATIVE) * got + ABSOLUTE
    assert np.all(np.abs(z) < 5), (z, expected, got)
    assert np.all(np.abs(expected - got) <= allowed), (expected, got)
    # precise enough to see what the tolerance allows
    assert np.all(2 * error <= allowed), (error, got)


def test_wp84a_column_agrees_quick() -> None:
    check_column("clear", 3.0, 40.0, 0.0, 160_000)


@pytest.mark.slow  # 48 cases, about 25 minutes of processor time on a loaded laptop
@pytest.mark.parametrize(("view", "azimuth"), VIEWS)
@pytest.mark.parametrize("depth", DEPTHS_M)
@pytest.mark.parametrize("water", list(WATERS))
def test_wp84a_column_agrees(water: str, depth: float, view: float, azimuth: float) -> None:
    check_column(water, depth, view, azimuth, 640_000)


# -- the table of sideways spread ---------------------------------------------------------------


def stored() -> dict:
    return json.loads(spread_table.PATH.read_text("utf-8"))


def entry(table: dict, case: str, view: int) -> dict:
    zenith, azimuth = spread_table.VIEWS_DEG[view]
    (found,) = [
        e
        for e in table["entries"]
        if (e["case"], e["view_zenith_deg"], e["view_azimuth_deg"]) == (case, zenith, azimuth)
    ]
    return found


def test_wp84a_spread_table_is_whole() -> None:
    table = stored()
    assert len(table["entries"]) == len(spread_table.CASES) * len(spread_table.VIEWS_DEG)
    assert len({tuple(e["seed"]) for e in table["entries"]}) == len(table["entries"])
    for case in spread_table.CASES:
        for view in range(len(spread_table.VIEWS_DEG)):
            sources = entry(table, case, view)["sources"]
            assert set(sources) == {"sun_30", "sun_40", "sun_60", "sky"}
            for source in sources.values():
                for kind in ("centre", "mean"):
                    for name in ("ratio", "bottom_ratio"):
                        ratio = np.array(source[kind][name]["value"])
                        error = np.array(source[kind][name]["se"])
                        assert np.all(ratio >= 1 - 5 * error)  # sand around can only add light
                        assert np.all(error <= 0.02 * ratio)
                    # a bigger patch keeps more of its contrast (by far more than the noise)
                    assert np.all(np.diff(source[kind]["contrast"]["value"]) > 0)


#: The figures of the scientific review of WP-8.1b (WORK_PACKAGES.md, WP-8.10a): nadir, patch
#: side equal to the depth, "true over column radiance"
REVIEW = {
    "a02_b1_2m": 1.45,
    "clear_5m": 1.35,
    "clear_10m": 1.54,
    "coastal_2m": 1.95,
    "coastal_5m": 2.61,
    "blue_10m": 1.13,
    "pure_5m": 1.01,
}


def test_wp84a_spread_review_figures() -> None:
    """They are the light from the bottom alone at the patch's centre (``bottom_ratio``), sun
    30: the tracer is higher in all seven, by less than 0.13; five within 0.09, coastal water
    0.12 (2 m) and 0.10 (5 m) higher. They cannot be total radiance: at coastal 5 m even sand
    everywhere is less than 2.61 times the dark patch."""
    table = stored()
    side = spread_table.SIDES.index(1.0)
    over = {}
    for case, review in REVIEW.items():
        source = entry(table, case, 0)["sources"]["sun_30"]
        over[case] = source["centre"]["bottom_ratio"]["value"][side] - review
    assert all(0.02 < value < 0.13 for value in over.values()), over
    assert all(value < 0.095 for case, value in over.items() if not case.startswith("coastal"))
    coastal = entry(table, "coastal_5m", 0)["sources"]["sun_30"]
    assert coastal["uniform_sand"]["value"] / coastal["uniform_patch"]["value"] < 2.0


def test_wp84a_spread_table_is_what_the_script_makes() -> None:
    """One cheap entry again with a twentieth of the paths: the stored values within 5
    standard errors of the two together."""
    again = spread_table.spread("pure_5m", 0, photons=32_000)
    kept = entry(stored(), "pure_5m", 0)
    for source in ("sun_30", "sky"):
        new, old = (x["sources"][source] for x in (again, kept))
        for name in ("uniform_patch", "uniform_sand"):
            value, error = (np.array([new[name][k], old[name][k]]) for k in ("value", "se"))
            assert abs(value[0] - value[1]) < 5 * math.hypot(*error)
        new, old = (x["centre"]["radiance"] for x in (new, old))
        difference = np.abs(np.subtract(new["value"], old["value"]))
        assert np.all(difference < 5 * np.hypot(new["se"], old["se"]))


@pytest.mark.slow  # about 10 minutes of processor time
@pytest.mark.parametrize("view", range(len(spread_table.VIEWS_DEG)))
@pytest.mark.parametrize("case", list(spread_table.CASES))
def test_wp84a_spread_table_every_entry(case: str, view: int) -> None:
    """The script again, same seeds: the stored values (6 digits are kept; another system's
    last bits may turn a path)."""
    again = spread_table.spread(case, view)
    kept = entry(stored(), case, view)
    for source, new in again["sources"].items():
        old = kept["sources"][source]
        for kind in ("centre", "mean"):
            assert new[kind]["ratio"]["value"] == pytest.approx(
                old[kind]["ratio"]["value"], rel=2e-3, abs=0
            )
