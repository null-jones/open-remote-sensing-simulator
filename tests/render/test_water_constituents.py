"""WP-8.5a: what is in the water (ADR-0009, section 3), against published ranges and relations.

The comparisons with measured waters (GLORIA) are in ``test_water_gloria.py``.
"""

from __future__ import annotations

import hashlib
import math
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
from scripts.water_tables import table

from orss.errors import RenderError
from orss.render import water_constituents as wc
from orss.render.fresnel import fresnel_reflectance
from orss.render.water_clarity import diffuse_attenuation, water_clarity
from orss.render.water_column import WaterOptics, molecular_scattering, pure_water
from orss.render.water_solver import SolverSettings, underwater_fields

#: the grid of the figures: 8 directions, within 1 % of 16 for irradiance and the nadir
COARSE = SolverSettings(nodes=8, modes=1, thin_tau=1e-6)
#: the digests of pure water before this package (commit 0c465965), made on macOS arm64
PURE = {
    "fresh": "e2100e889c8394b5f4a833a18a00c2c16c8c7548e45e244c2ba286b8a6f1b61c",
    "sea": "218a01920a9b9a0862909ad406e9e34621a6a8cee40a8a562b180d9e58b22791",
}
WL = np.arange(400.0, 901.0, 10.0)
#: of water_data/phytoplankton_absorption.csv, as scripts/water_tables.py made it
TABLE_SHA256 = "4d893a4a439ece23f44330e12172e0970665b32123307e99921af823698637d7"


def reflectance(
    optics: WaterOptics, wavelength_nm: np.ndarray, sun_deg: float = 30.0
) -> np.ndarray:
    """Remote sensing reflectance, sr^-1: water-leaving radiance straight up over the
    irradiance on the surface, endlessly deep water, sun alone."""
    _, _, lu = underwater_fields(optics, wavelength_nm, sun_deg, 0.0, 400.0, 0.0, COARSE)
    _, n, k = optics.evaluate(wavelength_nm)
    above = (1.0 - fresnel_reflectance(1.0, n, k)) / n**2
    return above * lu / math.cos(math.radians(sun_deg))


def optics(salinity: str = "fresh", **content: float) -> WaterOptics:
    return wc.constituent_optics(wc.Constituents(**content), salinity)  # type: ignore[arg-type]


# ---------------------------------------------------------------- adding up


@pytest.mark.parametrize("salinity", ["fresh", "sea"])
def test_nothing_in_the_water_is_pure_water(salinity: str) -> None:
    empty = optics(salinity, phycocyanin_mg_m3=0.0)
    assert empty is pure_water(salinity)  # type: ignore[arg-type]
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert empty.digest() == PURE[salinity]


def test_absorption_and_scattering_add_up() -> None:
    parts = {
        "minerals_mg_l": 7.0,
        "chlorophyll_mg_m3": 12.0,
        "cyanobacteria_chlorophyll_mg_m3": 30.0,
        "dissolved_440_per_m": 0.9,
    }
    together = optics(**parts)
    grid = together.wavelength_nm
    water_a = pure_water(None).evaluate(grid)[0]
    water_b = molecular_scattering(grid, "fresh")
    a = together.evaluate(grid)[0] - water_a
    b = together.scattering(grid).sum(axis=0) - water_b
    alone = [optics(**{name: value}) for name, value in parts.items()]
    # 1e-9: the water's own absorption, up to 10^4 m^-1 in the infrared, is taken away, which
    # leaves rounding of about 10^-12
    assert a == pytest.approx(sum(o.evaluate(grid)[0] - water_a for o in alone), abs=1e-9)
    assert b == pytest.approx(
        sum(o.scattering(grid).sum(axis=0) - water_b for o in alone), rel=1e-12, abs=1e-15
    )
    # one scatterer for the molecules and one for each particle, each with its phase function
    assert len(together.scatterers) == 4
    # the salt is in the molecules' scattering once: sea less fresh is the same with and
    # without particles (Morel, 1974: 30 % more)
    sea = optics("sea", **parts).scattering(grid).sum(axis=0)
    assert sea - together.scattering(grid).sum(axis=0) == pytest.approx(0.3 * water_b, rel=1e-9)


def test_the_order_of_what_is_in_the_water_does_not_matter() -> None:
    one = wc.Constituents(minerals_mg_l=3.0, chlorophyll_mg_m3=5.0, dissolved_440_per_m=1.0)
    other = wc.Constituents(dissolved_440_per_m=1.0, chlorophyll_mg_m3=5.0, minerals_mg_l=3.0)
    assert wc.constituent_optics(one).digest() == wc.constituent_optics(other).digest()


def test_minerals_are_per_milligram_a_litre_not_per_microgram() -> None:
    # 1 mg/L is 1 g/m^3: 0.5 m^2/g of scattering at 555 nm is 0.5 m^-1
    assert wc.minerals_scattering(555.0, 1.0) == pytest.approx(0.5)
    assert wc.minerals_absorption(443.0, 1.0) == pytest.approx(0.041)


# ---------------------------------------------------------------- published ranges


def test_backscattering_fractions_are_those_published() -> None:
    # Petzold's average particle 0.018 (Ocean Optics Web Book); phytoplankton 0.002 to 0.02
    # (Ulloa et al., 1994; Morel et al., 2002, as given there)
    assert wc.particle_phase(0.018).backscatter_fraction() == pytest.approx(0.018, abs=1e-6)
    for c in (0.05, 1.0, 10.0, 100.0, 1000.0):
        fraction = wc.algae_backscatter_fraction(c)
        assert 0.0019 <= fraction <= 0.02
        assert wc.particle_phase(fraction).backscatter_fraction() == pytest.approx(
            fraction, abs=1e-6
        )
    with pytest.raises(RenderError):
        wc.particle_phase(0.2)


def test_cyanobacteria_backscatter_within_matthews_and_bernard() -> None:
    water = optics(cyanobacteria_chlorophyll_mg_m3=60.0)
    particle = water.scatterers[-1]
    bb = particle.phase.backscatter_fraction() * np.interp(
        510.0, water.wavelength_nm, particle.b_per_m
    )  # type: ignore[union-attr]
    # 0.0039 to 0.0072 m^2 per mg chlorophyll-a at 510 nm (Biogeosciences 10, 8139, 2013)
    assert 0.0039 * 60 <= bb <= 0.0072 * 60


def test_specific_absorption_within_published_ranges() -> None:
    # Bricaud et al. (1995): 0.01 to 0.18 m^2/mg at the blue peak, natural phytoplankton
    for c in (1.0, 20.0):
        algae = wc.algae_absorption(440.0, c) / c
        cyano = wc.cyanobacteria_absorption(440.0, c) / c
        assert 0.01 < algae < 0.18
        assert 0.01 < cyano < 0.18
        # the red peak of chlorophyll: 0.008 to 0.035 m^2/mg (cultures of the source; the
        # natural blooms' usual 0.014 to 0.02)
        assert 0.008 < wc.algae_absorption(676.0, c) / c < 0.035
        assert 0.008 < wc.cyanobacteria_absorption(676.0, c) / c < 0.035


def test_slopes_are_those_of_babin() -> None:
    # Babin et al. (2003): dissolved 0.0176 +- 0.0020, non-algal particles 0.0123 +- 0.0013
    at = np.array([420.0, 620.0])
    for values, slope, spread in (
        (wc.dissolved_absorption(at, 1.0), 0.0176, 0.0020),
        (wc.minerals_absorption(at, 1.0), 0.0123, 0.0013),
    ):
        found = math.log(values[0] / values[1]) / 200.0
        assert abs(found - slope) <= spread


def test_phycocyanin_sets_the_height_of_its_peak() -> None:
    ratio = wc.culture_phycocyanin_ratio()
    # natural cyanobacteria hold about 0.5 to 3 mg phycocyanin per mg chlorophyll-a
    assert 0.5 < ratio < 3.0
    at = np.array([625.0, 440.0])
    own = wc.cyanobacteria_absorption(at, 10.0)
    assert wc.cyanobacteria_absorption(at, 10.0, ratio * 10) == pytest.approx(own, rel=1e-6)
    more = wc.cyanobacteria_absorption(at, 10.0, ratio * 10 + 100)
    # Yacobi et al. (2015): 0.007 m^2/mg of phycocyanin at 625 nm
    assert more[0] - own[0] == pytest.approx(100 * 0.007, rel=1e-6)
    assert more[1] == pytest.approx(own[1], rel=1e-6)
    wavelength = np.arange(400.0, 801.0, 2.0)
    assert np.all(wc.cyanobacteria_absorption(wavelength, 10.0, 0.0) >= 0)


@pytest.mark.parametrize("chlorophyll", [20.0, 50.0, 100.0])
def test_a_bloom_has_the_trough_of_phycocyanin_and_the_peak_in_the_red_edge(
    chlorophyll: float,
) -> None:
    wavelength = np.arange(580.0, 741.0, 2.0)
    spectrum = reflectance(optics(cyanobacteria_chlorophyll_mg_m3=chlorophyll), wavelength)
    troughs = wavelength[1:-1][(np.diff(spectrum)[:-1] < 0) & (np.diff(spectrum)[1:] > 0)]
    assert any(620 <= w <= 630 for w in troughs), troughs
    window = (wavelength >= 686) & (wavelength <= 730)
    assert 696 <= wavelength[window][spectrum[window].argmax()] <= 712
    # algae alone have no phycocyanin: no trough there (chlorophyll c leaves one near 634)
    plain = reflectance(optics(chlorophyll_mg_m3=chlorophyll), wavelength)
    troughs = wavelength[1:-1][(np.diff(plain)[:-1] < 0) & (np.diff(plain)[1:] > 0)]
    assert not any(620 <= w <= 630 for w in troughs), troughs


def test_the_red_edge_ratio_rises_with_the_bloom() -> None:
    at = np.array([665.0, 705.0])
    ratios = []
    for c in (5, 10, 20, 50, 100, 200):
        red, edge = reflectance(optics(cyanobacteria_chlorophyll_mg_m3=c), at)
        ratios.append(edge / red)
    assert np.all(np.diff(ratios) > 0.05), ratios


# ---------------------------------------------------------------- clarity


@pytest.mark.parametrize("chlorophyll", [0.1, 0.5, 1.0])
def test_kd_of_what_is_in_clear_sea_against_morel(chlorophyll: float) -> None:
    # Morel and Maritorena (2001), case 1 waters: Kd(490) = 0.0166 + 0.07242 C^0.68955. Only the
    # second part is compared: ours is Kd less that of the water alone (whose own error, 0.026
    # against 0.0166, would hide the other). a(440) of dissolved matter = 0.2 a_algae(440).
    dissolved = 0.2 * float(wc.algae_absorption(440.0, chlorophyll))
    water = optics("sea", chlorophyll_mg_m3=chlorophyll, dissolved_440_per_m=dissolved)
    part = (
        diffuse_attenuation(water, 490.0, 30.0)[0]
        - diffuse_attenuation(optics("sea"), 490.0, 30.0)[0]
    )
    # too low by half or more, as the physics page says: the sea's algae come with other
    # particles and more dissolved matter, which a document has to name
    assert 0.3 < part / (0.07242 * chlorophyll**0.68955) < 0.7


@pytest.mark.parametrize(
    "content",
    [
        {"chlorophyll_mg_m3": 0.1, "dissolved_440_per_m": 0.01},
        {"chlorophyll_mg_m3": 1.0, "minerals_mg_l": 1.0, "dissolved_440_per_m": 0.1},
        {"chlorophyll_mg_m3": 25.0, "minerals_mg_l": 3.0, "dissolved_440_per_m": 0.8},
        {"minerals_mg_l": 50.0, "chlorophyll_mg_m3": 5.0, "dissolved_440_per_m": 1.0},
        {"cyanobacteria_chlorophyll_mg_m3": 100.0, "minerals_mg_l": 5.0},
        {"dissolved_440_per_m": 8.0, "chlorophyll_mg_m3": 3.0, "minerals_mg_l": 1.0},
    ],
)
def test_secchi_depth_follows_the_rule_of_poole_and_atkins(content: dict[str, float]) -> None:
    # Independent of the formula used: Z K = 1.7 (Poole and Atkins, 1929), with K the
    # attenuation of broad light between the surface and Z. Published values of Z K run from
    # about 1.44 (turbid water, Holmes 1970) to 2.3: tolerance 1.1 to 2.3.
    water = optics(**content)
    secchi = water_clarity(water, 30.0).secchi_m
    wavelength = np.arange(400.0, 701.0, 10.0)

    def light(depth: float) -> float:
        ed, _, _ = underwater_fields(water, wavelength, 30.0, depth, 20 * secchi, 0.0, COARSE)
        return float(ed.sum())

    k = math.log(light(0.0) / light(secchi)) / secchi
    assert 1.1 < secchi * k < 2.3


def test_clarity_falls_as_water_gets_cloudier() -> None:
    clear = water_clarity(optics(), 30.0)
    cloudy = water_clarity(optics(minerals_mg_l=10.0), 30.0)
    muddy = water_clarity(optics(minerals_mg_l=100.0), 30.0)
    assert clear.secchi_m > 5 * cloudy.secchi_m > 5 * muddy.secchi_m
    assert clear.kd_490_per_m < cloudy.kd_490_per_m < muddy.kd_490_per_m
    assert water_clarity(optics(), 30.0) is clear  # kept


# ---------------------------------------------------------------- refusals and the table


@pytest.mark.parametrize(
    "bad",
    [
        {"minerals_mg_l": -1.0},
        {"chlorophyll_mg_m3": float("nan")},
        {"minerals_backscatter_fraction": 0.5},
    ],
)
def test_bad_amounts_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(RenderError):
        wc.Constituents(**bad)


def test_illustrative_values_are_named() -> None:
    assert wc.illustrative_values(wc.Constituents()) == ()
    named = wc.illustrative_values(
        wc.Constituents(
            minerals_mg_l=1.0, cyanobacteria_chlorophyll_mg_m3=1.0, phycocyanin_mg_m3=2.0
        )
    )
    assert len(named) == 3


def test_above_the_pigments_range_only_water_and_particles_are_left() -> None:
    assert wc.algae_absorption(900.0, 50.0) == 0.0
    assert wc.cyanobacteria_absorption(900.0, 50.0) == 0.0
    assert wc.algae_absorption(360.0, 1.0) == wc.algae_absorption(400.0, 1.0)


@pytest.mark.external
def test_the_shipped_table_is_the_one_the_script_makes_from_the_source() -> None:
    import os

    root = os.environ.get("ORSS_WATER_DATA")
    if not root:
        pytest.skip("set ORSS_WATER_DATA to the folder of the water data")
    mean, spread, cyano = table(Path(root) / "clementson" / "mmc1.xlsx")
    wavelength, algae, std, shipped = wc.phytoplankton_table()
    assert wavelength.size == 201
    assert algae == pytest.approx(mean, abs=1e-6)
    assert std == pytest.approx(spread, abs=1e-6)
    assert shipped == pytest.approx(cyano, abs=1e-6)


# ---------------------------------------------------------------- what a slip would change


def particle(water: WaterOptics) -> tuple[float, np.ndarray]:
    """``(bb / b, b)`` of the one particle in ``water``; ``b`` on its wavelengths."""
    assert len(water.scatterers) == 2
    one = water.scatterers[-1]
    return one.phase.backscatter_fraction(), one.b_per_m  # type: ignore[union-attr]


def at(water: WaterOptics, values: np.ndarray, wavelength_nm: float) -> float:
    return float(np.interp(wavelength_nm, water.wavelength_nm, values))


def test_algae_backscatter_less_the_more_there_is_of_them() -> None:
    # Ulloa et al. (1994): 0.01 (0.78 - 0.42 log10 C)
    for c, expected in ((1.0, 0.0078), (10.0, 0.0036)):
        assert particle(optics(chlorophyll_mg_m3=c))[0] == pytest.approx(expected, abs=2e-6)


def test_algae_scatter_as_morel_says() -> None:
    # Morel et al. (2002): b = 0.416 C^0.766 (wl / 550)^nu, nu = 0.5 (log10 C - 0.3) below 2
    for c in (1.0, 10.0):
        water = optics(chlorophyll_mg_m3=c)
        assert at(water, particle(water)[1], 550.0) == pytest.approx(0.416 * c**0.766, rel=1e-4)
    water = optics(chlorophyll_mg_m3=0.1)
    b = particle(water)[1]
    ratio = at(water, b, 440.0) / at(water, b, 660.0)
    assert ratio == pytest.approx((440 / 660) ** -0.65, rel=1e-3)  # more in the blue
    water = optics(chlorophyll_mg_m3=10.0)
    b = particle(water)[1]
    assert at(water, b, 440.0) == pytest.approx(at(water, b, 660.0), rel=1e-12)


def test_minerals_scatter_as_the_square_root_of_one_over_the_wavelength() -> None:
    water = optics(minerals_mg_l=10.0)
    b = particle(water)[1]
    assert at(water, b, 440.0) / at(water, b, 660.0) == pytest.approx(1.5**0.5, rel=1e-4)


@pytest.mark.parametrize(("wavelength", "slope_nm"), [(440.0, 0.0), (412.0, 28.0), (351.0, 89.0)])
def test_dissolved_matter_is_given_at_440_nm(wavelength: float, slope_nm: float) -> None:
    water = optics(dissolved_440_per_m=2.0)
    added = water.evaluate(wavelength)[0] - pure_water(None).evaluate(wavelength)[0]
    # 1e-3: read between nodes 2 nm apart, down to 350 nm
    assert float(added) == pytest.approx(2.0 * math.exp(0.0176 * slope_nm), rel=1e-3)


def test_cyanobacteria_absorb_at_675_nm_as_bloom_forming_ones_do() -> None:
    # Wojtasiewicz and Ston-Egiert (2016), m^2 per mg: their five bloom formers, then the four
    # values they cite
    measured = [0.022, 0.021, 0.019, 0.016, 0.014, 0.017, 0.016, 0.014, 0.0192]
    assert float(wc.cyanobacteria_absorption(676.0, 1.0)) == pytest.approx(
        sum(measured) / len(measured), rel=1e-6, abs=0
    )
    assert wc.cyanobacteria_packaging() == pytest.approx(0.53, abs=0.005)


def test_kd_is_at_490_nm() -> None:
    # brown water only absorbs, so Kd is close to a / cos(sun under water) (Gordon, 1989):
    # 3.6 at 490 nm and 4.3 at 480
    absorbed = 8.0 * math.exp(-0.0176 * 50) + float(pure_water(None).evaluate(490.0)[0])
    under = math.cos(math.asin(0.5 / 1.34))
    found = water_clarity(optics(dissolved_440_per_m=8.0), 30.0)
    assert found.kd_490_per_m == pytest.approx(absorbed / under, rel=0.05, abs=0)


def test_a_low_sun_makes_the_light_fade_faster() -> None:
    water = optics(dissolved_440_per_m=8.0)
    high, low = water_clarity(water, 0.0), water_clarity(water, 70.0)
    # the light's path is 1 / cos of the refracted angle longer: 1.40
    longer = 1.0 / math.cos(math.asin(math.sin(math.radians(70.0)) / 1.34))
    assert low.kd_490_per_m / high.kd_490_per_m == pytest.approx(longer, rel=0.05, abs=0)
    assert low.secchi_m < 0.85 * high.secchi_m


def test_a_secchi_depth_is_looked_for_from_440_nm_and_up_to_50_m() -> None:
    clear = water_clarity(optics(), 30.0)
    assert clear.secchi_m == 50.0
    assert clear.secchi_nm >= 440


def test_the_shipped_table_has_not_changed() -> None:
    path = Path(wc.__file__).parent / "water_data" / "phytoplankton_absorption.csv"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == TABLE_SHA256
