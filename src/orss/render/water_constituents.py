"""What is in the water: absorption, scattering and phase function of minerals, algae,
cyanobacteria and dissolved organic matter (ADR-0009, section 3; WP-8.5a).

Every coefficient is in m^-1 and everything adds up: ``a = a_water + sum a_i`` and each
constituent that scatters is one :class:`~orss.render.water_column.Scatterer` with its own phase
function. :func:`constituent_optics` puts them on the water's optics. Concentrations are in the
units of their names; 1 mg/L of minerals is 1 g/m^3.

Values that no open source gives are **illustrative** and named by :func:`illustrative_values`;
equations, sources and ranges are in each function and in ``docs/science/physics/water.md``.
The wavelength laws are carried on beyond their ranges (to 4000 nm), where water itself
absorbs nearly everything (over 2 m^-1 from 750 nm); the pigments are 0 beyond 800 nm and keep
their 400 nm value below 400 nm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import RenderError
from orss.render.water_column import Scatterer, WaterOptics, molecular_scattering, pure_water
from orss.render.water_phase import FournierForandPhase, MolecularPhase

__all__ = [
    "BLOOM_A675_M2_MG",
    "CYANOBACTERIA_BACKSCATTER_FRACTION",
    "CYANOBACTERIA_BB_M2_MG",
    "DISSOLVED_SLOPE_PER_NM",
    "MINERAL_BACKSCATTER_FRACTION",
    "Constituents",
    "algae_absorption",
    "algae_backscatter_fraction",
    "algae_scattering",
    "constituent_optics",
    "culture_phycocyanin_ratio",
    "cyanobacteria_absorption",
    "cyanobacteria_packaging",
    "cyanobacteria_scattering",
    "dissolved_absorption",
    "illustrative_values",
    "minerals_absorption",
    "minerals_scattering",
    "particle_phase",
    "phytoplankton_table",
]

FloatArray = NDArray[np.float64]

#: mineral absorption at 443 nm per concentration, m^2 g^-1: illustrative (0.033 to 0.067 are
#: cited elsewhere; mineral dust 0.03 to 1.0, rising with iron, Babin and Stramski 2004)
MINERAL_ABSORPTION_443_M2_G = 0.041
#: Babin et al., J. Geophys. Res. 108 (2003), doi:10.1029/2001JC000882 (+- 0.0013); abstract
MINERAL_SLOPE_PER_NM = 0.0123
#: Babin et al., Limnol. Oceanogr. 48, 843 (2003), coastal waters (1.0 in open ocean)
MINERAL_SCATTERING_555_M2_G = 0.5
#: illustrative: scattering falls as (555 / wavelength)^this
MINERAL_SCATTERING_EXPONENT = 0.5
#: near Petzold's average particle (Ocean Optics Web Book)
MINERAL_BACKSCATTER_FRACTION = 0.018
#: the range that may be set, dimensionless (ADR-0009, section 3)
BACKSCATTER_FRACTION_RANGE = (0.002, 0.05)
#: Matthews and Bernard, Biogeosciences 10, 8139 (2013): 0.0039 to 0.0072 m^2 per mg of
#: chlorophyll-a of vacuolate cyanobacteria at 510 nm; the middle
CYANOBACTERIA_BB_M2_MG = 0.0055
#: illustrative, as is the flat spectrum of their backscattering
CYANOBACTERIA_BACKSCATTER_FRACTION = 0.03
#: a*(675), m^2 per mg of chlorophyll-a, of bloom-forming cyanobacteria, from Wojtasiewicz and
#: Ston-Egiert, J. Appl. Phycol. 28, 2299 (2016), doi:10.1007/s10811-015-0774-3, CC BY 4.0.
#: Their own cultures (table 2): Aphanizomenon, Microcystis, Anabaena, Nostoc, Nodularia; then
#: those they cite (table 9): Aphanizomenon, Anabaena, Nodularia (Subramaniam et al., 1999) and
#: Trichodesmium.
BLOOM_A675_M2_MG = (0.021, 0.022, 0.019, 0.016, 0.014, 0.017, 0.016, 0.014, 0.0192)
#: Yacobi et al., Limnol. Oceanogr. Methods 13, 157 (2015), m^2 per mg of phycocyanin at 625 nm
#: (above 10 mg m^-3); abstract
PHYCOCYANIN_625_M2_MG = 0.007
#: illustrative: a bell of this half width at half height, nm
PHYCOCYANIN_HALF_WIDTH_NM = 25.0
#: Babin et al. (2003), +- 0.0020 nm^-1; abstract
DISSOLVED_SLOPE_PER_NM = 0.0176

_TABLE = "water_data/phytoplankton_absorption.csv"


@dataclass(frozen=True)
class Constituents:
    """What is in one water.

    Attributes:
        minerals_mg_l: suspended minerals, mg/L.
        chlorophyll_mg_m3: chlorophyll-a of the algae (not cyanobacteria), mg/m^3.
        cyanobacteria_chlorophyll_mg_m3: chlorophyll-a of the cyanobacteria, mg/m^3.
        phycocyanin_mg_m3: their phycocyanin, mg/m^3; None: as the measured culture has for
            that chlorophyll.
        dissolved_440_per_m: absorption of coloured dissolved organic matter at 440 nm, m^-1.
        minerals_backscatter_fraction: ``bb / b`` of the minerals.
    """

    minerals_mg_l: float = 0.0
    chlorophyll_mg_m3: float = 0.0
    cyanobacteria_chlorophyll_mg_m3: float = 0.0
    phycocyanin_mg_m3: float | None = None
    dissolved_440_per_m: float = 0.0
    minerals_backscatter_fraction: float = MINERAL_BACKSCATTER_FRACTION

    def __post_init__(self) -> None:
        for name in (
            "minerals_mg_l",
            "chlorophyll_mg_m3",
            "cyanobacteria_chlorophyll_mg_m3",
            "dissolved_440_per_m",
            "phycocyanin_mg_m3",
        ):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise RenderError(f"water constituents: {name} must be a finite number >= 0")
        low, high = BACKSCATTER_FRACTION_RANGE
        if not low <= self.minerals_backscatter_fraction <= high:
            raise RenderError(
                f"water constituents: minerals_backscatter_fraction must be in [{low}, {high}]"
            )

    @property
    def empty(self) -> bool:
        """Whether there is nothing in the water but water."""
        return not (
            self.minerals_mg_l
            or self.chlorophyll_mg_m3
            or self.cyanobacteria_chlorophyll_mg_m3
            or self.phycocyanin_mg_m3
            or self.dissolved_440_per_m
        )


@lru_cache(maxsize=1)
def phytoplankton_table() -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """``(wavelength_nm, algae a*, its standard deviation between cultures, cyanobacteria
    a*)``, the last three in m^2 per mg of chlorophyll-a, 400 to 800 nm every 2 nm.

    Measured absorption of living cultures: Clementson and Wojtasiewicz, Data in Brief 25,
    104020 (2019), CC BY 4.0; built by ``scripts/water_tables.py`` (see its docstring). The
    algae are a mean over six classes of marine cultures, the cyanobacteria one culture
    (*Synechococcus* CS-94).
    """
    text = (files("orss.render") / _TABLE).read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line[:1].isdigit()]
    values = np.array([line.split(",") for line in rows], np.float64).T
    for column in values:
        column.flags.writeable = False
    return values[0], values[1], values[2], values[3]


def _wavelengths(wavelength_nm: ArrayLike) -> FloatArray:
    return np.asarray(wavelength_nm, np.float64)


def _pigment(wavelength_nm: ArrayLike, column: int) -> FloatArray:
    table = phytoplankton_table()
    out: FloatArray = np.interp(
        _wavelengths(wavelength_nm), table[0], table[column], right=0.0
    )  # below 400 nm: the value at 400 nm
    return out


def minerals_absorption(wavelength_nm: ArrayLike, minerals_mg_l: float) -> FloatArray:
    """Absorption by suspended minerals, m^-1::

        a = 0.041 minerals exp(-0.0123 (wavelength_nm - 443))

    ``minerals_mg_l`` in mg/L (= g/m^3). The slope is Babin et al. (2003), fitted 380 to 730 nm
    on coastal waters; the 0.041 m^2 g^-1 is illustrative and depends on the kind of mineral.
    """
    shape = np.exp(-MINERAL_SLOPE_PER_NM * (_wavelengths(wavelength_nm) - 443.0))
    out: FloatArray = MINERAL_ABSORPTION_443_M2_G * minerals_mg_l * shape
    return out


def minerals_scattering(wavelength_nm: ArrayLike, minerals_mg_l: float) -> FloatArray:
    """Scattering by suspended minerals, m^-1::

        b = 0.5 minerals (555 / wavelength_nm)^0.5

    0.5 m^2 g^-1 at 555 nm is Babin et al. (2003), coastal waters; the fall with wavelength is
    illustrative. Phase function: Fournier and Forand, ``bb / b`` 0.018 unless set.
    """
    shape = (555.0 / _wavelengths(wavelength_nm)) ** MINERAL_SCATTERING_EXPONENT
    out: FloatArray = MINERAL_SCATTERING_555_M2_G * minerals_mg_l * shape
    return out


def algae_absorption(wavelength_nm: ArrayLike, chlorophyll_mg_m3: float) -> FloatArray:
    """Absorption by algae, m^-1: ``a = chlorophyll a*(wavelength)``, with ``a*`` of
    :func:`phytoplankton_table` (400 to 800 nm; 0 beyond, the 400 nm value below).

    ``chlorophyll_mg_m3`` is chlorophyll-a in mg/m^3. ``a*`` does not change with the
    concentration; in natural water it falls as cells grow larger and fuller (Bricaud et al.,
    1995: 0.18 to 0.01 m^2 mg^-1 at the blue peak).
    """
    out: FloatArray = chlorophyll_mg_m3 * _pigment(wavelength_nm, 1)
    return out


def algae_scattering(wavelength_nm: ArrayLike, chlorophyll_mg_m3: float) -> FloatArray:
    """Scattering by algae and what comes with them, m^-1 (Morel et al., 2002, as given in the
    Ocean Optics Web Book)::

        b = 0.416 C^0.766 (wavelength_nm / 550)^nu,   nu = 0.5 (log10 C - 0.3)

    for ``C`` (chlorophyll-a, mg/m^3) from 0.02 to 2; ``nu`` = 0 above 2 and that of 0.02
    below. Fitted to ocean water; carried on above its range.
    """
    wavelength = _wavelengths(wavelength_nm)
    if chlorophyll_mg_m3 <= 0:
        return np.zeros_like(wavelength)
    c = chlorophyll_mg_m3
    nu = 0.0 if c >= 2.0 else 0.5 * (math.log10(max(c, 0.02)) - 0.3)
    out: FloatArray = 0.416 * c**0.766 * (wavelength / 550.0) ** nu
    return out


def algae_backscatter_fraction(chlorophyll_mg_m3: float) -> float:
    """``bb / b`` of algae, dimensionless: ``0.01 (0.78 - 0.42 log10 C)`` (Ulloa et al., 1994),
    ``C`` in mg/m^3, not below 0.0019 (the large particles of Morel et al., 2002; the bound is
    our choice) nor above 0.05."""
    c = max(chlorophyll_mg_m3, 1e-3)
    return min(max(0.01 * (0.78 - 0.42 * math.log10(c)), 0.0019), 0.05)


def _bell(wavelength_nm: ArrayLike) -> FloatArray:
    offset = (_wavelengths(wavelength_nm) - 625.0) / PHYCOCYANIN_HALF_WIDTH_NM
    out: FloatArray = np.exp(-math.log(2.0) * offset**2)
    return out


@lru_cache(maxsize=1)
def cyanobacteria_packaging() -> float:
    """The factor ``k`` by which the measured cyanobacteria's ``a*`` is weakened: the mean
    ``a*(675)`` of bloom-forming cyanobacteria, :data:`BLOOM_A675_M2_MG`, over the culture's
    ``a*`` at its red chlorophyll peak, 676 nm: 0.53 (0.42 to 0.66 between the genera).

    The culture is *Synechococcus*, single cells about 1 um across and without gas vacuoles,
    which absorb almost as strongly per chlorophyll as pigment in solution (0.033 m^2 mg^-1).
    Bloom-forming cyanobacteria live in colonies and filaments that shade their own pigment.
    The culture gives the colour and the share of the pigments, the measurements the strength.
    """
    culture = float(_pigment(np.array([676.0]), 3)[0])
    return sum(BLOOM_A675_M2_MG) / len(BLOOM_A675_M2_MG) / culture


@lru_cache(maxsize=1)
def culture_phycocyanin_ratio() -> float:
    """Phycocyanin per chlorophyll-a (mg per mg) of the measured cyanobacteria, **estimated**:
    what their ``a*`` at 625 nm has beyond that of the algae scaled to the same 675 nm peak,
    divided by 0.007 m^2 mg^-1 (Yacobi et al., 2015). The culture's pigment was not measured."""
    at = np.array([625.0, 675.0])
    cyano, algae = _pigment(at, 3), _pigment(at, 1)
    extra = cyano[0] - algae[0] * cyano[1] / algae[1]
    return float(cyanobacteria_packaging() * extra / PHYCOCYANIN_625_M2_MG)


def cyanobacteria_absorption(
    wavelength_nm: ArrayLike, chlorophyll_mg_m3: float, phycocyanin_mg_m3: float | None = None
) -> FloatArray:
    """Absorption by cyanobacteria, m^-1::

        a = C k a*_culture(wavelength) + (P - r C) 0.007 g(wavelength)
        g = exp(-ln 2 ((wavelength - 625) / 25)^2)

    ``C`` chlorophyll-a and ``P`` phycocyanin, mg/m^3; ``k``
    :func:`cyanobacteria_packaging`, ``r`` :func:`culture_phycocyanin_ratio`. ``a*_culture`` is
    *Synechococcus* CS-94 of :func:`phytoplankton_table`, phycocyanin peak at 624 nm: without
    ``phycocyanin_mg_m3`` (None) the water has the culture's own pigments, ``P = r C``. Changing
    ``P`` adds or takes away a bell at 625 nm (Yacobi et al., 2015; the shape is illustrative).
    """
    each = cyanobacteria_packaging() * _pigment(wavelength_nm, 3)
    out: FloatArray = chlorophyll_mg_m3 * each
    if phycocyanin_mg_m3 is not None:
        extra = phycocyanin_mg_m3 - culture_phycocyanin_ratio() * chlorophyll_mg_m3
        out = np.maximum(out + extra * PHYCOCYANIN_625_M2_MG * _bell(wavelength_nm), 0.0)
    return out


def cyanobacteria_scattering(wavelength_nm: ArrayLike, chlorophyll_mg_m3: float) -> FloatArray:
    """Scattering by cyanobacteria with gas vacuoles, m^-1: ``b = bb / 0.03`` with the backward
    part ``bb = 0.0055 C``, ``C`` chlorophyll-a in mg/m^3 (Matthews and Bernard, 2013, at 510 nm,
    middle of 0.0039 to 0.0072). The flat spectrum and the fraction 0.03 are illustrative. The
    vacuoles make them scatter backwards far more than algae do."""
    each = CYANOBACTERIA_BB_M2_MG / CYANOBACTERIA_BACKSCATTER_FRACTION
    return np.full_like(_wavelengths(wavelength_nm), each * chlorophyll_mg_m3)


def dissolved_absorption(
    wavelength_nm: ArrayLike,
    dissolved_440_per_m: float,
    slope_per_nm: float = DISSOLVED_SLOPE_PER_NM,
) -> FloatArray:
    """Absorption by coloured dissolved organic matter, m^-1::

        a = a440 exp(-slope (wavelength_nm - 440))

    ``a440`` in m^-1; slope 0.0176 +- 0.0020 nm^-1 (Babin et al., 2003, coastal water). It does
    not scatter."""
    shape = np.exp(-slope_per_nm * (_wavelengths(wavelength_nm) - 440.0))
    out: FloatArray = dissolved_440_per_m * shape
    return out


@lru_cache(maxsize=32)
def particle_phase(backscatter_fraction: float) -> FournierForandPhase:
    """Fournier and Forand's phase function with this ``bb / b``: its size slope is held at
    3.5835 (that of the fit to Petzold's average particle) and the particles' index is found by
    bisection. ``backscatter_fraction`` from 0.001 to 0.07."""
    if not 0.001 <= backscatter_fraction <= 0.07:
        raise RenderError("particle phase function: backscatter_fraction from 0.001 to 0.07")
    low, high = 1.005, 1.4
    for _ in range(50):
        middle = 0.5 * (low + high)
        if FournierForandPhase(middle).backscatter_fraction() < backscatter_fraction:
            low = middle
        else:
            high = middle
    return FournierForandPhase(round(0.5 * (low + high), 9))


@lru_cache(maxsize=1)
def _grid() -> FloatArray:
    """The pure water's wavelengths with every 2 nm from 350 to 800, where the pigments are and
    the laws of the particles and dissolved matter are steep."""
    base = pure_water(None).wavelength_nm
    out: FloatArray = np.union1d(base, np.arange(350.0, 801.0, 2.0))
    out.flags.writeable = False
    return out


def constituent_optics(
    content: Constituents, salinity: Literal["fresh", "sea"] = "fresh"
) -> WaterOptics:
    """The optics of water with ``content`` in it; with nothing in it, the very
    :func:`~orss.render.water_column.pure_water` of ``salinity``.

    Absorption and scattering add up; the surface's ``n`` and ``k`` are pure water's. The salt of
    sea water is in the scattering of its molecules (once). Raman scattering and fluorescence
    are left out.
    """
    water = pure_water(salinity)
    if content.empty:
        return water
    grid = _grid()
    absorption, n, k = pure_water(None).evaluate(grid)
    a = absorption + (
        minerals_absorption(grid, content.minerals_mg_l)
        + algae_absorption(grid, content.chlorophyll_mg_m3)
        + cyanobacteria_absorption(
            grid, content.cyanobacteria_chlorophyll_mg_m3, content.phycocyanin_mg_m3
        )
        + dissolved_absorption(grid, content.dissolved_440_per_m)
    )
    scatterers = [Scatterer(molecular_scattering(grid, salinity), MolecularPhase())]
    if content.minerals_mg_l > 0:
        scatterers.append(
            Scatterer(
                minerals_scattering(grid, content.minerals_mg_l),
                particle_phase(content.minerals_backscatter_fraction),
            )
        )
    if content.chlorophyll_mg_m3 > 0:
        fraction = algae_backscatter_fraction(content.chlorophyll_mg_m3)
        scatterers.append(
            Scatterer(algae_scattering(grid, content.chlorophyll_mg_m3), particle_phase(fraction))
        )
    if content.cyanobacteria_chlorophyll_mg_m3 > 0:
        scatterers.append(
            Scatterer(
                cyanobacteria_scattering(grid, content.cyanobacteria_chlorophyll_mg_m3),
                particle_phase(CYANOBACTERIA_BACKSCATTER_FRACTION),
            )
        )
    return WaterOptics(
        grid, a, n, k, tuple(scatterers), illustrative_below_nm=water.illustrative_below_nm
    )


def illustrative_values(content: Constituents) -> tuple[str, ...]:
    """The illustrative values that the optics of ``content`` rest on, beside pure water's
    absorption below 700 nm."""
    found = []
    if content.minerals_mg_l > 0:
        found.append("minerals' absorption strength and the colour of their scattering")
    if content.cyanobacteria_chlorophyll_mg_m3 > 0 or content.phycocyanin_mg_m3:
        found.append("cyanobacteria's backscattering fraction and its flat colour")
    if content.phycocyanin_mg_m3 is not None:
        found.append("the shape of phycocyanin's absorption and the culture's share of it")
    return tuple(found)
