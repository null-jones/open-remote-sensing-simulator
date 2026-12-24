"""What a run says about its scene's water: its limits, the bands it swallows and where its
constants come from (ADR-0009, WP-8.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from orss.render.optical_constants import NAMED_CONSTANTS
from orss.render.water_clarity import SECCHI_LIMIT_M, Clarity, water_clarity
from orss.render.water_column import WaterOptics
from orss.render.water_document import constituents, document_optics, optics_note
from orss.scene.spec.water import WaterBody
from orss.services.specs.crosscheck import RunBundle

__all__ = [
    "BLACK_SHARE",
    "CLARITY_FORMULA",
    "black_bands_note",
    "clarity_sentence",
    "document_clarity",
    "fluorescence_note",
    "light_from_below",
    "secchi_text",
    "water_brief",
    "water_credit",
    "water_record",
]

BLACK_SHARE = 0.01
"""Water is black in a band where less than this share of the light comes back from under the
surface: from the shallowest bottom and from the water itself (:func:`light_from_below`)."""


WATER_BRIEF = (
    "Water: flat, clear and pure (absorption illustrative below 700 nm), no waves or walls; "
    "the sky on the bottom is that of open water."
)
"""The one short line on what the water leaves out; the renderer's notes say it in full."""

_STUFF_BRIEF = (
    "Water: flat, the same at every depth (parts of its optics are illustrative), no waves, "
    "walls or fluorescence; the sky on the bottom is that of open water."
)
#: the sun of the clarity figures where no sun is known, degrees from the zenith
_ASSUMED_SUN_DEG = 30.0

CLARITY_FORMULA = (
    "Secchi depth Z = ln(|0.14 - Rrs| / 0.013) / (2.5 min Kd) (Lee et al., Remote Sens. "
    "Environ. 169, 139, 2015; constants illustrative, paper not read); Kd = ln(Ed(0)/Ed(z)) / z "
    "with z the depth of 1/e, endlessly deep water under the sun alone, by the solver of the "
    "water column; min Kd over 440 to 670 nm. A Secchi depth of 50 m stands for that or more."
)


def document_clarity(water: WaterBody, sun_zenith_deg: float | None) -> Clarity:
    """``Kd(490)`` and Secchi depth of a document's water (:func:`water_clarity`) under a sun
    at ``sun_zenith_deg``; 30 degrees where none is known, and never below 85."""
    zenith = _ASSUMED_SUN_DEG if sun_zenith_deg is None else min(max(sun_zenith_deg, 0.0), 85.0)
    return water_clarity(document_optics(water), round(zenith, 1))


def secchi_text(secchi_m: float) -> str:
    """A Secchi depth, m, as it is said: two figures below 10 m, and "over 50" at the limit."""
    if secchi_m >= SECCHI_LIMIT_M:
        return f"over {SECCHI_LIMIT_M:.0f}"
    return f"{secchi_m:.2g}" if secchi_m < 10 else f"{secchi_m:.0f}"


def clarity_sentence(water: WaterBody, sun_zenith_deg: float | None) -> str:
    """One sentence with the two numbers a user can check."""
    found = document_clarity(water, sun_zenith_deg)
    return (
        f"Secchi depth {secchi_text(found.secchi_m)} m, Kd(490) {found.kd_490_per_m:.2g} 1/m "
        f"(sun {found.sun_zenith_deg:.0f} deg from the zenith)."
    )


def water_brief(water: WaterBody, sun_zenith_deg: float | None) -> str:
    """The short line of the run's notes: the limits and how clear the water is."""
    base = WATER_BRIEF if constituents(water).empty else _STUFF_BRIEF
    return f"{base} {clarity_sentence(water, sun_zenith_deg)}"


def fluorescence_note(water: WaterBody, bands_nm: Sequence[float]) -> str | None:
    """A warning where a band sits on the fluorescence that is left out, or ``None``."""
    found = constituents(water)
    chlorophyll = found.chlorophyll_mg_m3 + found.cyanobacteria_chlorophyll_mg_m3
    near = [c for c in bands_nm if 640 <= c <= 700]
    if not chlorophyll or not near:
        return None
    return (
        "Water with chlorophyll: no fluorescence is simulated, so the peak near 685 nm that "
        f"real water has is missing ({len(near)} bands from 640 to 700 nm)."
    )


_SAID_BY_THE_BRIEF = (
    "water: flat",
    "water: its absorption below 700 nm",
    "water: the sky on the bottom",
    "water: the sky lights",
    "water: shadows on the light",
    "water: sunlight mirrored",
    "water: polarisation",
)


def other_renderer_notes(issues: Sequence[str]) -> list[str]:
    """The renderer's notes without those that :data:`WATER_BRIEF` stands for."""
    return [text for text in issues if not text.startswith(_SAID_BY_THE_BRIEF)]


def light_from_below(optics: WaterOptics, wavelength_nm: np.ndarray, depth_m: float) -> np.ndarray:
    """Rough share of the light coming back from under the surface, over a bottom that reflects
    all of it: ``t + G (1 - t)`` with ``t = exp(-2 (a + b_b) d)`` and, for the water itself,
    ``G = 0.33 b_b / (a + b_b)`` (Gordon et al., 1975), ``a`` the absorption and ``b_b`` the
    backward scattering (m^-1), ``d`` = ``depth_m`` in metres. An estimate of the order of
    magnitude, to say which bands show nothing; the simulation does not use it."""
    absorption, _, _ = optics.evaluate(wavelength_nm)
    backward = np.zeros_like(absorption)
    for scatterer, b in zip(optics.scatterers, optics.scattering(wavelength_nm), strict=True):
        share = getattr(scatterer.phase, "backscatter_fraction", None)
        backward = backward + b * (0.5 if share is None else share())
    both = absorption + backward
    through = np.exp(-2.0 * both * depth_m)
    glow = 0.33 * backward / np.where(both > 0, both, 1.0)
    out: np.ndarray = through + glow * (1.0 - through)
    return out


def black_bands_note(bundle: RunBundle, optics: WaterOptics | None = None) -> str | None:
    """One sentence on the bands in which nothing comes back from under the water's surface,
    or ``None``. ``optics``: the water's; default: the document's."""
    water = bundle.scene.water
    if water is None:
        return None
    shallowest = min([water.bottom.depth.depth_m, *(z.depth_m for z in water.bottom.zones)])
    centres = np.array(sorted(b.center_nm for b in bundle.sensor.band_table()))
    used = optics or document_optics(water)
    black = light_from_below(used, centres, shallowest) < BLACK_SHARE
    if not black.any():
        return None
    first = int(np.argmax(black))
    if black[first:].all():
        which = f"from {centres[first]:g} nm on"
    else:
        which = f"at {', '.join(f'{c:g}' for c in centres[black][:12])} nm"
        which += " and others" if black.sum() > 12 else ""
    return (
        f"Water is black {which} ({int(black.sum())} of {len(centres)} bands): less than "
        f"{BLACK_SHARE:.0%} of the light comes back from under the surface, from the water "
        f"itself or from even the shallowest bottom ({shallowest:g} m), so only the surface's "
        "reflection is left."
    )


def water_record(water: WaterBody, sun_zenith_deg: float | None = None) -> dict[str, Any]:
    """The run's provenance entry: what the document's preset stood for, and how clear the
    water is under the run's sun."""
    source = NAMED_CONSTANTS["water"]
    clarity = document_clarity(water, sun_zenith_deg)
    return {
        "preset": water.preset,
        "salinity": water.salinity,
        "content": None if water.content is None else water.content.model_dump(mode="json"),
        "optics": optics_note(water),
        "scattering": f"molecular, {water.salinity} water (Morel, 1974)",
        "refractive_index_citation": source.citation,
        "absorption_citation": source.citation,
        "absorption_below_700nm": "illustrative",
        "secchi_m": clarity.secchi_m,
        "kd_490_per_m": clarity.kd_490_per_m,
        "clarity_sun_zenith_deg": clarity.sun_zenith_deg,
        "clarity_method": CLARITY_FORMULA,
    }


def water_credit(water: WaterBody | None = None) -> str:
    """The attribution line of the water's constants."""
    text = (
        f"Refractive index, and absorption from 700 nm, of liquid water: "
        f"{NAMED_CONSTANTS['water'].citation}, from the refractiveindex.info database "
        "(M. N. Polyanskiy, Sci. Data 11, 94, 2024), CC0 1.0. Absorption below 700 nm is an "
        "illustrative value of ORSS, from no measurement. Scattering by the water itself: "
        "A. Morel, in Optical Aspects of Oceanography (Jerlov and Steemann Nielsen, eds), 1974."
    )
    if water is None:
        return text
    found = constituents(water)
    if found.chlorophyll_mg_m3 or found.cyanobacteria_chlorophyll_mg_m3:
        text += (
            " Absorption of algae and cyanobacteria: L. A. Clementson and B. Wojtasiewicz, "
            "Data in Brief 25, 104020 (2019), doi:10.1016/j.dib.2019.104020, CC BY 4.0, "
            "averaged and resampled by ORSS."
        )
    return text
