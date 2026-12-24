"""What a run says about its scene's water: its limits, the bands it swallows and where its
constants come from (ADR-0009, WP-8.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from orss.render.optical_constants import NAMED_CONSTANTS
from orss.render.water_column import WaterOptics, pure_water
from orss.render.water_document import OPTICS_NOTE
from orss.scene.spec.water import WaterBody
from orss.services.specs.crosscheck import RunBundle

__all__ = [
    "BLACK_SHARE",
    "black_bands_note",
    "light_from_below",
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
    or ``None``. ``optics``: the water's (a document's water is :func:`pure_water`)."""
    water = bundle.scene.water
    if water is None:
        return None
    shallowest = min([water.bottom.depth.depth_m, *(z.depth_m for z in water.bottom.zones)])
    centres = np.array(sorted(b.center_nm for b in bundle.sensor.band_table()))
    black = light_from_below(optics or pure_water(), centres, shallowest) < BLACK_SHARE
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


def water_record(water: WaterBody) -> dict[str, Any]:
    """The run's provenance entry: what the document's preset stood for."""
    source = NAMED_CONSTANTS["water"]
    return {
        "preset": water.preset,
        "optics": OPTICS_NOTE,
        "scattering": "molecular, fresh water (Morel, 1974)",
        "refractive_index_citation": source.citation,
        "absorption_citation": source.citation,
        "absorption_below_700nm": "illustrative",
    }


def water_credit() -> str:
    """The attribution line of the water's constants."""
    return (
        f"Refractive index, and absorption from 700 nm, of liquid water: "
        f"{NAMED_CONSTANTS['water'].citation}, from the refractiveindex.info database "
        "(M. N. Polyanskiy, Sci. Data 11, 94, 2024), CC0 1.0. Absorption below 700 nm is an "
        "illustrative value of ORSS, from no measurement. Scattering by the water itself: "
        "A. Morel, in Optical Aspects of Oceanography (Jerlov and Steemann Nielsen, eds), 1974."
    )
