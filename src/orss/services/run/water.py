"""What a run says about its scene's water: its limits, the bands it swallows and where its
constants come from (ADR-0009, WP-8.3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from orss.render.optical_constants import NAMED_CONSTANTS
from orss.render.water_column import pure_water
from orss.render.water_document import OPTICS_NOTE
from orss.scene.spec.water import WaterBody
from orss.services.specs.crosscheck import RunBundle

__all__ = ["BLACK_SHARE", "black_bands_note", "water_credit", "water_record"]

BLACK_SHARE = 0.01
"""Water is black in a band where less than this share of the light comes back from the
shallowest bottom (down and up, both straight)."""


WATER_BRIEF = (
    "Water: flat and clear, absorption only (illustrative below 700 nm); the sky on the bottom "
    "is that of open water."
)
"""The one short line on what the water leaves out; the renderer's notes say it in full."""

_SAID_BY_THE_BRIEF = (
    "water: flat and clear",
    "water: its absorption below 700 nm",
    "water: the sky on the bottom",
    "water: sunlight mirrored",
    "water: polarisation",
)


def other_renderer_notes(issues: Sequence[str]) -> list[str]:
    """The renderer's notes without those that :data:`WATER_BRIEF` stands for."""
    return [text for text in issues if not text.startswith(_SAID_BY_THE_BRIEF)]


def black_bands_note(bundle: RunBundle) -> str | None:
    """One sentence on the bands in which the water shows no bottom, or ``None``."""
    water = bundle.scene.water
    if water is None:
        return None
    shallowest = min([water.bottom.depth.depth_m, *(z.depth_m for z in water.bottom.zones)])
    centres = np.array(sorted(b.center_nm for b in bundle.sensor.band_table()))
    absorption, _, _ = pure_water().evaluate(centres)
    black = np.exp(-2.0 * absorption * shallowest) < BLACK_SHARE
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
        f"{BLACK_SHARE:.0%} of the light comes back from even the shallowest bottom "
        f"({shallowest:g} m), so only the surface's reflection is left."
    )


def water_record(water: WaterBody) -> dict[str, Any]:
    """The run's provenance entry: what the document's preset stood for."""
    source = NAMED_CONSTANTS["water"]
    return {
        "preset": water.preset,
        "optics": OPTICS_NOTE,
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
        "illustrative value of ORSS, from no measurement."
    )
