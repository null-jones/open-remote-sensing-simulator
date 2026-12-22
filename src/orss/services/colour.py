"""True colour, defined once: the run's quicklook.png and the viewer's preset use it."""

from collections.abc import Sequence
from typing import Final

__all__ = ["TRUE_COLOUR_NM", "colour_bands", "nearest_bands", "true_colour_bands"]

TRUE_COLOUR_NM: Final = (640.0, 550.0, 460.0)
"""Red, green and blue."""
_REACH_NM: Final = 80.0
_COASTAL_NM: Final = 450.0
"""A band centred below this is a coastal band where there is another one for blue."""


def nearest_bands(centres_nm: Sequence[float], wanted_nm: Sequence[float]) -> list[int]:
    """Index of the band centred nearest each wanted wavelength; the first of two as near."""
    return [min(range(len(centres_nm)), key=lambda i: abs(centres_nm[i] - w)) for w in wanted_nm]


def colour_bands(centres_nm: Sequence[float]) -> list[int]:
    """The bands nearest :data:`TRUE_COLOUR_NM`. Blue is not taken from a coastal band (443 nm
    on Sentinel-2 and Landsat) while another band is within reach: their 490 nm band is what
    true colour is usually made of."""
    red, green, blue = nearest_bands(centres_nm, TRUE_COLOUR_NM)
    if centres_nm[blue] < _COASTAL_NM:
        others = [
            i
            for i, w in enumerate(centres_nm)
            if w >= _COASTAL_NM and abs(w - TRUE_COLOUR_NM[2]) <= _REACH_NM and i != green
        ]
        if others:
            blue = min(others, key=lambda i: abs(centres_nm[i] - TRUE_COLOUR_NM[2]))
    return [red, green, blue]


def true_colour_bands(centres_nm: Sequence[float]) -> tuple[int, int, int] | None:
    """The bands to show as red, green and blue, or ``None`` where three different bands
    within 80 nm of :data:`TRUE_COLOUR_NM` are not to be had."""
    if len(centres_nm) < 3:
        return None
    red, green, blue = colour_bands(centres_nm)
    chosen = zip((red, green, blue), TRUE_COLOUR_NM, strict=True)
    near = all(abs(centres_nm[i] - w) <= _REACH_NM for i, w in chosen)
    return (red, green, blue) if near and len({red, green, blue}) == 3 else None
