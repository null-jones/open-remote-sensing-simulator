"""True colour, defined once: the run's quicklook.png and the viewer's preset use it."""

from collections.abc import Sequence
from typing import Final

__all__ = ["TRUE_COLOUR_NM", "nearest_bands", "true_colour_bands"]

TRUE_COLOUR_NM: Final = (640.0, 550.0, 460.0)
"""Red, green and blue."""
_REACH_NM: Final = 80.0
_PANCHROMATIC_NM: Final = 150.0
"""A visible band this wide is panchromatic: not a colour, so passed over where it can be."""


def nearest_bands(
    centres_nm: Sequence[float],
    wanted_nm: Sequence[float],
    fwhm_nm: Sequence[float] | None = None,
) -> list[int]:
    """Index of the band centred nearest each wanted wavelength; the first of two as near.

    With ``fwhm_nm``, bands wider than 150 nm (panchromatic) are passed over when at least three
    narrower ones exist: a pan band reaching into the near infrared is not red.
    """
    pool = list(range(len(centres_nm)))
    if fwhm_nm is not None:
        narrow = [i for i in pool if fwhm_nm[i] <= _PANCHROMATIC_NM]
        if len(narrow) >= len(wanted_nm):
            pool = narrow
    return [min(pool, key=lambda i: abs(centres_nm[i] - w)) for w in wanted_nm]


def true_colour_bands(
    centres_nm: Sequence[float], fwhm_nm: Sequence[float] | None = None
) -> tuple[int, int, int] | None:
    """The bands to show as red, green and blue, or ``None`` where three different bands
    within 80 nm of :data:`TRUE_COLOUR_NM` are not to be had."""
    if len(centres_nm) < 3:
        return None
    red, green, blue = nearest_bands(centres_nm, TRUE_COLOUR_NM, fwhm_nm)
    chosen = zip((red, green, blue), TRUE_COLOUR_NM, strict=True)
    near = all(abs(centres_nm[i] - w) <= _REACH_NM for i, w in chosen)
    return (red, green, blue) if near and len({red, green, blue}) == 3 else None
