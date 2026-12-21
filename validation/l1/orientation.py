"""Find how an image is turned or mirrored by matching it with the orientation case."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from itertools import product

import numpy as np

from validation.l1.cases import orientation_scene
from validation.l1.geometry import FloatArray

#: What was done to the correct image to get the one tested. Rotations are counter-clockwise.
ORIENTATIONS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "correct": lambda x: x,
    "rotated_90": lambda x: np.rot90(x, 1),
    "rotated_180": lambda x: np.rot90(x, 2),
    "rotated_270": lambda x: np.rot90(x, 3),
    "rows_reversed": lambda x: x[::-1],
    "columns_reversed": lambda x: x[:, ::-1],
    "transposed": lambda x: np.swapaxes(x, 0, 1),
    "anti_transposed": lambda x: np.swapaxes(x[::-1, ::-1], 0, 1),
}
#: Azimuth conventions that a renderer might have used for the sun, applied to the true value.
SUN_CONVENTIONS: dict[str, Callable[[float], float]] = {
    "correct": lambda a: a,
    "counter_clockwise_from_north": lambda a: -a % 360,
    "counter_clockwise_from_east": lambda a: (90 - a) % 360,
    "direction_of_travel": lambda a: (a + 180) % 360,
}
#: Ways of applying the camera heading.
HEADING_CONVENTIONS: dict[str, Callable[[float], float]] = {
    "correct": lambda a: a,
    "opposite_sense": lambda a: -a % 360,
}


@dataclass(frozen=True)
class Match:
    """The best match and how clear it is.

    ``correlation`` is the winner's Pearson correlation with the image and ``margin`` its lead
    over the next different answer. ``orientation`` is ``"none"`` below ``MINIMUM``.
    """

    orientation: str
    correlation: float
    margin: float
    sun: str = "correct"
    heading: str = "correct"

    @property
    def correct(self) -> bool:
        """Whether everything matches the intended convention."""
        return (self.orientation, self.sun, self.heading) == ("correct",) * 3


MINIMUM = 0.9


def _correlation(a: FloatArray, b: FloatArray) -> float:
    x, y = a - a.mean(axis=(0, 1)), b - b.mean(axis=(0, 1))
    scale = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y)) / scale if scale > 0 else 0.0


def _check(image: FloatArray, expected: FloatArray) -> FloatArray:
    image = np.asarray(image, dtype=np.float64)
    if image.shape != expected.shape:
        raise ValueError(f"the image must have shape {expected.shape}; got {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError("the image must be finite")
    return image


def match_orientation(image: FloatArray, expected: FloatArray) -> Match:
    """Which of the eight orientations of ``expected`` a square ``(n, n, bands)`` image matches.

    Insensitive to gain and offset per image, so a radiance image or a quick-look works as
    well as ``K_dir``. The answer names what was done to the correct image.
    """
    image = _check(image, expected)
    scores = {name: _correlation(image, turn(expected)) for name, turn in ORIENTATIONS.items()}
    ranked = sorted(scores, key=lambda name: -scores[name])
    best = scores[ranked[0]]
    return Match(ranked[0] if best >= MINIMUM else "none", best, best - scores[ranked[1]])


@cache
def _hypothesis(solar_azimuth_deg: float, heading_deg: float) -> FloatArray:
    case = orientation_scene(solar_azimuth_deg, heading_deg)
    return replace(case, sky=()).oracle().k_dir_per_sr  # skips the slow sky part


def diagnose(image: FloatArray) -> Match:
    """Like :func:`match_orientation` for :func:`orientation_scene`'s ``K_dir``, but also
    tries wrong conventions for the sun azimuth and the camera heading (64 hypotheses)."""
    case = orientation_scene()
    sun, heading = case.scene.sun, case.view.heading_deg
    azimuth = getattr(sun, "solar_azimuth_deg")  # noqa: B009
    scores: dict[tuple[str, str, str], float] = {}
    for (s, sun_of), (h, heading_of) in product(
        SUN_CONVENTIONS.items(), HEADING_CONVENTIONS.items()
    ):
        expected = _hypothesis(sun_of(azimuth), heading_of(heading))
        checked = _check(image, expected)
        for o, turn in ORIENTATIONS.items():
            scores[o, s, h] = _correlation(checked, turn(expected))
    ranked = sorted(scores, key=lambda key: -scores[key])
    best = scores[ranked[0]]
    orientation, s, h = ranked[0]
    if best < MINIMUM:
        orientation = "none"
    return Match(orientation, best, best - scores[ranked[1]], s, h)
