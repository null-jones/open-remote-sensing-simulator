"""Layered surfaces (ADR-0002) in the path tracer.

At each hit on such a surface one of its materials is picked with probability equal to its area
fraction at the hit's horizontal position (at the camera hit, the direct light is then recorded
for every diffuse material there: :mod:`orss.render.split`). The pick uses a random number of the
path and nothing about wavelength, so the histories stay valid for every spectrum (ADR-0001,
Amendment 2): the expectation of the picked spectrum is the fraction-weighted mixture, at every
bounce. The truth abundances of a pixel are the mean of the *fractions* over its camera samples,
not of the picks.

A surface appears in the material table as a *marker* entry, which geometry and ground refer to;
the marker is replaced by the picked material before anything looks at it.

A mapped slot (``detail``) with dirt is such a mixture too: its own entry carries the map, with
the dirt already in its spectra, and the dirt fraction is taken out of the slot's abundances.

Where the fractions are the same all over a surface (dirt on a plain material), the marker is
instead the mixture itself, its reflectance the fraction-weighted mean: the same expected
radiance without the noise of picking. Nothing is picked there; the fractions still make the
abundances.

Before the camera hit was averaged out (:mod:`orss.render.split`), the pick was most of the
noise: with a wall beside an even half-and-half mix of reflectance 0.15 and 0.75 (16 seeds, 8 x 8
pixels), the relative noise of the mixed ground was 2 to 3 times that of the plain mean grey in
the sun term (0.026 against 0.012 at 16 samples, 0.012 against 0.004 at 64) and 1.6 to 2 times
in the sky term (0.099 against 0.061, 0.045 against 0.022). Later bounces still pick; the first
has a stratified dimension of its own, later ones are independent of everything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.scene.layered import CompiledSurface
from orss.scene.surface._common import MAX_COORDINATE_M

__all__ = ["MAX_LAYERED_LABELS", "LayeredSurfaces", "SurfaceEntry"]

FloatArray = NDArray[np.float64]

MAX_LAYERED_LABELS = 128
"""Most distinct material labels in a scene with layered surfaces (each is a band of the
abundance truth)."""
_CHUNK = 1 << 16

#: (positions in the batch, table index of each material, their fractions (materials, n),
#: class index of each material or -1 for that of the ground or object,
#: whether the hit's own entry stands for the first of the materials (a mapped slot))
Part = tuple[NDArray[np.int64], NDArray[np.int64], FloatArray, NDArray[np.int64], bool]


@dataclass(frozen=True, eq=False)
class SurfaceEntry:
    """A compiled surface and the material table entry of each of its materials."""

    surface: CompiledSurface
    materials: NDArray[np.int64]
    classes: NDArray[np.int64]
    mixed: bool = False
    """The marker is itself the mixture of the materials (their fractions are the same all over
    an opaque Lambertian surface): nothing is picked, the fractions are only for the truth."""
    under_map: bool = False
    """The marker is the mapped material itself, dirt included in its spectra: of the
    materials, the first stands for what the marker shows (split by its map)."""


@dataclass(frozen=True, eq=False)
class LayeredSurfaces:
    """The marker entries of a material table.

    Positions are world ``(x east, y north)`` in metres. The fractions are defined everywhere:
    on the edge of a drawn shape as its field says (inclusive), and beyond 1e8 m (rays that
    nearly graze the horizon) as at the nearest point within it.
    """

    entry_of: NDArray[np.int64]  # per material table entry: its surface, or -1
    entries: tuple[SurfaceEntry, ...]

    @property
    def picks(self) -> bool:
        """Whether any surface needs a random number to pick its material."""
        return not all(entry.mixed for entry in self.entries)

    def fractions(self, material: NDArray[np.int64], xy_m: FloatArray) -> list[Part]:
        """The fractions at the hits whose material is a marker."""
        entry = self.entry_of[material]
        out: list[Part] = []
        for number in np.unique(entry[entry >= 0]):
            at = np.flatnonzero(entry == number)
            surface = self.entries[number]
            points = np.clip(xy_m[at], -MAX_COORDINATE_M, MAX_COORDINATE_M)
            weights = np.concatenate(
                [
                    surface.surface.weights(points[start : start + _CHUNK])
                    for start in range(0, len(at), _CHUNK)
                ],
                axis=1,
            )
            out.append((at, surface.materials, weights, surface.classes, surface.under_map))
        return out

    def pick(self, parts: list[Part], material: NDArray[np.int64], u: FloatArray) -> None:
        """Replace each marker in ``material`` by one of its materials, chosen by ``u`` in
        [0, 1) in proportion to the fractions."""
        for at, rows, weights, _, _ in parts:
            if self.entries[self.entry_of[material[at[0]]]].mixed:
                continue
            cumulative = np.cumsum(weights, axis=0)
            # u < 1, so the count is below the number of materials, and one with no share
            # (two equal cumulative values) is never counted to.
            chosen = np.sum(u[at] * cumulative[-1] >= cumulative, axis=0)
            material[at] = rows[np.minimum(chosen, len(rows) - 1)]
