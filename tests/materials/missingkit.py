"""Helpers for the missing-data tests (WP-1.3e): synthetic spectra and the preparation pipeline.

``pipeline`` does what ``materials.build`` does for one spectrum: axis to nm, ``prepare``,
resampling with ``orss.core`` by the method ``prepare`` chose, then ``assess_pack_row``.
The oracles in the tests are written out from the rule, not taken from these functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orss.core import SpectralGrid, interpolate_array, rebin_array
from orss.materials.processing import (
    REBIN,
    PackRow,
    Prepared,
    Rejected,
    assess_pack_row,
    axis_to_nm,
    prepare,
)
from orss.materials.selection import ProcessingOptions

#: The pack grid of the real-data measurements: 400 to 2500 nm at 5 nm.
GRID_5NM = SpectralGrid.regular(400.0, 2500.0, 5.0)


def smooth(wavelength_nm: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """A smooth reflectance in [0.13, 0.47]: ``0.30 + 0.12 sin(l/230) + 0.05 cos(l/90)``.

    ``|f'| <= 1.1e-3`` per nm and ``|f''| <= 8.6e-6`` per nm^2 (analytic bounds), so a straight
    line across a 10 nm gap errs by at most ``10^2 8.6e-6 / 8 = 1.1e-4``, far below the
    curvature-guard limit of 0.0025, and no window of it looks noisy at any sampling.
    """
    lam = np.asarray(wavelength_nm, dtype=np.float64)
    return 0.30 + 0.12 * np.sin(lam / 230.0) + 0.05 * np.cos(lam / 90.0)


def axis(start_nm: float, stop_nm: float, step_nm: float) -> NDArray[np.float64]:
    """Regular axis, ends included; steps used by the tests are exact in binary."""
    count = round((stop_nm - start_nm) / step_nm)
    return start_nm + step_nm * np.arange(count + 1, dtype=np.float64)


@dataclass(frozen=True)
class Outcome:
    """The result of :func:`pipeline`: ``prepared`` and ``row`` are None if rejected."""

    prepared: Prepared | None
    row: PackRow | None
    rejected: Rejected | None

    @property
    def values(self) -> NDArray[np.float64]:
        assert self.row is not None, self.rejected
        return self.row.values


def pipeline(
    wavelength_nm: NDArray[np.float64],
    values: NDArray[np.float64],
    *,
    grid: SpectralGrid = GRID_5NM,
    options: ProcessingOptions | None = None,
    unit: str = "nm",
) -> Outcome:
    """Prepare, resample onto ``grid`` and assess one spectrum (values stored as float32)."""
    options = options or ProcessingOptions()
    wl, data = axis_to_nm(
        np.asarray(wavelength_nm, dtype=np.float64),
        np.asarray(values, dtype=np.float32),
        unit,
        "reflectance",
    )
    prepared = prepare(
        wl,
        data,
        grid=grid,
        coverage_nm=None,
        options=options,
        grid_min_step_nm=float(np.diff(grid.wavelength_nm).min()),
    )
    if isinstance(prepared, Rejected):
        return Outcome(None, None, prepared)
    resample = rebin_array if prepared.method == REBIN else interpolate_array
    resampled = resample(prepared.values, prepared.grid, grid)
    row = assess_pack_row(resampled, grid, options)
    if isinstance(row, Rejected):
        return Outcome(prepared, None, row)
    return Outcome(prepared, row, None)


def prepared_ok(*args: object, **kwargs: object) -> Prepared:
    """``prepare`` result of :func:`pipeline`, asserting that preparation succeeded."""
    outcome = pipeline(*args, **kwargs)  # type: ignore[arg-type]
    assert outcome.prepared is not None, outcome.rejected
    return outcome.prepared


def rejected(*args: object, **kwargs: object) -> Rejected:
    """The :class:`Rejected` of :func:`pipeline`, asserting that the spectrum is refused."""
    outcome = pipeline(*args, **kwargs)  # type: ignore[arg-type]
    assert outcome.rejected is not None, "expected a rejection"
    return outcome.rejected


def ranges_of(prepared: Prepared, reason: str) -> list[tuple[float, float]]:
    """The recorded missing ranges with this reason."""
    return [(lo, hi) for lo, hi, why in prepared.missing_ranges if why == reason]
