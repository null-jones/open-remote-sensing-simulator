"""WP-1.3f: the per-point resampling rule on the real USGS splib07 spectra.

Set ``ORSS_OPENSPECLIB_DIR`` to the directory of OpenSpecLib v0.3.0 and run
``mise exec -- uv run pytest -m external tests/materials/test_resampling_external.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from orss.core import SpectralGrid
from orss.materials import open_collection
from orss.materials.processing import (
    RULE_BIN_MEAN,
    Prepared,
    axis_to_nm,
    prepare,
    resample_to_grid,
)
from orss.materials.selection import ProcessingOptions

pytestmark = pytest.mark.external

_DIRECTORY = os.environ.get("ORSS_OPENSPECLIB_DIR")
GRID = SpectralGrid.regular(400.0, 2500.0, 10.0)

#: Share of the pack points whose full bin lies where every source interval is shorter than half
#: the grid step (5 nm) that are bin means, over all 2 446 USGS spectra that pass ``prepare`` at a
#: 10 nm step (361 712 such points). Measured on v0.3.0: 0.9226; the rest are points whose bin
#: touches a sample marked missing (noisy windows, out of range, zero runs), where rule 1 does not
#: apply and the point value is returned if the wavelength itself is measured. The floor is set
#: 2 points below the measurement.
MIN_SHARE_WHERE_FINE = 0.90
#: Spectra with both finely and coarsely sampled parts (steps below 5 nm and above 10 nm inside
#: the pack range): measured 614 on v0.3.0. The test needs enough of them to mean something.
MIN_MIXED_SPECTRA = 400


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
def test_usgs_spectra_with_mixed_sampling_are_bin_averaged_where_the_source_is_fine() -> None:
    """The old rule took the largest source step of the whole spectrum (USGS Beckman axes step
    from 1.6 to 32 nm; one 32 nm step near 2500 nm made the whole spectrum point-sampled). Per
    point: where every source interval overlapping a pack point's full bin is shorter than half
    the grid step, at least 90 % of the pack points are bin means, mixed sampling or not."""
    collection = open_collection(Path(_DIRECTORY or ".") / "usgs_splib07.parquet")
    options = ProcessingOptions()
    fine_points = fine_bin_means = mixed = kept = 0
    g = GRID.wavelength_nm
    edges = np.concatenate([[g[0] - 5.0], 0.5 * (g[:-1] + g[1:]), [g[-1] + 5.0]])
    for row in collection.rows():
        axis, values = axis_to_nm(row.wavelengths, row.values, row.wavelength_unit, row.quantity)
        prepared = prepare(axis, values, grid=GRID, coverage_nm=None, options=options)
        if not isinstance(prepared, Prepared):
            continue
        kept += 1
        x = prepared.grid.wavelength_nm
        steps = np.diff(x)
        first = np.clip(np.searchsorted(x, edges[:-1], side="right") - 1, 0, steps.size - 1)
        last = np.clip(np.searchsorted(x, edges[1:], side="left") - 1, 0, steps.size - 1)
        longest = np.array([steps[a : b + 1].max() for a, b in zip(first, last, strict=True)])
        inside = (edges[:-1] >= x[0]) & (edges[1:] <= x[-1])
        fine = inside & (longest < 0.5 * 10.0)
        _, rule = resample_to_grid(prepared.grid, prepared.values[None, :], GRID)
        fine_points += int(fine.sum())
        fine_bin_means += int((fine & (rule[0] == RULE_BIN_MEAN)).sum())
        in_pack = (x >= 400.0) & (x <= 2500.0)
        if steps[in_pack[:-1]].min() < 5.0 and steps[in_pack[:-1]].max() > 10.0:
            mixed += 1
    assert kept > 1000
    assert mixed >= MIN_MIXED_SPECTRA, mixed
    assert fine_points > 300_000
    assert fine_bin_means / fine_points >= MIN_SHARE_WHERE_FINE, fine_bin_means / fine_points
