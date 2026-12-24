"""The fixed pattern of a sensor: the maps a run gives the detector.

A detector's non-uniformity is a property of the sensor, not of an image: the same pixel has
the same gain in every frame. The maps are therefore drawn from ``params.pattern_seed`` alone,
never from the run's seed, and are generated only for the rows and columns asked for.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from orss.instrument.noise import (
    FixedPatternMap,
    dark_current_pattern,
    offset_pattern,
    prnu_pattern,
)
from orss.instrument.params import DetectorParameters

__all__ = ["detector_pattern", "pattern_record"]

_FIGURES = ("prnu_relative_std", "drnu_relative_std", "offset_nonuniformity_electrons")


def pattern_record(params: DetectorParameters) -> dict[str, Any]:
    """What a record says about the fixed pattern of ``params``: what it varies with (a
    pushbroom's ``column``, or each ``pixel``), its specimen and the three figures
    (``prnu_relative_std`` and ``drnu_relative_std`` dimensionless,
    ``offset_nonuniformity_electrons`` electrons). Empty for a uniform detector."""
    figures = {name: getattr(params, name) for name in _FIGURES}
    if not any(figures.values()):
        return {}
    return {
        "varies_with": "column" if params.pattern_by_column else "pixel",
        "pattern_seed": params.pattern_seed,
        **figures,
    }


def detector_pattern(
    params: DetectorParameters,
    n_columns: int,
    n_bands: int,
    *,
    row_start: int = 0,
    n_rows: int = 1,
    column_start: int = 0,
    width: int | None = None,
    bands: Sequence[int] | None = None,
) -> dict[str, Any]:
    """The pattern maps for one block of an image, as keyword arguments of
    :func:`~orss.instrument.detect_block` and :func:`~orss.instrument.simulate_dn_block`.

    Equations: gain ``g = 1 + s_p z`` (dimensionless), dark-rate factor
    ``k = exp(-sigma^2/2 + sigma z)`` with ``sigma^2 = ln(1 + s_d^2)`` (dimensionless) and
    offset ``o = s_o z`` (electrons), with ``z`` standard normal of the pixel and band, drawn
    from ``params.pattern_seed`` (:func:`~orss.instrument.prnu_pattern` and others).

    With ``params.pattern_by_column`` (a pushbroom: one detector row reads every image line)
    each map is that row, shape ``(1, columns, bands)``, so the pattern is stripes along the
    track. Otherwise (a frame camera) every pixel has its own value.

    Args:
        params: detector values: ``s_p`` (``prnu_relative_std``), ``s_d``
            (``drnu_relative_std``), ``s_o`` (``offset_nonuniformity_electrons``, electrons).
        n_columns: columns of the whole image on the detector's own pixels.
        n_bands: bands of the whole sensor.
        row_start, n_rows: the block's rows, on the same pixels.
        column_start, width: the block's columns; ``column_start`` is a multiple of 256, and
            ``width`` defaults to all the columns from there.
        bands: the bands of the block, by index; default all.

    Returns:
        A dictionary with ``prnu_gain``, ``dark_current_gain`` and ``offset_electrons`` for
        each of the three figures that is above 0, so a uniform detector gives an empty one.

    Validity: independent, normally (dark: log-normally) distributed pixels; no structure
    between neighbouring pixels, detector modules or readout channels.

    Reference: EMVA Standard 1288, Release 4.0 Linear (2021), sections 3.1 and 6.5.
    """
    shape = (n_columns, n_bands)
    seed = params.pattern_seed
    found: dict[str, FixedPatternMap] = {}
    if params.prnu_relative_std > 0.0:
        found["prnu_gain"] = prnu_pattern(shape, relative_std=params.prnu_relative_std, seed=seed)
    if params.drnu_relative_std > 0.0:
        found["dark_current_gain"] = dark_current_pattern(
            shape, relative_std=params.drnu_relative_std, seed=seed
        )
    if params.offset_nonuniformity_electrons > 0.0:
        found["offset_electrons"] = offset_pattern(
            shape, std_electrons=params.offset_nonuniformity_electrons, seed=seed
        )
    if not params.pattern_by_column and bands is None:
        return dict(found)  # generated block by block by the detector itself
    if params.pattern_by_column:
        row_start, n_rows = 0, 1
    out: dict[str, Any] = {}
    for name, pattern in found.items():
        block = pattern.block(row_start, n_rows, column_start=column_start, n_columns=width)
        out[name] = block if bands is None else block[:, :, list(bands)]
    return out
