"""The one note a run gives about spectra completed at use."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, cast

__all__ = ["LOW_ALTITUDE_M", "fill_note"]

#: Below this sensor altitude the water-vapour bands are only partly opaque, so filled values
#: there reach the image.
LOW_ALTITUDE_M = 3000.0


class _Band(Protocol):
    def support_nm(self, floor_log2: float) -> tuple[float, float]: ...


def fill_note(
    fills: Sequence[Mapping[str, object]],
    bands: Sequence[_Band],
    altitude_m: float,
) -> str | None:
    """What was estimated and which bands hold it, or None if nothing was.

    Args:
        fills: ``RunSpectra.gap_fills``.
        bands: the sensor's band responses, in band order.
        altitude_m: the sensor's altitude above the ground, metres.
    """
    if not fills:
        return None
    from orss.materials import OPAQUE_WATER_VAPOUR_NM

    ranges: list[tuple[float, float]] = []
    for fill in fills:
        low_nm, high_nm = cast("Sequence[float]", fill["range_nm"])
        ranges.append((low_nm, high_nm))
    affected: list[int] = []
    in_water: list[int] = []
    for number, band in enumerate(bands, start=1):
        low, high = band.support_nm(2.0**-4)
        hit = [(max(a, low), min(b, high)) for a, b in ranges if a < high and b > low]
        if not hit:
            continue
        affected.append(number)
        if any(
            a < wet_high and b > wet_low
            for a, b in hit
            for wet_low, wet_high in OPAQUE_WATER_VAPOUR_NM
        ):
            in_water.append(number)
    classes = sorted({str(f["class"]) for f in fills})
    errors = [
        cast("float", f["typical_error_p95"]) for f in fills if f["typical_error_p95"] is not None
    ]
    text = (
        f"{len({f['spectrum_id'] for f in fills})} spectra ({', '.join(classes)}) lack some "
        "wavelengths this run needs and were completed by estimate (provenance 'gap_fills'); "
    )
    text += (
        f"radiance and the surface_reflectance label in bands {_runs(affected)} hold estimated "
        "values"
        if affected
        else "no band reads them"
    )
    if errors:
        text += f", typically wrong by up to {max(errors):.3f} in reflectance (95th percentile)"
    if in_water and altitude_m < LOW_ALTITUDE_M:
        text += (
            f"; from {altitude_m:g} m the water-vapour bands {_runs(in_water)} are not opaque "
            "and contain filled spectra"
        )
    return text + ". Set strict_spectra: true to refuse these spectra instead."


def _runs(numbers: Sequence[int]) -> str:
    """``[1, 2, 3, 7]`` as ``"1-3, 7"`` (band numbers from 1)."""
    out: list[list[int]] = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
