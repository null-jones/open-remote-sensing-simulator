"""The one note a run gives about spectra completed at use."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, cast

from orss.instrument.spec.models import CORE_SUPPORT_LOG2

__all__ = ["LOW_ALTITUDE_M", "fill_brief", "fill_note"]

#: Below this sensor altitude the water-vapour bands are only partly opaque, so filled values
#: there reach the image.
LOW_ALTITUDE_M = 3000.0


class _Band(Protocol):
    def support_nm(self, log2_level: float) -> tuple[float, float]: ...


def _affected(
    fills: Sequence[Mapping[str, object]], bands: Sequence[_Band]
) -> tuple[list[int], list[int]]:
    """Numbers (from 1) of the bands whose core support reads an estimated stretch, and of those
    that read one inside a water-vapour band."""
    from orss.materials import OPAQUE_WATER_VAPOUR_NM

    ranges: list[tuple[float, float]] = []
    for fill in fills:
        low_nm, high_nm = cast("Sequence[float]", fill["range_nm"])
        ranges.append((low_nm, high_nm))
    affected: list[int] = []
    in_water: list[int] = []
    for number, band in enumerate(bands, start=1):
        low, high = band.support_nm(CORE_SUPPORT_LOG2)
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
    return affected, in_water


def _largest(fills: Sequence[Mapping[str, object]], key: str) -> Mapping[str, object] | None:
    """The fill with the largest ``key``, among those that have one."""
    known = [f for f in fills if f.get(key) is not None]
    return max(known, key=lambda f: cast("float", f[key])) if known else None


def _spectra(count: int) -> str:
    return f"{count} {'spectrum' if count == 1 else 'spectra'}"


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
    affected, in_water = _affected(fills, bands)
    classes = sorted({str(f["class"]) for f in fills})
    count = len({f["spectrum_id"] for f in fills})
    text = (
        f"{_spectra(count)} ({', '.join(classes)}) {'lacks' if count == 1 else 'lack'} some "
        f"wavelengths this run needs and {'was' if count == 1 else 'were'} completed by "
        "estimate (provenance 'gap_fills'); "
    )
    if not affected:
        text += f"no band reads {'it' if count == 1 else 'them'}"
    else:
        text += (
            "radiance and the surface_reflectance label in "
            + (
                f"band {affected[0]} hold"
                if len(affected) == 1
                else f"bands {_runs(affected)} hold"
            )
            + " estimated values"
        )
    if worst := _largest(fills, "typical_error_p95"):
        text += (
            f", typically wrong by up to {cast('float', worst['typical_error_p95']):.3f} in "
            "reflectance (95th percentile, where the estimate is farthest from a measurement "
            f"and is about {cast('float', worst['level']):.2f})"
        )
    if any(f.get("quantity") == "transmittance" for f in fills):
        text += "; the error of an estimated leaf transmittance is not measured"
    if in_water and altitude_m < LOW_ALTITUDE_M:
        text += (
            f"; from {altitude_m:g} m the water-vapour bands {_runs(in_water)} are not opaque "
            "and contain filled spectra"
        )
        if worst := _largest(fills, "typical_error_p95_vapour"):
            text += (
                ", there typically wrong by up to "
                f"{cast('float', worst['typical_error_p95_vapour']):.3f}"
            )
    return text + ". Set strict_spectra: true to refuse these spectra instead."


def fill_brief(fills: Sequence[Mapping[str, object]], bands: Sequence[_Band]) -> str | None:
    """The same in one short line, for a terminal."""
    if not fills:
        return None
    affected, _ = _affected(fills, bands)
    if not affected:
        where = "no band reads the estimates"
    elif len(affected) == 1:
        where = f"band {affected[0]} uses them"
    else:
        where = f"bands {_runs(affected)} use them"
    count = len({f["spectrum_id"] for f in fills})
    was = "was" if count == 1 else "were"
    if affected and count == 1:
        where = where.replace(" them", " it")
    return f"{_spectra(count)} {was} completed by estimate; {where} (strict_spectra: true refuses)."


def _runs(numbers: Sequence[int]) -> str:
    """``[1, 2, 3, 7]`` as ``"1-3, 7"`` (band numbers from 1)."""
    out: list[list[int]] = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
