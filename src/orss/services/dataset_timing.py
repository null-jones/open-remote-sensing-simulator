"""How long images take on this computer (WP-2.4g3).

Each image a build or a preview renders is noted in one file of the computer, with its kind of
scene, size in pixels and samples per pixel. The model of one image is a fixed part (planning,
loading) and a part that grows with pixels times samples; both were measured once on one
computer (:data:`CHIP_FIXED_S`, :data:`CHIP_S_PER_PIXEL_SAMPLE`). Another computer has its own
two proportions, which are fitted when the timed images differ enough in their share of each.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from orss import _os
from orss._folders import cache_dir
from orss._fsutil import atomic_write
from orss.factory.draws import split_and_recipe
from orss.factory.spec import DatasetSpec

__all__ = [
    "CHIP_FIXED_S",
    "CHIP_S_PER_PIXEL_SAMPLE",
    "KIND_COST",
    "Estimate",
    "Timing",
    "chip_memory_bytes",
    "estimate_time",
    "note_timing",
    "read_timings",
    "sensor_seconds",
    "timings_file",
]

# Measured on an 8-core Mac under load: 119 s for a 256 px chip at 64 samples, 25 s for 128 px
# at 16. Planning and loading is the fixed part, the render grows with pixels times samples.
CHIP_FIXED_S = 19.0
CHIP_S_PER_PIXEL_SAMPLE = 2.4e-5
# What an image of each kind of scene costs beside a car park's of the same size and samples,
# so that one kind's timed images can stand in for another's: 256 px quick images on one Mac
# took 58 s (car park, 32 samples), 21 s (lawn, 8) and 38 s (terminal, 8).
KIND_COST = {"lawn": 0.75, "terminal": 1.35}

# A named sensor, beside the drone camera's figures above: its bands and the grid they need
# cost the atmosphere, the assembly and the blur. Rough figures, not calibrated: the chips
# timed so far were made on a loaded computer.
_ATMOSPHERE_S_PER_NM = 0.01
_PIXEL_GRID_S = 1.0e-7
_PIXEL_BAND_S = 4.0e-6
# Peak memory of a chip: the scene and renderer, and what grows with pixels, bands and the
# transfer wavelengths (every 5 nm). Fitted to three chips: 2 bands 128 px 2.8 GB, Sentinel-2
# 96 px 4.2 GB, 211 bands 128 px 4.7 GB.
_BASE_BYTES = 4.0e9
_PIXEL_BYTES = 5_000
_PIXEL_BAND_BYTES = 80
_PIXEL_NODE_BYTES = 40
_TRANSFER_STEP_NM = 5.0
_RECIPE_SCENES = 2000  # scenes drawn to know how many of each kind are left
_MIN_TIMED = 2
_PERCENTILES_FROM = 20
_LATEST = 200
_MOST_BYTES = 200_000
_UNTIMED = (0.7, 2.0)
_TIMED = (0.67, 1.5)
_OTHERS = (0.75, 1.33)  # times the range, when timed images of another size or kind stand in
_EXTRAPOLATED = (0.4, 2.5)  # only one share of fixed and per-sample time was timed, not this one
_NEAR = 1.5  # shares of per-sample work closer than this factor are the same
_WIDEST = 6.0  # a measured range is never wider than this factor


Basis = Literal["guess", "preview", "images"]
# slack on the two limits a preview gives: a build's image takes no less time than the same scene
# at fewer samples, and no more than in proportion to the samples
_SLOWER = 1.25
_FASTER = 0.8


@dataclass(frozen=True)
class Timing:
    recipe: str
    px: int
    spp: int
    seconds: float
    preview: bool = False


@dataclass(frozen=True)
class Estimate:
    low_s: float
    central_s: float
    high_s: float
    measured_here: bool
    basis: Basis = "guess"
    """What was timed: nothing, preview images (fewer samples) or images of builds."""


def timings_file() -> Path | None:
    """``$ORSS_TIMINGS`` (``off`` for none), else a file in the computer's cache folder."""
    given = os.environ.get("ORSS_TIMINGS")
    if given:
        return None if given == "off" else Path(given).expanduser()
    base = cache_dir()
    return None if base is None else base / "chip-timings.jsonl"


def note_timing(timing: Timing) -> None:
    """Add one image to the computer's record. A record that cannot be written is left."""
    path = timings_file()
    if path is None:
        return
    line = json.dumps(vars(timing), sort_keys=True, allow_nan=False) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > _MOST_BYTES:
            kept = path.read_text("utf-8").splitlines(keepends=True)[-_LATEST * 2 :]
            atomic_write(path.parent, path.name, "".join(kept).encode(), overwrite=True)
        with _os.open_append(path) as handle:
            handle.write(line.encode())
    except (OSError, UnicodeError):
        return


def read_timings() -> list[Timing]:
    """The newest records, oldest first; lines that are not records are passed over."""
    path = timings_file()
    if path is None:
        return []
    try:
        if path.stat().st_size > 4 * _MOST_BYTES:
            return []
        lines = path.read_text("utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    out = []
    for line in lines:
        try:
            said = json.loads(line)
            timing = Timing(
                str(said["recipe"]),
                int(said["px"]),
                int(said["spp"]),
                float(said["seconds"]),
                bool(said.get("preview", False)),
            )
        except (ValueError, KeyError, TypeError):
            continue
        if timing.px > 0 and timing.spp > 0 and 0 < timing.seconds < math.inf:
            out.append(timing)
    return out[-_LATEST:]


def _spectrum(spec: DatasetSpec) -> tuple[int, int, float]:
    """``(bands, grid wavelengths, span in nm)`` of a run of the set's camera."""
    sensor = spec.named_sensor()
    if sensor is None:
        bands = spec.sensor.bands.items
        low = min(b.center_nm - 1.5 * b.fwhm_nm for b in bands)
        high = max(b.center_nm + 1.5 * b.fwhm_nm for b in bands)
        return len(bands), int(high - low) + 1, high - low
    table = sensor.band_table()
    supports = [b.support_nm() for b in table]
    low, high = min(s[0] for s in supports), max(s[1] for s in supports)
    step = min(1.0, min(b.fwhm_nm for b in table) / 3)
    return len(table), int((high - low) / step) + 1, high - low


def sensor_seconds(spec: DatasetSpec) -> float:
    """Seconds a chip of a named sensor takes beyond the drone camera's model: more bands and a
    wider spectrum. 0 for a set of ``bands``."""
    if spec.named_sensor() is None:
        return 0.0
    bands, grid, span = _spectrum(spec)
    pixels = spec.sensor.chip_px**2
    return _ATMOSPHERE_S_PER_NM * span + pixels * (_PIXEL_GRID_S * grid + _PIXEL_BAND_S * bands)


def chip_memory_bytes(spec: DatasetSpec) -> int:
    """About the most memory making one chip takes, bytes; bands count."""
    bands, _, span = _spectrum(spec)
    nodes = span / _TRANSFER_STEP_NM + 1
    each = _PIXEL_BYTES + _PIXEL_BAND_BYTES * bands + _PIXEL_NODE_BYTES * nodes
    return int(_BASE_BYTES + spec.sensor.chip_px**2 * each)


def _work_s(px: int, spp: int) -> float:
    return CHIP_S_PER_PIXEL_SAMPLE * px**2 * spp


def _cost(recipe: str) -> float:
    return KIND_COST.get(recipe, 1.0)


def _proportions(timed: Sequence[Timing]) -> tuple[float, float]:
    """``(fixed, per sample)`` factors of the model that fit ``timed``, by least squares of the
    relative error, both at least 0."""
    rows = [
        (
            _cost(t.recipe) * CHIP_FIXED_S / t.seconds,
            _cost(t.recipe) * _work_s(t.px, t.spp) / t.seconds,
        )
        for t in timed
    ]
    aa = math.fsum(a * a for a, _ in rows)
    bb = math.fsum(b * b for _, b in rows)
    ab = math.fsum(a * b for a, b in rows)
    a1 = math.fsum(a for a, _ in rows)
    b1 = math.fsum(b for _, b in rows)
    det = aa * bb - ab * ab
    if det > 0:
        fixed, work = (a1 * bb - b1 * ab) / det, (b1 * aa - a1 * ab) / det
        if fixed >= 0 and work >= 0:
            return fixed, work
    # one part alone: the one that fits better
    alone = [(a1 / aa, 0.0), (0.0, b1 / bb)]
    return min(alone, key=lambda f: math.fsum((f[0] * a + f[1] * b - 1) ** 2 for a, b in rows))


def _percentile(sorted_values: Sequence[float], share: float) -> float:
    return sorted_values[round(share * (len(sorted_values) - 1))]


def estimate_time(spec: DatasetSpec, missing: Iterable[int], timed: Sequence[Timing]) -> Estimate:
    """The seconds to make the images ``missing`` (scene numbers) of ``spec``: a central figure
    and a range around it. ``timed`` are the computer's images, the newest last."""
    numbers = list(missing)
    looked = numbers[:_RECIPE_SCENES]
    recipes = Counter(split_and_recipe(spec, i)[1] for i in looked)
    scale = len(numbers) / len(looked) if looked else 0.0
    builds = [t for t in timed if not t.preview]
    # once the builds have been timed, previews (at fewer samples) only blur the figure
    pool = builds if len(builds) >= _MIN_TIMED else list(timed)
    px = spec.sensor.chip_px
    extra = sensor_seconds(spec)  # not in the timed records, which leave it out
    total = 0.0
    spread: list[float] = []
    stand_in = extrapolated = False
    # what previews of the same scenes and size allow, when every kind of scene has them
    least = most = 0.0
    bounded = bool(recipes)
    for recipe, count in recipes.items():
        spp = spec.samples_of(recipe)
        cost = _cost(recipe)
        model = cost * (CHIP_FIXED_S + _work_s(px, spp))
        total += count * extra
        if len(pool) < _MIN_TIMED:
            total += count * model
            continue
        same_recipe = [t for t in pool if t.recipe == recipe]
        choices = [
            [t for t in same_recipe if t.px == px],
            same_recipe,
            [t for t in pool if t.px == px],
            pool,
        ]
        rank, used = next((i, c) for i, c in enumerate(choices) if c)
        stand_in = stand_in or rank > 0
        work = [_work_s(t.px, t.spp) for t in used]
        if max(work) > _NEAR * min(work):
            fixed, per = _proportions(used)
            one = cost * (fixed * CHIP_FIXED_S + per * _work_s(px, spp))
            predicted = [
                _cost(t.recipe) * (fixed * CHIP_FIXED_S + per * w)
                for t, w in zip(used, work, strict=True)
            ]
        else:
            ratio = statistics.median(
                t.seconds / (_cost(t.recipe) * (CHIP_FIXED_S + w))
                for t, w in zip(used, work, strict=True)
            )
            one = ratio * model
            predicted = [
                ratio * _cost(t.recipe) * (CHIP_FIXED_S + w)
                for t, w in zip(used, work, strict=True)
            ]
            extrapolated = extrapolated or not any(
                _work_s(px, spp) / _NEAR <= w <= _work_s(px, spp) * _NEAR for w in work
            )
        total += count * one
        if rank == 0 and all(t.spp <= spp for t in used):
            least += count * min(t.seconds for t in used)
            most += count * max(t.seconds * spp / t.spp for t in used)
        else:
            bounded = False
        spread += [t.seconds / p for t, p in zip(used, predicted, strict=True) if p > 0]
    total *= scale
    if len(pool) < _MIN_TIMED:
        low, high = _UNTIMED
        return Estimate(total * low, total, total * high, False, "guess")
    spread.sort()
    bounds = (spread[0], spread[-1]) if spread else (1.0, 1.0)
    if len(spread) >= _PERCENTILES_FROM:
        bounds = (_percentile(spread, 0.1), _percentile(spread, 0.9))
    low, high = min(_TIMED[0], bounds[0]), max(_TIMED[1], bounds[1])
    if stand_in:
        low, high = low * _OTHERS[0], high * _OTHERS[1]
    if extrapolated:
        low, high = min(low, _EXTRAPOLATED[0]), max(high, _EXTRAPOLATED[1])
    else:
        high = min(high, low * _WIDEST)
    low_s, high_s = total * low, total * high
    if all(not t.preview for t in pool):
        return Estimate(low_s, total, high_s, not extrapolated, "images")
    if bounded:
        low_s = min(total, max(low_s, _FASTER * least * scale))
        high_s = max(total, min(high_s, _SLOWER * most * scale))
    return Estimate(low_s, total, high_s, not extrapolated, "preview")
