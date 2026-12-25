"""The measures of step B: registration and B1 to B7 (WP-2.16d), on arrays only.

Pictures are ``(rows, columns, 10)`` of top-of-atmosphere reflectance (fraction) on the 10 m
grid, the bands in the order of :data:`BANDS`; NaN is no data. Every choice the design leaves
open is stated, with its reason, in ``stored/utrecht_measures.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from validation.l5.utrecht_edges import b7
from validation.l5.utrecht_register import (
    BANDS,
    BUILT,
    CLASSES,
    CONTRAST_BANDS,
    EDGE_PX,
    LONG_M,
    MAX_MISSING,
    MAX_SHIFT_PX,
    MIN_PURE,
    NULL_SHIFT_PX,
    PIXEL_M,
    PLANTS,
    SEED,
    SHIFT_FLAG_M,
    SHORT_M,
    SPECTRUM_BANDS,
    SPECTRUM_BINS,
    STREAM,
    BoolArray,
    Edge,
    FloatArray,
    band,
    correlation,
    find_shift,
    inner,
    pure_pixels,
    rng_for,
    shift_picture,
    shift_shares,
    shift_uncertainty,
    spread,
    verdict,
)

# ------------------------------------------------------------------------------- blocks


@dataclass(frozen=True)
class Blocks:
    """6 x 6 spatial blocks and the draws of them that every bootstrap uses."""

    ids: NDArray[np.int64]
    draws: NDArray[np.int64]  # (replicates, blocks): which blocks each replicate takes
    seed: tuple[int, ...]

    @staticmethod
    def make(shape: tuple[int, int], replicates: int, side: int = 6) -> Blocks:
        rows = np.repeat(np.arange(side), [len(a) for a in np.array_split(range(shape[0]), side)])
        cols = np.repeat(np.arange(side), [len(a) for a in np.array_split(range(shape[1]), side)])
        ids = rows[:, None] * side + cols[None, :]
        draws = rng_for(1).integers(0, side**2, (replicates, side**2))
        return Blocks(ids, draws, (SEED, STREAM, 1))

    @property
    def count(self) -> int:
        return int(self.draws.shape[1])

    def sums(self, values: FloatArray, mask: BoolArray) -> FloatArray:
        """The sum per block of ``values`` over ``mask``."""
        return np.bincount(self.ids[mask], values[mask], minlength=self.count)

    def members(self, mask: BoolArray) -> list[NDArray[np.int64]]:
        """The flat indices of the pixels of ``mask`` in each block."""
        flat = np.flatnonzero(mask.ravel())
        ids = self.ids.ravel()[flat]
        return [flat[ids == k] for k in range(self.count)]


# ------------------------------------------------------------------------------- B1, B4


def mean_and_std(n: FloatArray, s: FloatArray, ss: FloatArray) -> tuple[FloatArray, FloatArray]:
    mean = s / n
    return mean, np.sqrt(np.maximum(ss / n - mean**2, 0))


def b1_b4(synthetic: FloatArray, real: FloatArray, blocks: Blocks) -> tuple[Any, Any]:
    """B1, the mean of the area per band, and B4, the ratio of standard deviations."""
    means: dict[str, Any] = {}
    contrasts: dict[str, Any] = {}
    for k, name in enumerate(BANDS):
        a, b = synthetic[..., k], real[..., k]
        good = np.isfinite(a) & np.isfinite(b)
        stats = {}
        replicate = {}
        n = blocks.sums(np.ones(a.shape), good)
        for label, values in (("synthetic", a), ("real", b)):
            s, ss = blocks.sums(values, good), blocks.sums(values**2, good)
            stats[label] = (float(values[good].mean()), float(values[good].std()))
            replicate[label] = mean_and_std(
                n[blocks.draws].sum(1), s[blocks.draws].sum(1), ss[blocks.draws].sum(1)
            )
        limit = max(0.15 * stats["real"][0], 0.015)
        difference = stats["synthetic"][0] - stats["real"][0]
        means[name] = {
            "synthetic": stats["synthetic"][0],
            "real": stats["real"][0],
            "difference": difference,
            "u_difference": spread(replicate["synthetic"][0] - replicate["real"][0]),
            "u_synthetic": spread(replicate["synthetic"][0]),
            "u_real": spread(replicate["real"][0]),
            "limit": limit,
            "pass": abs(difference) <= limit,
        }
        if name in CONTRAST_BANDS:
            ratio = stats["synthetic"][1] / stats["real"][1]
            contrasts[name] = {
                "std_synthetic": stats["synthetic"][1],
                "std_real": stats["real"][1],
                "ratio": ratio,
                "u_ratio": spread(replicate["synthetic"][1] / replicate["real"][1]),
                "limit": [0.67, 1.5],
                "pass": 0.67 <= ratio <= 1.5,
            }
    return (
        {"bands": means, "status": verdict(all(v["pass"] for v in means.values()))},
        {"bands": contrasts, "status": verdict(all(v["pass"] for v in contrasts.values()))},
    )


# ------------------------------------------------------------------------------- B2, B3


def angle_rad(a: FloatArray, b: FloatArray) -> float:
    cosine = float(a @ b) / math.sqrt(float(a @ a) * float(b @ b))
    return math.acos(min(1.0, max(-1.0, cosine)))


def b2_b3(
    synthetic: FloatArray,
    real: FloatArray,
    shares: Mapping[str, FloatArray],
    blocks: Blocks,
) -> tuple[Any, Any]:
    """B2, the median spectrum of each class inside the real 5 to 95 % range, and B3, the
    spectral angle between the medians. A class with under 50 pure pixels is not judged."""
    valid = np.isfinite(synthetic).all(-1) & np.isfinite(real).all(-1)
    flat_a, flat_b = synthetic.reshape(-1, len(BANDS)), real.reshape(-1, len(BANDS))
    medians: dict[str, Any] = {}
    angles: dict[str, Any] = {}
    for name in CLASSES:
        mask = pure_pixels(shares[name]) & valid
        count = int(mask.sum())
        entry: dict[str, Any] = {"pure_pixels": count, "judged": count >= MIN_PURE}
        medians[name] = entry
        if not count:
            continue
        a, b = flat_a[mask.ravel()], flat_b[mask.ravel()]
        mid_a, mid_b = np.median(a, axis=0), np.median(b, axis=0)
        low, high = np.percentile(b, [5, 95], axis=0)
        within = (mid_a >= low) & (mid_a <= high)
        angle = angle_rad(mid_a, mid_b)
        members = blocks.members(mask)
        replicates: list[tuple[FloatArray, FloatArray, float, int]] = []
        for draw in blocks.draws:
            index = np.concatenate([members[k] for k in draw])
            if not index.size:
                continue
            x, y = np.median(flat_a[index], axis=0), np.median(flat_b[index], axis=0)
            lo, hi = np.percentile(flat_b[index], [5, 95], axis=0)
            replicates.append((x, y, angle_rad(x, y), int(((x >= lo) & (x <= hi)).sum())))
        entry |= {
            "median_synthetic": mid_a.tolist(),
            "median_real": mid_b.tolist(),
            "p05_real": low.tolist(),
            "p95_real": high.tolist(),
            "u_median_synthetic": [
                spread([r[0][k] for r in replicates]) for k in range(len(BANDS))
            ],
            "u_median_real": [spread([r[1][k] for r in replicates]) for k in range(len(BANDS))],
            "bands_inside": int(within.sum()),
            "u_bands_inside": spread([r[3] for r in replicates]),
            "pass": bool(within.sum() >= 8) if entry["judged"] else None,
        }
        limit = 0.10 if name in PLANTS else 0.15 if name in BUILT else None
        judged = entry["judged"] and limit is not None
        angles[name] = {
            "angle_rad": angle,
            "u_angle_rad": spread([r[2] for r in replicates]),
            "limit_rad": limit,
            "judged": judged,
            "pass": bool(angle <= limit) if judged and limit is not None else None,
        }

    def summary(table: Mapping[str, Any]) -> dict[str, Any]:
        judged = [v["pass"] for v in table.values() if v["judged"] and v.get("pass") is not None]
        return {
            "classes": table,
            "classes_judged": len(judged),
            "classes_total": len(CLASSES),
            "status": verdict(all(judged)) if judged else "not_computed",
        }

    return summary(medians), summary(angles)


# ----------------------------------------------------------------------------------- B5


def power_2d(picture: FloatArray) -> FloatArray:
    """``|FFT|^2`` of a picture less its least-squares plane, under a Hann window; no data is
    filled with the plane (0 after its removal)."""
    rows, cols = picture.shape
    good = np.isfinite(picture)
    r, c = np.mgrid[0:rows, 0:cols]
    basis = np.stack([np.ones(picture.shape), r, c], axis=-1)
    fit = np.linalg.lstsq(basis[good], picture[good], rcond=None)[0]
    flat = np.where(good, picture - basis @ fit, 0.0)
    window = np.outer(np.hanning(rows), np.hanning(cols))
    out: FloatArray = np.abs(np.fft.fft2(flat * window)) ** 2 / (window**2).sum()
    return out


def radial_spectrum(power: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``(frequency in cycles/m, mean power)`` in log-spaced annuli from 1/800 to 1/40."""
    rows, cols = power.shape
    f = np.hypot(np.fft.fftfreq(rows, PIXEL_M)[:, None], np.fft.fftfreq(cols, PIXEL_M)[None, :])
    edges = np.geomspace(1 / LONG_M, 1 / SHORT_M, SPECTRUM_BINS + 1)
    which = np.digitize(f.ravel(), edges) - 1
    inside = (which >= 0) & (which < SPECTRUM_BINS)
    n = np.bincount(which[inside], minlength=SPECTRUM_BINS)
    used = n > 0
    frequency = np.bincount(which[inside], f.ravel()[inside], minlength=SPECTRUM_BINS)
    mean = np.bincount(which[inside], power.ravel()[inside], minlength=SPECTRUM_BINS)
    return frequency[used] / n[used], mean[used] / n[used]


def slope(frequency: FloatArray, power: FloatArray) -> float:
    """The exponent of a power law fitted to the annuli."""
    return float(np.polyfit(np.log10(frequency), np.log10(power), 1)[0])


def _parts(picture: FloatArray) -> list[FloatArray]:
    side = min(picture.shape) // 3
    return [
        picture[i * side : (i + 1) * side, j * side : (j + 1) * side]
        for i in range(3)
        for j in range(3)
    ]


def b5(synthetic: FloatArray, real: FloatArray, replicates: int) -> dict[str, Any]:
    """B5: the slope of the radial power spectrum, 40 to 800 m. The uncertainty resamples the
    spectra of 3 x 3 parts of the picture."""
    draws = rng_for(2).integers(0, 9, (replicates, 9))
    out: dict[str, Any] = {}
    for name in SPECTRUM_BANDS:
        entry: dict[str, Any] = {}
        resampled = {}
        for label, picture in (("synthetic", synthetic), ("real", real)):
            frequency, power = radial_spectrum(power_2d(picture[..., band(name)]))
            entry[f"slope_{label}"] = slope(frequency, power)
            entry[f"spectrum_{label}"] = {
                "cycles_per_m": frequency.tolist(),
                "power": power.tolist(),
            }
            small = [radial_spectrum(power_2d(p)) for p in _parts(picture[..., band(name)])]
            f_small = small[0][0]
            powers = np.array([p for _, p in small])
            resampled[label] = np.array([slope(f_small, powers[d].mean(0)) for d in draws])
            entry[f"u_slope_{label}"] = spread(resampled[label])
        entry["difference"] = entry["slope_synthetic"] - entry["slope_real"]
        entry["u_difference"] = spread(resampled["synthetic"] - resampled["real"])
        entry["limit"] = 0.3
        entry["pass"] = abs(entry["difference"]) <= 0.3
        out[name] = entry
    return {"bands": out, "status": verdict(all(v["pass"] for v in out.values()))}


# ----------------------------------------------------------------------------------- B6


def ndvi(picture: FloatArray) -> FloatArray:
    red, nir = picture[..., band("B04")], picture[..., band("B08")]
    with np.errstate(invalid="ignore", divide="ignore"):
        out: FloatArray = np.where(nir + red > 0, (nir - red) / (nir + red), np.nan)
    return out


def shifted_correlations(synthetic: FloatArray, real: FloatArray) -> FloatArray:
    """Pearson's r of ``real`` with ``synthetic`` moved by every circular shift ``(dr, dc)``,
    over the pixels both have, by cross-correlation in Fourier space."""
    a_ok, b_ok = np.isfinite(synthetic), np.isfinite(real)
    a = np.where(a_ok, synthetic, 0.0)
    b = np.where(b_ok, real, 0.0)
    a = a - a[a_ok].mean() * a_ok
    b = b - b[b_ok].mean() * b_ok

    def cross(fixed: NDArray[Any], moving: NDArray[Any]) -> FloatArray:
        product = np.fft.rfft2(fixed) * np.conj(np.fft.rfft2(moving))
        return np.fft.irfft2(product, s=fixed.shape)

    a1, b1 = a_ok.astype(float), b_ok.astype(float)
    n = np.rint(cross(b1, a1))
    sa, sb = cross(b1, a), cross(b, a1)
    saa, sbb = cross(b1, a**2), cross(b**2, a1)
    sab = cross(b, a)
    with np.errstate(invalid="ignore", divide="ignore"):
        top = sab - sa * sb / n
        bottom = np.sqrt(np.maximum((saa - sa**2 / n) * (sbb - sb**2 / n), 0))
        out: FloatArray = top / bottom
    return out


def far_shifts(shape: tuple[int, int]) -> BoolArray:
    """The circular shifts of 200 m or more."""
    dr, dc = (np.minimum(np.arange(n), n - np.arange(n)) for n in shape)
    out: BoolArray = np.hypot(dr[:, None], dc[None, :]) >= NULL_SHIFT_PX
    return out


def b6(synthetic: FloatArray, real: FloatArray, blocks: Blocks) -> dict[str, Any]:
    """B6: the correlation in B04, B08 and NDVI, at least 0.5 and above 99 % of those after every
    shift of 200 m or more."""
    pairs = {
        "B04": (synthetic[..., band("B04")], real[..., band("B04")]),
        "B08": (synthetic[..., band("B08")], real[..., band("B08")]),
        "NDVI": (ndvi(synthetic), ndvi(real)),
    }
    out: dict[str, Any] = {}
    for name, (a, b) in pairs.items():
        r = correlation(a, b)
        null = shifted_correlations(a, b)[far_shifts((a.shape[0], a.shape[1]))]
        q99 = float(np.percentile(null[np.isfinite(null)], 99))
        good = np.isfinite(a) & np.isfinite(b)
        x, y = np.where(good, a, 0.0), np.where(good, b, 0.0)
        sums = [
            blocks.sums(v, good)[blocks.draws].sum(1)
            for v in (np.ones(a.shape), x, y, x * x, y * y, x * y)
        ]
        n, sx, sy, sxx, syy, sxy = sums
        with np.errstate(invalid="ignore", divide="ignore"):
            replicate = (sxy - sx * sy / n) / np.sqrt((sxx - sx**2 / n) * (syy - sy**2 / n))
        out[name] = {
            "r": r,
            "u_r": spread(replicate),
            "null_p99": q99,
            "null_shifts": int(null.size),
            "limit": 0.5,
            "pass": bool(r >= 0.5 and r > q99),
        }
    return {"bands": out, "status": verdict(all(v["pass"] for v in out.values()))}


# --------------------------------------------------------------------- shown, no limit

RATIOS = (("B08", "B04"), ("B11", "B08"), ("B03", "B04"))


def shown(synthetic: FloatArray, real: FloatArray, blocks: Blocks) -> dict[str, Any]:
    """Histograms, band ratios and the spread of the differences. No limit."""
    edges = np.linspace(0.0, 0.6, 61)
    histograms = {
        label: {
            name: np.histogram(p[..., k][np.isfinite(p[..., k])], edges)[0].tolist()
            for k, name in enumerate(BANDS)
        }
        for label, p in (("synthetic", synthetic), ("real", real))
    }
    ratios: dict[str, Any] = {}
    for top, bottom in RATIOS:
        entry: dict[str, Any] = {}
        for label, p in (("synthetic", synthetic), ("real", real)):
            a, b = p[..., band(top)], p[..., band(bottom)]
            good = np.isfinite(a) & np.isfinite(b) & (b > 0)
            values = np.where(good, a / np.where(good, b, 1.0), 0.0)
            n = blocks.sums(np.ones(a.shape), good)[blocks.draws].sum(1)
            entry[label] = {
                "mean": float(values[good].mean()),
                "u_mean": spread(blocks.sums(values, good)[blocks.draws].sum(1) / n),
                "p05_p50_p95": np.percentile(values[good], [5, 50, 95]).tolist(),
            }
        ratios[f"{top}/{bottom}"] = entry
    difference = synthetic - real
    return {
        "histogram_bin_edges": edges.tolist(),
        "histograms": histograms,
        "band_ratios": ratios,
        "difference_p05_p50_p95": {
            name: np.nanpercentile(difference[..., k], [5, 50, 95]).tolist()
            for k, name in enumerate(BANDS)
        },
    }


def mean_difference(synthetic: FloatArray, real: FloatArray) -> FloatArray:
    """Synthetic less real, the mean over the ten bands: what the map of differences shows."""
    out: FloatArray = (synthetic - real).mean(axis=-1)
    return out


def largest_patches(difference: FloatArray, count: int = 3, side: int = 10) -> list[dict[str, Any]]:
    """The ``count`` squares of 100 m (on a grid of such squares) with the largest mean
    absolute difference: ``row``, ``column`` of the upper left pixel within ``difference``."""
    found = []
    for r in range(0, difference.shape[0] - side + 1, side):
        for c in range(0, difference.shape[1] - side + 1, side):
            part = difference[r : r + side, c : c + side]
            if np.isfinite(part).any():
                found.append((float(np.nanmean(part)), r, c))
    found.sort(key=lambda v: (-abs(v[0]), v[1], v[2]))
    return [{"row": r, "column": c, "mean_difference": v} for v, r, c in found[:count]]


def decide(
    measure: dict[str, Any],
    synthetic: FloatArray,
    real: FloatArray,
    used: Sequence[str],
    numbers: Sequence[float],
) -> None:
    """B1, B4, B5 and B6 are "not computed", neither passed nor failed, if over 10 % of the
    compared pixels lack data in a band the measure uses, or one of its numbers is not finite."""
    layers = [band(b) for b in used]
    good = np.isfinite(synthetic[..., layers]).all(-1) & np.isfinite(real[..., layers]).all(-1)
    missing = 1.0 - float(good.mean())
    measure["without_data"] = missing
    if missing > MAX_MISSING or not np.isfinite(numbers).all():
        measure["status"] = "not_computed"
        for entry in measure["bands"].values():
            entry["pass"] = None


def withhold(results: dict[str, Any], reason: str) -> None:
    """Take every verdict of B1 to B7 back (the numbers stay) and say why."""

    def clear(value: Any) -> None:
        if isinstance(value, dict):
            if "pass" in value:
                value["pass"] = None
            for inner_value in value.values():
                clear(inner_value)

    results["withheld"] = reason
    for i in range(1, 8):
        clear(results[f"B{i}"])
        results[f"B{i}"]["status"] = "withheld"


def stop_reason(registration: Mapping[str, Any]) -> str | None:
    """Why the design stops the study at this registration, if it does."""
    if registration["at_the_limit"]:
        return "the shift is at the limit of the search (3 pixels): the real one may be larger"
    if registration["above_15_m"]:
        return "the shift is above 15 m: the design stops the study until it is explained"
    return None


def compare(
    synthetic: FloatArray,
    real: FloatArray,
    shares: Mapping[str, FloatArray],
    edges: Sequence[Edge],
    *,
    replicates: int = 500,
    mask_shift: tuple[float, float] | None = None,
    note: Callable[[str], None] = lambda _: None,
) -> tuple[dict[str, Any], FloatArray]:
    """Register the synthetic picture to the real one and measure B1 to B7.

    Args:
        synthetic, real: ``(rows, columns, 10)`` whole pictures on the same grid.
        shares: each class's share of every pixel of the synthetic picture.
        edges: field edges from the map, in pixels of the whole picture.
        replicates: bootstrap draws.
        mask_shift: ``(east, south)`` pixels by which the classes move; ``None``: by this
            picture's own shift. With two pictures both use the headline's, so that all three
            images are read through the same masks.

    Returns:
        ``(results, the registered synthetic picture less its outer 4 pixels)``.
    """
    note("registration")
    east, south = find_shift(synthetic, real)
    u_east, u_south = shift_uncertainty(synthetic, real)
    moved = inner(shift_picture(synthetic, east, south))
    fixed = inner(real)
    classes_east, classes_south = (east, south) if mask_shift is None else mask_shift
    classes = {k: inner(v) for k, v in shift_shares(shares, classes_east, classes_south).items()}
    local: list[Edge] = [
        ((a - EDGE_PX + east, b - EDGE_PX + south), (c - EDGE_PX + east, d - EDGE_PX + south))
        for (a, b), (c, d) in edges
    ]
    blocks = Blocks.make((fixed.shape[0], fixed.shape[1]), replicates)
    length_m = PIXEL_M * math.hypot(east, south)
    note("B1 to B4")
    means, contrasts = b1_b4(moved, fixed, blocks)
    medians, angles = b2_b3(moved, fixed, classes, blocks)
    note("B5, B6")
    slopes = b5(moved, fixed, replicates)
    matching = b6(moved, fixed, blocks)
    note("B7")
    sharpness = b7(moved, fixed, local, replicates)
    for measure, used, numbers in (
        (means, BANDS, [v["difference"] for v in means["bands"].values()]),
        (contrasts, CONTRAST_BANDS, [v["ratio"] for v in contrasts["bands"].values()]),
        (slopes, SPECTRUM_BANDS, [v["difference"] for v in slopes["bands"].values()]),
        (matching, ("B04", "B08"), [v["r"] for v in matching["bands"].values()]),
    ):
        decide(measure, moved, fixed, used, numbers)
    results = {
        "masks": {
            "moved_east_px": classes_east,
            "moved_south_px": classes_south,
            "pure_pixels": {k: int(pure_pixels(classes[k]).sum()) for k in CLASSES},
        },
        "registration": {
            "east_px": east,
            "south_px": south,
            "east_m": east * PIXEL_M,
            "north_m": -south * PIXEL_M,
            "length_m": length_m,
            "u_east_px": u_east,
            "u_south_px": u_south,
            "bands": ["B04", "B08"],
            "at_the_limit": bool(max(abs(east), abs(south)) > MAX_SHIFT_PX - 0.01),
            "above_15_m": bool(length_m > SHIFT_FLAG_M),
        },
        "B1": means,
        "B2": medians,
        "B3": angles,
        "B4": contrasts,
        "B5": slopes,
        "B6": matching,
        "B7": sharpness,
        "shown": shown(moved, fixed, blocks),
        "largest_differences": largest_patches(mean_difference(moved, fixed)),
        "pixels": {
            "compared": int(fixed.shape[0] * fixed.shape[1]),
            "without_data": int((~np.isfinite(fixed).all(-1)).sum()),
        },
        "bootstrap": {
            "replicates": replicates,
            "block_seed": list(blocks.seed),
            "spectrum_seed": [SEED, STREAM, 2],
            "edge_seed": [SEED, STREAM, 3],
        },
    }
    if reason := stop_reason(results["registration"]):
        withhold(results, reason)
    return results, moved
