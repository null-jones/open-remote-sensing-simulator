"""Accuracy of the table against line-by-line on the held-out atmospheres, by band."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["REGIONS_NM", "BandAccuracy", "accuracy_report", "band_accuracy"]

FloatArray = NDArray[np.float64]

#: Named regions of the report (nm).
REGIONS_NM: tuple[tuple[str, float, float], ...] = (
    ("visible 400-680", 400, 680),
    ("O2 B 685-695", 685, 695),
    ("H2O 720", 715, 735),
    ("window 740-755", 740, 755),
    ("O2 A 760-770", 759, 771),
    ("H2O 820", 810, 840),
    ("window 850-885", 850, 885),
    ("H2O 940", 895, 985),
    ("window 990-1070", 990, 1070),
    ("H2O 1130", 1105, 1170),
    ("window 1200-1250", 1200, 1250),
    ("O2 1270", 1255, 1285),
    ("H2O 1400", 1340, 1480),
    ("window 1550-1750", 1550, 1750),
    ("H2O 1900", 1800, 1970),
    ("CO2 2000", 1990, 2080),
    ("window 2100-2250", 2100, 2250),
    ("CH4 2300", 2270, 2390),
    ("2400-2500", 2400, 2500),
    ("2500-2530", 2500, 2530),
)

#: A band is a window when its reference transmittance is at least this.
_WINDOW = 0.9
#: Below this transmittance a relative error says little; the absolute one is judged.
_OPAQUE = 0.05
_WINDOW_TARGET = 0.005
_ABSORPTION_TARGET = 0.02


@dataclass(frozen=True)
class BandAccuracy:
    """Errors of one set of bands over all held-out scenarios.

    Relative errors are of the band mean transmittance; where the reference is below 0.05 the
    absolute error stands in (``absolute / 0.05`` would overstate nothing that matters).
    """

    count: int
    window_max: float
    window_p99: float
    window_met: float
    absorption_max: float
    absorption_p99: float
    absorption_met: float
    absolute_max: float


def band_accuracy(reference: FloatArray, approximate: FloatArray) -> BandAccuracy:
    """``reference`` and ``approximate`` are band means, any matching shape."""
    error = np.abs(approximate - reference)
    opaque = reference < _OPAQUE
    relative = np.where(opaque, error, error / np.maximum(reference, _OPAQUE))
    window = reference >= _WINDOW

    def stats(mask: NDArray[np.bool_], target: float) -> tuple[float, float, float]:
        if not mask.any():
            return 0.0, 0.0, 1.0
        values = relative[mask]
        return (
            float(values.max()),
            float(np.quantile(values, 0.99)),
            float((values <= target).mean()),
        )

    return BandAccuracy(
        int(reference.size),
        *stats(window, _WINDOW_TARGET),
        *stats(~window, _ABSORPTION_TARGET),
        float(error.max()),
    )


def _bands(values: FloatArray, width: int) -> FloatArray:
    """Means over consecutive runs of ``width`` 1 nm cells (last axis; a remainder is left)."""
    n = values.shape[-1] // width * width
    return np.asarray(values[..., :n].reshape(*values.shape[:-1], -1, width).mean(axis=-1))


def accuracy_report(
    cell_edges_nm: FloatArray, reference: FloatArray, approximate: FloatArray
) -> str:
    """A text table by band width and by named region, from per-cell means
    ``(n_scenarios, n_cells)`` of 1 nm cells."""
    centre = 0.5 * (cell_edges_nm[:-1] + cell_edges_nm[1:])
    lines = [
        "Errors against line-by-line on held-out atmospheres. Targets: window bands "
        "(T >= 0.9) 0.5 %, absorption bands 2 % (absolute where T < 0.05).",
        f"{'bands':<22}{'win max':>9}{'win p99':>9}{'win met':>9}"
        f"{'abs max':>9}{'abs p99':>9}{'abs met':>9}{'max |dT|':>10}",
    ]

    def row(name: str, a: BandAccuracy) -> str:
        return (
            f"{name:<22}{a.window_max:>9.2%}{a.window_p99:>9.2%}{a.window_met:>9.1%}"
            f"{a.absorption_max:>9.2%}{a.absorption_p99:>9.2%}{a.absorption_met:>9.1%}"
            f"{a.absolute_max:>10.4f}"
        )

    for width in (1, 3, 10, 30):
        if reference.shape[-1] < width:
            continue
        a = band_accuracy(_bands(reference, width), _bands(approximate, width))
        lines.append(row(f"all, {width} nm", a))
    for width in (3, 10):
        lines.append(f"-- by region, {width} nm bands")
        for name, low, high in REGIONS_NM:
            use = (centre >= low) & (centre <= high)
            if use.sum() >= width:
                a = band_accuracy(
                    _bands(reference[:, use], width), _bands(approximate[:, use], width)
                )
                lines.append(row(name, a))
    return "\n".join(lines) + "\n"
