"""The errors of :class:`orss.materials.GapBridge`, measured on the OpenSpecLib release.

Spectra that are complete from 400 to 2500 nm (outside the water-vapour bands) are cut, the cut
is filled by the library's own ``bridge_row`` and compared with what was measured. The result is
``src/orss/materials/catalog/fill_errors.yaml``, which runs quote, and the tables of
``docs/science/physics/gap-filling.md``.

    mise exec -- uv run python validation/gap_filling/measure.py $ORSS_OPENSPECLIB_DIR [--write]

Held-out check: the spectra are split in two by material name (no name on both sides). The two
free choices of the end rule, the slope window and the floor, are compared on half A alone and the
chosen pair is then measured on half B.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from orss.materials import (
    OPAQUE_WATER_VAPOUR_NM,
    GapBridge,
    MaterialPack,
    bridging,
    build_pack,
    load_starter_definition,
)

COLLECTIONS = ("usgs_splib07", "ecostress", "slum", "madlib", "ecosis")
END_WIDTHS_NM = (25, 55, 75, 100)
START_WIDTHS_NM = (10, 25)
#: the stretches that field spectrometers in the release leave out around the water bands
VAPOUR_GAPS_NM = {1400: (1340.0, 1450.0), 1900: (1790.0, 1970.0)}
GAP_WIDTHS_NM = (10, 25, 50)
GAP_CENTRES_NM = (500.0, 700.0, 765.0, 937.5, 1100.0, 1250.0, 1650.0, 2100.0, 2250.0)
CLASS_OF_CATEGORY = {
    "vegetation": "vegetation",
    "npv": "npv",
    "soil": "soil",
    "rock": "rock",
    "snow_ice": "snow",
    "man_made": "man_made",
}


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")


def population(folder: Path) -> tuple[MaterialPack, NDArray[np.intp]]:
    definition = load_starter_definition()
    selection = definition.request.selection.model_copy(
        update={"categories": list(CLASS_OF_CATEGORY), "include_simulated": False}
    )
    pack = build_pack(
        [folder / f"{name}.parquet" for name in COLLECTIONS],
        definition.grid(),
        request=definition.request.model_copy(update={"selection": selection}),
    )
    w = pack.grid.wavelength_nm
    water = ((w > 1340) & (w < 1460)) | ((w > 1790) & (w < 1960))
    return pack, np.flatnonzero(np.isfinite(pack.values[:, ~water]).all(axis=1))


def class_of(pack: MaterialPack, row: int) -> str:
    record = pack.get(pack.ids[row]).record
    # concrete is a mineral surface: its guards apply, and it has its own row
    if record.material_category == "man_made" and "concrete" in record.material_name.lower():
        return "pavement.concrete"
    return CLASS_OF_CATEGORY[record.material_category]


def errors(
    pack: MaterialPack,
    rows: NDArray[np.intp],
    cut: NDArray[np.bool_],
    rule: GapBridge,
    left_out: NDArray[np.bool_] | None = None,
) -> dict[str, list[tuple[NDArray[np.float64], NDArray[np.float64]]]]:
    """``(absolute error, truth)`` over the cut, one pair per filled spectrum, by error
    group."""
    found: dict[str, list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = defaultdict(list)
    w = pack.grid.wavelength_nm
    outside = np.zeros(w.size, dtype=bool) if left_out is None else left_out
    for row in rows.tolist():
        truth = pack.values[row].astype(np.float64)
        if not np.isfinite(truth[cut]).all():
            continue
        short = truth.copy()
        short[cut] = np.nan
        class_name = class_of(pack, row)
        green = bridging._is_green(short, w, class_name, rule)
        if bridging.bridge_row(short, pack.grid, cut & ~outside, outside, class_name, rule) is None:
            continue
        group = bridging.error_group(class_name, green)
        found[group].append((np.abs(short[cut] - truth[cut]), truth[cut]))
    return found


def cuts(w: NDArray[np.float64]) -> dict[tuple[str, int], list[NDArray[np.bool_]]]:
    out: dict[tuple[str, int], list[NDArray[np.bool_]]] = {}
    for width in END_WIDTHS_NM:
        out["end", width] = [w > 2500 - width]
    for width in START_WIDTHS_NM:
        out["start", width] = [w < 400 + width]
    for width in GAP_WIDTHS_NM:
        count = width // 5
        out["gap", width] = [(w >= c - 2.5 * count) & (w < c + 2.5 * count) for c in GAP_CENTRES_NM]
    return out


Table = dict[str, dict[str, dict[int, tuple[float, float, float, int]]]]


def _summary(cells: list[tuple[float, float]]) -> tuple[float, float, float, int]:
    """``(median level, p95 error, worst error, fills)`` of ``(error, level)`` pairs."""
    e, level = np.array(cells).T
    return float(np.median(level)), float(np.percentile(e, 95)), float(e.max()), len(cells)


def table(pack: MaterialPack, rows: NDArray[np.intp], rule: GapBridge) -> Table:
    """``kind -> group -> width -> (median level, p95, worst, fills)``. The error of a fill is
    the one at the far edge of an end, and at the worst point of a gap."""
    result: Table = {}
    # limits are lifted so that every width is measured for every group
    free = replace(rule, max_end_nm=100.0)
    for (kind, width), masks in cuts(pack.grid.wavelength_nm).items():
        together: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for cut in masks:
            for group, found in errors(pack, rows, cut, free).items():
                for e, truth in found:
                    at = {"end": e.size - 1, "start": 0, "gap": int(np.argmax(e))}[kind]
                    together[group].append((float(e[at]), float(truth[at])))
        for group, cells in together.items():
            result.setdefault(kind, {}).setdefault(group, {})[width] = _summary(cells)
    return result


def vapour_table(pack: MaterialPack, rows: NDArray[np.intp], rule: GapBridge) -> Table:
    """Gaps over a water-vapour band, on spectra measured inside it too: the worst error in the
    needed part (outside the band a run leaves out) and inside it. Keyed by the band."""
    w = pack.grid.wavelength_nm
    left_out = np.zeros(w.size, dtype=bool)
    for low, high in OPAQUE_WATER_VAPOUR_NM:
        left_out |= (w > low) & (w < high)
    everywhere = rows[np.isfinite(pack.values[rows]).all(axis=1)]
    _say(f"complete inside the water bands too: {everywhere.size}")
    result: Table = {}
    for band, (low, high) in VAPOUR_GAPS_NM.items():
        cut = (w >= low) & (w <= high)
        for group, found in errors(pack, everywhere, cut, rule, left_out).items():
            for kind, part in (("vapour_needed", ~left_out[cut]), ("vapour_inside", left_out[cut])):
                cells = []
                for e, truth in found:
                    at = int(np.flatnonzero(part)[np.argmax(e[part])])
                    cells.append((float(e[at]), float(truth[at])))
                result.setdefault(kind, {}).setdefault(group, {})[band] = _summary(cells)
    return result


def noisy_ends(pack: MaterialPack, rows: NDArray[np.intp]) -> None:
    """p95 and worst error of the end rule by slope window, with and without noise of 1 % of the
    signal on the measured values (the truth compared with has none)."""
    w = pack.grid.wavelength_nm
    outside = np.zeros(w.size, dtype=bool)
    _say("\n## slope window under noise: p95 / worst (all complete spectra)")
    for noise in (0.0, 0.01):
        for width in (55, 75, 100):
            cut = w > 2500 - width
            for window in (10.0, 25.0, 50.0):
                rule = replace(GapBridge(), end_slope_nm=window, max_end_nm=100.0)
                rng = np.random.default_rng(np.random.SeedSequence(7))
                found: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
                for row in rows.tolist():
                    truth = pack.values[row].astype(np.float64)
                    short = truth * (1.0 + noise * rng.standard_normal(truth.size))
                    short[cut] = np.nan
                    name = class_of(pack, row)
                    group = bridging.error_group(name, bridging._is_green(short, w, name, rule))
                    if bridging.bridge_row(short, pack.grid, cut, outside, name, rule) is not None:
                        found[group].append(np.abs(short[cut] - truth[cut]))
                cells = ", ".join(
                    f"{g} {np.percentile(np.concatenate(e), 95):.3f}/{np.concatenate(e).max():.2f}"
                    for g, e in sorted(found.items())
                )
                _say(f"noise {noise:.2f} width {width} nm window {window:.0f} nm: {cells}")


def show(title: str, result: Table) -> None:
    _say(f"\n## {title}: median level / p95 / worst absolute error (fills measured)")
    for kind, groups in result.items():
        for group, widths in sorted(groups.items()):
            cells = [
                f"{w} nm {m:.3f}/{p:.3f}/{x:.2f} ({n})"
                for w, (m, p, x, n) in sorted(widths.items())
            ]
            _say(f"{kind:13s} {group:17s} " + "; ".join(cells))


def main(argv: list[str]) -> int:
    pack, rows = population(Path(argv[0]))
    names = sorted({pack.get(pack.ids[r]).record.material_name for r in rows.tolist()})
    half = {name: index % 2 for index, name in enumerate(names)}
    side = np.array([half[pack.get(pack.ids[r]).record.material_name] for r in rows.tolist()])
    a, b = rows[side == 0], rows[side == 1]
    _say(
        f"pool {len(pack)}, complete {rows.size}, material names {len(names)}, "
        f"A {a.size}, B {b.size}"
    )

    _say("\n## choice on half A alone: p95 of an end of 75 nm, by (slope window, falling only)")
    cut = pack.grid.wavelength_nm > 2425
    for window in (10.0, 25.0, 50.0, 100.0):
        rule = replace(GapBridge(), end_slope_nm=window, max_end_nm=100.0)
        found = {g: [e for e, _ in f] for g, f in errors(pack, a, cut, rule).items()}
        _say(
            f"{window:5.0f} nm "
            + ", ".join(
                f"{g} {np.percentile(np.concatenate(e), 95):.3f}" for g, e in sorted(found.items())
            )
        )
    noisy_ends(pack, rows)
    show("half A (choices made here)", table(pack, a, GapBridge()))
    show("half B (held out)", table(pack, b, GapBridge()))
    everything = table(pack, rows, GapBridge())
    everything.update(vapour_table(pack, rows, GapBridge()))
    show("all", everything)

    if "--write" in argv:
        p95 = {
            kind: {
                g: {w: round(v[1], 3) for w, v in widths.items()} for g, widths in groups.items()
            }
            for kind, groups in everything.items()
        }
        target = Path(bridging.__file__).parent / "catalog" / "fill_errors.yaml"
        target.write_text(
            "# 95th percentile of the absolute reflectance error of a filled value, by group and\n"
            "# width in nm (vapour_*: by water band): at the far edge of an end, at the worst\n"
            "# point of a gap. Written by validation/gap_filling/measure.py (OpenSpecLib v0.3.0).\n"
            + yaml.safe_dump({"p95": p95}, sort_keys=True)
        )
        _say(f"written {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
