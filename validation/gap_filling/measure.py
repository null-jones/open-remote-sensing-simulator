"""The errors of :class:`orss.materials.GapBridge`, measured on the OpenSpecLib release.

Spectra that are complete from 400 to 2500 nm (outside the water-vapour bands) are cut, the cut
is filled by the library's own ``bridge_row`` and compared with what was measured. The result is
``src/orss/materials/catalog/fill_errors.yaml``, which runs quote, and the tables of
``docs/physics/gap-filling.md``.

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
    GapBridge,
    MaterialPack,
    bridging,
    build_pack,
    load_starter_definition,
)

COLLECTIONS = ("usgs_splib07", "ecostress", "slum", "madlib", "ecosis")
END_WIDTHS_NM = (25, 55, 75, 100)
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


def errors(
    pack: MaterialPack, rows: NDArray[np.intp], cut: NDArray[np.bool_], rule: GapBridge
) -> dict[str, list[NDArray[np.float64]]]:
    """Absolute error of every filled value, by error group."""
    found: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
    w = pack.grid.wavelength_nm
    outside = np.zeros(w.size, dtype=bool)
    for row in rows.tolist():
        truth = pack.values[row].astype(np.float64)
        if not np.isfinite(truth[cut]).all():
            continue
        short = truth.copy()
        short[cut] = np.nan
        class_name = CLASS_OF_CATEGORY[pack.get(pack.ids[row]).record.material_category]
        green = bridging._ndvi(short, w) >= rule.green_ndvi
        if bridging.bridge_row(short, pack.grid, cut, outside, class_name, rule) is None:
            continue
        group = bridging.error_group(class_name, green)
        found[group].append(np.abs(short[cut] - truth[cut]))
    return found


def cuts(w: NDArray[np.float64]) -> dict[tuple[str, int], list[NDArray[np.bool_]]]:
    out: dict[tuple[str, int], list[NDArray[np.bool_]]] = {}
    for width in END_WIDTHS_NM:
        out["end", width] = [w > 2500 - width]
    for width in GAP_WIDTHS_NM:
        count = width // 5
        out["gap", width] = [(w >= c - 2.5 * count) & (w < c + 2.5 * count) for c in GAP_CENTRES_NM]
    return out


def table(
    pack: MaterialPack, rows: NDArray[np.intp], rule: GapBridge
) -> dict[str, dict[str, dict[int, tuple[float, float, float, int]]]]:
    """``kind -> group -> width -> (bias-free mean, p95, worst, spectra)``."""
    result: dict[str, dict[str, dict[int, tuple[float, float, float, int]]]] = {}
    # limits are lifted so that every width is measured for every group
    free = replace(rule, max_end_nm=100.0)
    for (kind, width), masks in cuts(pack.grid.wavelength_nm).items():
        together: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
        for cut in masks:
            for group, found in errors(pack, rows, cut, free).items():
                together[group] += found
        for group, found in together.items():
            e = np.concatenate(found)
            result.setdefault(kind, {}).setdefault(group, {})[width] = (
                float(e.mean()),
                float(np.percentile(e, 95)),
                float(e.max()),
                len(found),
            )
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
                    record = pack.get(pack.ids[row]).record
                    name = CLASS_OF_CATEGORY[record.material_category]
                    group = bridging.error_group(name, bridging._ndvi(short, w) >= rule.green_ndvi)
                    if bridging.bridge_row(short, pack.grid, cut, outside, name, rule) is not None:
                        found[group].append(np.abs(short[cut] - truth[cut]))
                cells = ", ".join(
                    f"{g} {np.percentile(np.concatenate(e), 95):.3f}/{np.concatenate(e).max():.2f}"
                    for g, e in sorted(found.items())
                )
                _say(f"noise {noise:.2f} width {width} nm window {window:.0f} nm: {cells}")


def show(
    title: str, result: dict[str, dict[str, dict[int, tuple[float, float, float, int]]]]
) -> None:
    _say(f"\n## {title}: mean / p95 / worst absolute error (fills measured)")
    for kind, groups in result.items():
        for group, widths in sorted(groups.items()):
            cells = [
                f"{w} nm {m:.3f}/{p:.3f}/{x:.2f} ({n})"
                for w, (m, p, x, n) in sorted(widths.items())
            ]
            _say(f"{kind:3s} {group:17s} " + "; ".join(cells))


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
        found = errors(pack, a, cut, rule)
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
            "# width in nm. Written by validation/gap_filling/measure.py (OpenSpecLib v0.3.0).\n"
            + yaml.safe_dump({"p95": p95}, sort_keys=True)
        )
        _say("written", target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
