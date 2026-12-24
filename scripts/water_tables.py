"""Rebuild the phytoplankton absorption table of the package from the measured cultures.

    mise exec -- uv run python scripts/water_tables.py <path to clementson/mmc1.xlsx>

The source is table mmc1 of L. A. Clementson and B. Wojtasiewicz, "Dataset on the in vivo
absorption characteristics and pigment composition of various phytoplankton species", Data in
Brief 25, 104020 (2019), doi:10.1016/j.dib.2019.104020, CC BY 4.0. It holds the absorption
coefficient, m^-1, of each culture and its chlorophyll-a concentration, mg m^-3.

Method: each culture's absorption divided by its chlorophyll (``a*``, m^2 mg^-1), read on a
2 nm grid from 400 to 800 nm. Cyanobacteria: the one culture, Synechococcus CS-94. The other
phytoplankton: the mean of each algal class, then the mean of the classes (so the many
dinoflagellate cultures do not rule it), with the standard deviation between cultures. Left
out: the red alga (Rhodophyceae; phycoerythrin, unusual in natural water) and one
G. catenatum culture (CS 309/3) whose absorption is negative from 500 to 650 nm. Negative
values left by noise in the mean are set to 0.
"""

from __future__ import annotations

import hashlib
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

SHA256 = "c62170911b8c4dc249d0cfea57c76f742d86dde81ba8cf8f8ae2207009ccf9b0"
OUT = Path(__file__).parents[1] / "src/orss/render/water_data/phytoplankton_absorption.csv"
GRID_NM = np.arange(400.0, 801.0, 2.0)
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _rows(path: Path) -> list[dict[int, str]]:
    """The first sheet of an ``.xlsx`` file, each row as ``{column number: text}``."""
    with zipfile.ZipFile(path) as book:
        shared = [
            "".join(t.text or "" for t in item.iter(f"{_NS}t"))
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")).iter(f"{_NS}si")  # noqa: S314
        ]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))  # noqa: S314 - SHA-256 checked
    rows = []
    for row in sheet.iter(f"{_NS}row"):
        cells: dict[int, str] = {}
        for cell in row.iter(f"{_NS}c"):
            value = cell.find(f"{_NS}v")
            if value is None or value.text is None:
                continue
            column = 0
            for letter in cell.get("r", "").rstrip("0123456789"):
                column = column * 26 + ord(letter) - 64
            text = shared[int(value.text)] if cell.get("t") == "s" else value.text
            cells[column - 1] = text
        rows.append(cells)
    return rows


def cultures(path: Path) -> list[tuple[str, str, str, np.ndarray]]:
    """``(species, collection code, class, a* on GRID_NM)`` of every culture."""
    rows = _rows(path)
    head = next(i for i, row in enumerate(rows) if "Wavelength" in row.get(0, ""))
    names, codes, classes, chlorophyll = (
        next(row for row in rows if row.get(0, "").startswith(label))
        for label in ("culture", "collection code", "algae class", "chl-a conc")
    )
    found = []
    for column in sorted(names):
        if column == 0 or not names[column].strip() or column not in chlorophyll:
            continue
        # the wavelengths of a block stand in the first column of that block
        at = max(c for c, text in rows[head].items() if c <= column and "Wavelength" in text)
        pairs = [
            (float(row[at]), float(row[column]))
            for row in rows[head + 1 :]
            if row.get(at) and row.get(column)
        ]
        wavelength, absorption = np.array(sorted(pairs)).T
        specific = np.interp(GRID_NM, wavelength, absorption) / float(chlorophyll[column])
        found.append((names[column].strip(), codes[column], classes[column].strip(), specific))
    return found


def table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(algae mean, algae standard deviation, cyanobacteria)``, m^2 mg^-1, on GRID_NM."""
    algae: dict[str, list[np.ndarray]] = {}
    cyano = []
    for _, code, group, specific in cultures(path):
        kind = group.split()[0]
        if kind == "Cyanophyceae":
            cyano.append(specific)
        elif kind != "Rhodophyceae" and code != "CS 309/3":
            algae.setdefault(kind, []).append(specific)
    mean = np.mean([np.mean(group, axis=0) for group in algae.values()], axis=0)
    spread = np.std([s for group in algae.values() for s in group], axis=0, ddof=1)
    (single,) = cyano
    return np.maximum(mean, 0), spread, np.maximum(single, 0)


def main(argv: list[str]) -> None:
    source = Path(argv[1])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{source.name}: not the file of the citation (sha256 {digest})")
    mean, spread, cyano = table(source)
    lines = [
        "# Chlorophyll-specific absorption a*, m^2 mg^-1, derived by scripts/water_tables.py from",
        "# Clementson and Wojtasiewicz, Data in Brief 25, 104020 (2019),",
        "# doi:10.1016/j.dib.2019.104020, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).",
        "# Changed: divided by chlorophyll-a, resampled to 2 nm, averaged (see README.md).",
        "wavelength_nm,algae_m2_mg,algae_std_m2_mg,cyanobacteria_m2_mg",
    ]
    lines += [
        f"{w:.0f},{a:.6f},{s:.6f},{c:.6f}"
        for w, a, s, c in zip(GRID_NM, mean, spread, cyano, strict=True)
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv)
