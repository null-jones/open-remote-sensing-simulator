"""WP-2.16e: the page about the Utrecht comparison says what ``utrecht_results.json`` says.

The results file is the oracle. The limits set beforehand are those of the design's table, the
shares of the causes those of ``utrecht_causes.md``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from validation.l5 import utrecht_figures

ROOT = Path(__file__).resolve().parents[2]
STORED = ROOT / "validation" / "l5" / "stored"
PAGE = ROOT / "docs" / "science" / "validation" / "sentinel2.md"
LIMITS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7")
VERDICTS = {"fail": "Failed", "pass": "Passed", "not_computed": "Not computed"}
#: design/sentinel2-comparison.md, the table B1 to B7
SET_BEFOREHAND = {
    "B1": [15, 0.015],
    "B2": [8, 10, 50],
    "B3": [0.10, 0.15],
    "B4": [0.67, 1.5, 1610],
    "B5": [40, 800, 0.3],
    "B6": [0.5, 99],
    "B7": [0.10, 5],
}
BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")


def _results() -> dict[str, Any]:
    found: dict[str, Any] = json.loads((STORED / "utrecht_results.json").read_text("utf-8"))
    return found


def _rows(text: str, first: str) -> dict[str, list[str]]:
    """The rows of the tables whose first cell matches ``first``: first cell to the others."""
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if re.fullmatch(first, cells[0]):
            assert cells[0] not in rows, f"{cells[0]} stands twice"
            rows[cells[0]] = cells[1:]
    return rows


def _numbers(cell: str) -> list[float]:
    return [float(n) for n in re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?", cell)]


def _relative(band: dict[str, float]) -> int:
    return round(100 * abs(band["difference"]) / band["real"])


def _measured(picture: dict[str, Any]) -> dict[str, list[float]]:
    """What each cell "Measured" holds, in the order it is written."""
    b1 = picture["B1"]["bands"]
    b2 = picture["B2"]["classes"]
    b3 = picture["B3"]["classes"]
    b4 = picture["B4"]["bands"]
    b5 = picture["B5"]["bands"]
    b6 = picture["B6"]["bands"]
    b7 = picture["B7"]
    judged2 = sum(c["judged"] for c in b2.values())
    judged3 = sum(c["judged"] for c in b3.values())
    b1_cell: list[float] = [sum(b["pass"] for b in b1.values()), len(b1)]
    b1_cell += [round(b1["B04"]["synthetic"], 3), round(b1["B04"]["real"], 3)]
    b1_cell += [_relative(b1["B04"]), 842]
    b1_cell += [round(b1["B08"]["synthetic"], 3), round(b1["B08"]["real"], 3)]
    b1_cell += [_relative(b1["B08"])]
    b2_cell: list[float] = [judged2, len(b2)]
    near_infrared = BANDS.index("B08")
    low = b2["grass"]["median_synthetic"][near_infrared] / b2["grass"]["median_real"][near_infrared]
    for name in ("grass", "water", "woods"):
        b2_cell += [b2[name]["bands_inside"], len(BANDS)]
        b2_cell += [round(100 * (1 - low))] if name == "grass" else []
    b2_cell += [b2["asphalt"]["pure_pixels"], b2["roofs"]["pure_pixels"], 50]
    b5_cell: list[float] = []
    for name in ("B04", "B08"):
        band = b5[name]
        b5_cell += [round(band[k], 2) for k in ("slope_synthetic", "slope_real", "difference")]
    return {
        "B1": b1_cell,
        "B2": b2_cell,
        "B3": [judged3, len(b3)]
        + [round(b3[n]["angle_rad"], 3) for n in ("grass", "woods", "water")]
        + [50],
        "B4": [
            round(b4["B04"]["ratio"], 2),
            round(b4["B08"]["ratio"], 2),
            1610,
            round(b4["B11"]["ratio"], 2),
        ],
        "B5": b5_cell,
        "B6": [round(b6["B04"]["r"], 3), 0.5, round(b6["B08"]["r"], 2), round(b6["NDVI"]["r"], 2)],
        "B7": [b7["edges_usable_in_both"], b7["edges_from_map"]],
    }


def limit_problems(page: str, results: dict[str, Any]) -> list[str]:
    """Where the table of limits differs from the results, or lacks a limit."""
    rows = _rows(page, r"B[1-7]")
    problems = [f"{name} is not on the page" for name in LIMITS if name not in rows]
    headline = results["pictures"][results["headline"]]
    measured = _measured(headline)
    for name, cells in rows.items():
        _, limit, found, second, first = cells
        if _numbers(limit) != SET_BEFOREHAND[name]:
            problems.append(f"{name}: limit {_numbers(limit)}")
        if _numbers(found) != measured[name]:
            problems.append(f"{name}: measured {_numbers(found)}, results {measured[name]}")
        for label, cell in (("second", second), ("first", first)):
            verdict = results["pictures"][label]["limits"][name].split(",")[0]
            if cell != VERDICTS[verdict]:
                problems.append(f"{name}: {label} picture {cell!r}, results {verdict!r}")
    return problems


def band_problems(page: str, results: dict[str, Any]) -> list[str]:
    """Where the table of the ten bands differs from the results."""
    rows = _rows(page, r"B\d\d|B8A")
    bands = results["pictures"][results["headline"]]["B1"]["bands"]
    problems = [f"{name} is not on the page" for name in BANDS if name not in rows]
    for name, cells in rows.items():
        written = [float(c) for c in cells[1:]]
        wanted = [round(bands[name][k], 3) for k in ("real", "synthetic", "difference")]
        if written != wanted:
            problems.append(f"{name}: {written}, results {wanted}")
    return problems


def cause_problems(page: str, results: dict[str, Any], causes: str) -> list[str]:
    """Where the causes differ from ``utrecht_causes.md``, or their total from the results."""
    problems = []
    accounts = []
    for text in (page, causes):
        lines = [x for x in text.splitlines() if x.startswith("|")]
        start = next(i for i, x in enumerate(lines) if x.startswith("| Cause,"))
        rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines[start + 2 : start + 10]]
        # a range is written low to high; its signs are those of the value before it
        accounts.append(
            [
                [(v[0], sorted(abs(n) for n in v[1:])) for v in map(_numbers, row[1:])]
                for row in rows
            ]
        )
    if accounts[0] != accounts[1]:
        problems.append("the causes are not those of utrecht_causes.md")
    bands = results["pictures"][results["headline"]]["B1"]["bands"]
    total = _rows(page, r"Total \(measured\)")["Total (measured)"]
    wanted = [round(bands[b]["difference"], 3) for b in ("B04", "B08")]
    if [float(c.strip("*")) for c in total] != wanted:
        problems.append(f"the total is {total}, results {wanted}")
    return problems


def _page() -> str:
    return PAGE.read_text("utf-8")


def test_wp216e_the_page_lists_all_seven_limits() -> None:
    assert sorted(_rows(_page(), r"B[1-7]")) == list(LIMITS)


def test_wp216e_the_numbers_on_the_page_are_those_of_the_results() -> None:
    results = _results()
    page = _page()
    causes = (STORED / "utrecht_causes.md").read_text("utf-8")
    assert limit_problems(page, results) == []
    assert band_problems(page, results) == []
    assert cause_problems(page, results, causes) == []
    headline = results["pictures"][results["headline"]]
    assert f"moved by {headline['registration']['length_m']:.1f} m" in page
    assert all(b["r"] > b["null_p99"] for b in headline["B6"]["bands"].values())


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("56 % too bright. Near", "46 % too bright. Near"),
        ("woods 0.291", "woods 0.191"),
        ("near infrared 0.63", "near infrared 0.73"),
        ("Within 15 %", "Within 25 %"),
        ("| Not computed | Not computed |", "| Passed | Not computed |"),
        ("| B06 | 740 | 0.229 |", "| B06 | 740 | 0.239 |"),
        ("+0.009 (0.007", "+0.008 (0.007"),
        ("**-0.056**", "**-0.046**"),
    ],
)
def test_wp216e_an_altered_number_is_found(old: str, new: str) -> None:
    page = _page()
    assert page.count(old) >= 1
    altered = page.replace(old, new, 1)
    results = _results()
    causes = (STORED / "utrecht_causes.md").read_text("utf-8")
    found = limit_problems(altered, results) + band_problems(altered, results)
    assert found + cause_problems(altered, results, causes)


@pytest.mark.parametrize("name", LIMITS)
def test_wp216e_a_dropped_limit_is_found(name: str) -> None:
    kept = "\n".join(x for x in _page().splitlines() if not x.startswith(f"| {name} |"))
    assert f"{name} is not on the page" in limit_problems(kept, _results())


@pytest.mark.parametrize(
    "path",
    ["README.md", "docs/science/trust.md", "src/orss/mcp/content.py", "CHANGELOG.md"],
)
def test_wp216e_other_texts_give_the_same_red_error(path: str) -> None:
    results = _results()
    red = _relative(results["pictures"][results["headline"]]["B1"]["bands"]["B04"])
    assert f"{red} % too bright" in " ".join((ROOT / path).read_text("utf-8").split())


def test_wp216e_every_picture_of_the_page_carries_its_credits() -> None:
    blocks = re.split(r"\n\s*\n", _page())
    shown = [i for i, b in enumerate(blocks) if b.startswith("![")]
    assert len(shown) == 5
    for i in shown:
        path = re.search(r"\]\(([^)]+)\)", blocks[i])
        assert path is not None
        assert (PAGE.parent / path[1]).is_file()
        assert "contains modified copernicus sentinel data 2025" in blocks[i + 1].lower()
        assert "© OpenStreetMap contributors" in blocks[i + 1]


def test_wp216e_the_notes_under_the_table_are_those_of_the_results() -> None:
    headline = _results()["pictures"]["second"]
    page = _page()
    slope = headline["B5"]["bands"]["B04"]
    match = headline["B6"]["bands"]["B04"]
    assert f"{slope['difference']:.2f} ± {slope['u_difference']:.2f}" in page
    assert f"{match['r']:.3f} ± {match['u_r']:.3f}" in page
    edges = headline["B7"]["measurements"]
    assert len(edges) == 4
    assert sum(e["mtf_synthetic"] > e["mtf_real"] for e in edges) == 3
    assert "On three of these the simulation was sharper, on one blunter" in page


def test_wp216e_the_caption_gives_the_limits_the_figure_was_made_with() -> None:
    red, green, blue = utrecht_figures.TRUE_COLOUR.values()
    wanted = ", ".join(
        f"{name} {low:g}\u2013{high:.2f}"
        for name, (low, high) in (("red", red), ("green", green), ("blue", blue))
    )
    assert f"({wanted})" in _page()
