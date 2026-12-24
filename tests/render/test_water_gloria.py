"""WP-8.5a: simulated water reflectance against measured waters, GLORIA.

M. K. Lehmann et al., "GLORIA - A globally representative hyperspectral in situ dataset for
optical sensing of water quality", Sci. Data 10, 100 (2023); data doi:10.1594/PANGAEA.948492,
CC BY 4.0. For validation only: not in the repository. ``ORSS_WATER_DATA`` names the folder
that holds ``gloria/GLORIA-2022.zip``. Records flagged by GLORIA are left out.
"""

from __future__ import annotations

import csv
import io
import os
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from tests.render.test_water_constituents import optics, reflectance

pytestmark = pytest.mark.external


@lru_cache(maxsize=1)
def gloria() -> dict[str, np.ndarray]:
    root = os.environ.get("ORSS_WATER_DATA")
    if not root:
        pytest.skip("set ORSS_WATER_DATA to the folder of the water data")
    with zipfile.ZipFile(Path(root) / "gloria" / "GLORIA-2022.zip") as archive:

        def rows(name: str) -> csv.DictReader[str]:
            raw = archive.open(f"GLORIA_2022/{name}.csv")
            return csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))

        def number(text: str | None) -> float:
            try:
                return float(text or "")
            except ValueError:
                return np.nan

        flagged = {r["GLORIA_ID"] for r in rows("GLORIA_qc_flags") if r["Flagged"] == "1"}
        meta = {
            r["GLORIA_ID"]: (number(r["Chla"]), number(r["TSS"]))
            for r in rows("GLORIA_meta_and_lab")
        }
        found = [
            (*meta[r["GLORIA_ID"]], *(number(r[f"Rrs_{w}"]) for w in (665, 705, 865)))
            for r in rows("GLORIA_Rrs")
            if r["GLORIA_ID"] not in flagged
        ]
    values = np.array(found)
    return dict(zip(("chl", "tss", "r665", "r705", "r865"), values.T, strict=True))


def near(values: np.ndarray, target: float) -> np.ndarray:
    """Within a factor 1.5 of ``target``."""
    return (values > target / 1.5) & (values < target * 1.5)


#: chlorophyll of the bloom (mg/m^3), and the suspended matter (mg/L) of measured waters with
#: that much chlorophyll (GLORIA's medians): "similar turbidity"
BLOOMS = [(5.0, 5.0), (20.0, 9.0), (50.0, 15.0), (100.0, 25.0)]


@pytest.mark.parametrize(("chlorophyll", "suspended"), BLOOMS)
def test_the_red_edge_ratio_of_a_bloom_is_among_the_measured(
    chlorophyll: float, suspended: float
) -> None:
    data = gloria()
    alike = (
        near(data["chl"], chlorophyll)
        & (data["tss"] > suspended / 3)
        & (data["tss"] < suspended * 3)
    )
    measured = data["r705"][alike] / data["r665"][alike]
    measured = measured[np.isfinite(measured)]
    assert measured.size > 100
    low, high = np.percentile(measured, [10, 90])
    # the suspended matter beyond the algae's own weight (about 0.1 mg per mg chlorophyll)
    minerals = max(suspended - 0.1 * chlorophyll, 0.0)
    water = optics(
        cyanobacteria_chlorophyll_mg_m3=chlorophyll,
        minerals_mg_l=minerals,
        dissolved_440_per_m=0.8,
    )
    red, edge = reflectance(water, np.array([665.0, 705.0]))
    print(  # noqa: T201
        f"C={chlorophyll}: {edge / red:.2f}; GLORIA 10-90 % {low:.2f}-{high:.2f}, n={measured.size}"
    )
    assert low < edge / red < high


@pytest.mark.parametrize("minerals", [1.0, 10.0, 50.0])
def test_the_near_infrared_of_muddy_water_is_within_twice_the_measured_median(
    minerals: float,
) -> None:
    data = gloria()
    measured = data["r865"][near(data["tss"], minerals)]
    measured = measured[np.isfinite(measured)]
    assert measured.size > 90
    median = float(np.median(measured))
    ours = float(reflectance(optics(minerals_mg_l=minerals), np.array([865.0]))[0])
    print(  # noqa: T201
        f"{minerals} mg/L: {ours:.2e}; GLORIA median {median:.2e}, n={measured.size}"
    )
    assert median / 2 < ours < median * 2
