"""WP-2.10q: the survey in docs/science/paving-survey.md and the draws against published
measurements of surfaces in use, on the real release (``ORSS_OPENSPECLIB_DIR``)."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from orss.materials.starter import starter_pack
from orss.scene import paving
from orss.services.osm_scene.materials import DRAWN

pytestmark = pytest.mark.external

_DIRECTORY = os.environ.get("ORSS_OPENSPECLIB_DIR")
_PAGE = Path(__file__).parents[3] / "docs" / "science" / "paving-survey.md"
_BANDS = (450.0, 550.0, 650.0, 850.0, 1650.0, 2200.0)
_SKIP = pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")


@pytest.fixture(scope="module")
def spectra() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pack = starter_pack()
    wavelength = pack.grid.wavelength_nm
    found = {}
    for record, row in zip(pack.records, pack.values, strict=True):
        keep = ~np.isnan(row)
        found[record.spectrum_id] = (wavelength[keep], row[keep].astype(float))
    return found


def _bands(spectrum: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return np.interp(_BANDS, *spectrum)


def _solar(spectrum: tuple[np.ndarray, np.ndarray]) -> float:
    """Weighted by a 5772 K blackbody over the pack's 400 to 2500 nm."""
    wavelength, values = spectrum
    weight = 1 / (wavelength**5 * np.expm1(1.4388e7 / (wavelength * 5772)))
    return float((weight * values).sum() / weight.sum())


def _family(spectra: dict[str, Any], name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Share-weighted mean and spread of the bands, and the solar mean, of a family."""
    variants = paving.FAMILIES[name].values()
    share = np.array([v.share for v in variants])
    bands = np.array([_bands(spectra[v.spectrum_id]) for v in variants])
    mean = share @ bands
    solar = float(share @ np.array([_solar(spectra[v.spectrum_id]) for v in variants]))
    return mean, np.sqrt(share @ (bands - mean) ** 2), solar


@_SKIP
def test_the_table_of_the_survey_is_what_the_pack_holds(spectra: dict[str, Any]) -> None:
    rows = re.findall(r"^\| `([^`]+)` \|((?:[^|]*\|){3})((?:[^|]*\|){7})$", _PAGE.read_text(), re.M)
    assert len(rows) > 60
    for spectrum_id, _, numbers in rows:
        stated = [float(x) for x in numbers.split("|")[:7]]
        found = [*_bands(spectra[spectrum_id]), _solar(spectra[spectrum_id])]
        # the page prints three decimals
        assert stated == pytest.approx(found, abs=6e-4), spectrum_id


@pytest.fixture(scope="module")
def in_use() -> dict[str, np.ndarray]:
    """The DLR pixels of surfaces in use, at the bands (460 nm for blue: they start at 455)."""
    table = pq.read_table(Path(_DIRECTORY or "") / "dlr_german_urban.parquet").to_pylist()
    found: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in table:
        wavelength = np.array(row["wavelengths"]) * 1000
        values = np.array(row["values"], float)
        keep = np.isfinite(values) & (values > -1)
        points = (460.0, *_BANDS[1:])
        name = row["name"].split(" (")[0]
        found[name].append(np.interp(points, wavelength[keep], values[keep]))
    return {name: np.array(rows) for name, rows in found.items()}


@_SKIP
def test_the_mean_of_asphalt_follows_the_pixels_its_shares_were_chosen_from(
    spectra: dict[str, Any], in_use: dict[str, np.ndarray]
) -> None:
    """Not an independent check: the shares were chosen to match these pixels. It guards the
    agreement; the published range below is the only independent check of asphalt."""
    mean, _, _ = _family(spectra, "asphalt")
    measured = in_use["Asphalt"].mean(axis=0)
    # 0.02: about the atmospheric correction of airborne pixels (none published) and half the
    # range of LBNL's aged asphalt
    assert mean[2] == pytest.approx(measured[2], abs=0.02)  # 650 nm
    assert mean[3] == pytest.approx(measured[3], abs=0.04)  # 850 nm


@_SKIP
@pytest.mark.parametrize(
    ("family", "surface"), [("concrete_paver", "Concrete"), ("soil", "Bare Soil")]
)
def test_the_red_of_a_family_is_that_of_surfaces_in_use(
    spectra: dict[str, Any], in_use: dict[str, np.ndarray], family: str, surface: str
) -> None:
    mean, _, _ = _family(spectra, family)
    measured = in_use[surface].mean(axis=0)
    assert mean[2] == pytest.approx(measured[2], abs=0.03)  # 650 nm
    assert mean[3] == pytest.approx(measured[3], abs=0.06)  # 850 nm


@_SKIP
@pytest.mark.parametrize(
    ("family", "surface", "band", "drawn", "pixels"),
    # the misses the survey states: no spectrum of the pack does better
    [
        ("concrete", "Concrete", 2, 0.222, 0.186),
        ("soil", "Bare Soil", 4, 0.342, 0.249),
        ("soil", "Bare Soil", 5, 0.321, 0.226),
    ],
)
def test_the_stated_misses_are_those_of_the_draws(
    spectra: dict[str, Any], in_use: dict[str, np.ndarray], family: str, surface: str,
    band: int, drawn: float, pixels: float,
) -> None:  # fmt: skip
    assert _family(spectra, family)[0][band] == pytest.approx(drawn, abs=2e-3)
    assert in_use[surface].mean(axis=0)[band] == pytest.approx(pixels, abs=2e-3)


@_SKIP
def test_water_lies_among_the_measured_lake_pixels(in_use: dict[str, np.ndarray]) -> None:
    low, high = np.percentile(in_use["Lake/pond"], [5, 95], axis=0)
    median = np.median(in_use["Lake/pond"], axis=0)
    drawn = np.array(DRAWN["water"][1:7])
    assert (low < drawn).all()
    assert (drawn < high).all()
    # the written figures are the medians, to two or three figures (460 nm stands for 450)
    assert drawn[1:] == pytest.approx(median[1:], abs=6e-4)


@_SKIP
def test_asphalt_spreads_as_surfaces_in_use_do(
    spectra: dict[str, Any], in_use: dict[str, np.ndarray]
) -> None:
    _, spread, _ = _family(spectra, "asphalt")
    measured = in_use["Asphalt"].std(axis=0)
    # within a factor of 1.5: eight samples cannot reproduce 339 pixels, mixtures included
    assert measured[2] / 1.5 < spread[2] < measured[2] * 1.5


@_SKIP
@pytest.mark.parametrize(
    ("family", "low", "high"),
    [("asphalt", 0.10, 0.20), ("concrete", 0.20, 0.35)],
)
def test_the_solar_mean_is_within_that_published_for_aged_pavement(
    spectra: dict[str, Any], family: str, low: float, high: float
) -> None:
    """LBNL Heat Island Group, Cool Pavements; NCAT 2016 for the direction of ageing."""
    assert low < _family(spectra, family)[2] < high


@_SKIP
def test_asphalt_brightens_and_concrete_darkens_with_age(spectra: dict[str, Any]) -> None:
    def solar(family: str, state: str) -> float:
        chosen = [v for v in paving.FAMILIES[family].values() if v.state.startswith(state)]
        return float(np.mean([_solar(spectra[v.spectrum_id]) for v in chosen]))

    assert solar("asphalt", "new") + 0.02 < solar("asphalt", "worn")
    assert solar("asphalt", "worn") + 0.02 < solar("asphalt", "old")
    # concrete: only one new and two weathered samples, which do not show the darkening the
    # field studies report; only the direction of asphalt is tested here
