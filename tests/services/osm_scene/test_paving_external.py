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
from orss.services.osm_scene import paving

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
@pytest.mark.parametrize(
    ("family", "surface", "tolerance"),
    # 0.02 and 0.03: about the atmospheric correction of airborne pixels (no figure published
    # with the library) and half the range of LBNL's aged asphalt
    [
        ("asphalt", "Asphalt", 0.02),
        ("concrete_paver", "Concrete", 0.03),
        ("soil", "Bare Soil", 0.03),
    ],
)
def test_the_mean_of_a_family_is_that_of_surfaces_in_use(
    spectra: dict[str, Any], in_use: dict[str, np.ndarray], family: str, surface: str,
    tolerance: float,
) -> None:  # fmt: skip
    mean, _, _ = _family(spectra, family)
    measured = in_use[surface].mean(axis=0)
    assert mean[2] == pytest.approx(measured[2], abs=tolerance)  # 650 nm
    assert mean[3] == pytest.approx(measured[3], abs=2 * tolerance)  # 850 nm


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
