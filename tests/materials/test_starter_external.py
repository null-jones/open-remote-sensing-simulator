"""The starter pack against the real OpenSpecLib v0.3.0 release (``ORSS_OPENSPECLIB_DIR``)."""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from orss.materials import (
    OPAQUE_WATER_VAPOUR_NM,
    MaterialPack,
    check_plausibility,
    load_starter_definition,
    starter_pack,
)

pytestmark = [pytest.mark.external, pytest.mark.slow]

if not os.environ.get("ORSS_OPENSPECLIB_DIR"):
    pytest.skip("ORSS_OPENSPECLIB_DIR is not set", allow_module_level=True)


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    return starter_pack()


def needed(pack: MaterialPack) -> np.ndarray:
    w = pack.grid.wavelength_nm
    keep = np.ones(w.size, dtype=bool)
    for low, high in OPAQUE_WATER_VAPOUR_NM:
        keep &= (w < low) | (w > high)
    return keep


def test_every_listed_spectrum_is_in_its_class(pack: MaterialPack) -> None:
    definition = load_starter_definition()
    assert set(pack.classes) == set(definition.classes)
    for name, entry in definition.classes.items():
        assert sorted(pack.members(name)) == sorted(entry.ids)


def test_full_coverage_outside_the_water_vapour_bands(pack: MaterialPack) -> None:
    assert np.isfinite(pack.values[:, needed(pack)]).all()


def test_every_spectrum_passes_its_class_test(pack: MaterialPack) -> None:
    for name, entry in load_starter_definition().classes.items():
        for spectrum_id in entry.ids:
            values = pack.get(spectrum_id).values
            assert check_plausibility(entry.test, pack.grid.wavelength_nm, values), (
                name,
                spectrum_id,
            )


def test_no_measurement_appears_twice(pack: MaterialPack) -> None:
    # Copies of one measurement agree to float32 rounding after the common resampling; two
    # different samples differ by far more than 0.002 somewhere over 2100 nm.
    rows = pack.values[:, needed(pack)]
    for a, b in itertools.combinations(range(len(pack)), 2):
        assert np.abs(rows[a] - rows[b]).max() > 0.002, (pack.ids[a], pack.ids[b])
