"""The starter pack against the real OpenSpecLib v0.3.0 release (``ORSS_OPENSPECLIB_DIR``)."""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from orss.materials import (
    MaterialPack,
    check_leaf_pair,
    check_plausibility,
    load_starter_definition,
    starter_pack,
    starter_transmittance_pack,
)

pytestmark = [pytest.mark.external, pytest.mark.slow]

if not os.environ.get("ORSS_OPENSPECLIB_DIR"):
    pytest.skip("ORSS_OPENSPECLIB_DIR is not set", allow_module_level=True)


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    return starter_pack()


@pytest.fixture(scope="module")
def transmittance() -> MaterialPack:
    return starter_transmittance_pack()


def needed(pack: MaterialPack, coverage: str) -> np.ndarray:
    rule = load_starter_definition().coverage_rules[coverage]
    w = pack.grid.wavelength_nm
    keep = w <= rule.stop_nm
    for low, high in rule.leave_out_nm:
        keep &= (w < low) | (w > high)
    return keep


def test_every_listed_spectrum_is_in_its_class(pack: MaterialPack) -> None:
    definition = load_starter_definition()
    assert set(pack.classes) == set(definition.classes)
    for name, entry in definition.classes.items():
        assert sorted(pack.members(name)) == sorted(entry.ids)


def test_every_spectrum_covers_its_class_range(
    pack: MaterialPack, transmittance: MaterialPack
) -> None:
    pairs = load_starter_definition().leaf_pairs()
    for name, entry in load_starter_definition().classes.items():
        keep = needed(pack, entry.coverage)
        for spectrum_id in entry.ids:
            assert np.isfinite(pack.get(spectrum_id).values[keep]).all(), (name, spectrum_id)
            if spectrum_id in pairs:
                through = transmittance.get(pairs[spectrum_id])
                assert through.record.class_name == name
                assert np.isfinite(through.values[keep]).all(), (name, pairs[spectrum_id])


def test_every_spectrum_passes_its_class_test(pack: MaterialPack) -> None:
    for name, entry in load_starter_definition().classes.items():
        for spectrum_id in entry.ids:
            values = pack.get(spectrum_id).values
            assert check_plausibility(entry.test, pack.grid.wavelength_nm, values), (
                name,
                spectrum_id,
            )


def test_every_leaf_pair_conserves_energy(pack: MaterialPack, transmittance: MaterialPack) -> None:
    for reflectance_id, transmittance_id in load_starter_definition().leaf_pairs().items():
        assert check_leaf_pair(
            pack.grid.wavelength_nm,
            pack.get(reflectance_id).values,
            transmittance.get(transmittance_id).values,
        ), (reflectance_id, transmittance_id)


def test_the_recorded_confusions_are_exactly_those_the_tests_accept(pack: MaterialPack) -> None:
    # A plausibility test catches wrong things, not every wrong class. Each class that another
    # class's test lets through is recorded in starter_pack.yaml with the reason.
    definition = load_starter_definition()
    for name in sorted({c.test for c in definition.classes.values()}):
        accepted = sorted(
            other
            for other, entry in definition.classes.items()
            if entry.test != name
            and any(
                check_plausibility(name, pack.grid.wavelength_nm, pack.get(i).values)
                for i in entry.ids
            )
        )
        recorded = definition.confusions.get(name)
        assert accepted == (sorted(recorded.accepts) if recorded else []), name


def test_no_measurement_appears_twice(pack: MaterialPack) -> None:
    # Copies of one measurement agree to float32 rounding after the common resampling; two
    # different samples differ by far more than 0.002 somewhere.
    rows = np.nan_to_num(pack.values, nan=-1.0)
    for a, b in itertools.combinations(range(len(pack)), 2):
        assert np.abs(rows[a] - rows[b]).max() > 0.002, (pack.ids[a], pack.ids[b])
