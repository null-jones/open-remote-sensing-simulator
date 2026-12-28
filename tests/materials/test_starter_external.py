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


#: (R550, R1650) of the WP-2.0d spectra, read from the OpenSpecLib v0.3.0 source files
PINNED = {
    "usgs_splib07:splib07a_Wood_Beam_GDS363_Nw_Pine_2X4_ASDFRa_AREF": (0.329, 0.507),
    "usgs_splib07:splib07a_Plywood_GDS365_Fresh_Pine_ASDFRa_AREF": (0.322, 0.618),
    "usgs_splib07:splib07a_Cedar_Shake_GDS357_Fresh_ASDFRa_AREF": (0.108, 0.412),
    "usgs_splib07:splib07a_Cedar_Shake_GDS358_SlgWeathr_ASDFRa_AREF": (0.121, 0.475),
    "usgs_splib07:splib07a_Cedar_Shake_GDS359_MedWeathr_ASDFRa_AREF": (0.090, 0.429),
    "usgs_splib07:splib07a_Cedar_Shake_GDS361_HiWeather_ASDFRa_AREF": (0.127, 0.417),
    "usgs_splib07:splib07a_Sand_DWO-3-DEL2ar1_no_oil_ASDFRa_AREF": (0.218, 0.392),
    "usgs_splib07:splib07a_Quartz_GDS74_Sand_Ottawa_BECKc_AREF": (0.442, 0.643),
    "usgs_splib07:splib07a_Sand_DWO-3-DEL2ar2_wet_noOil_ASDFRa_AREF": (0.115, 0.169),
    "usgs_splib07:splib07a_Melting_snow_mSnw01a_ASDFRa_AREF": (0.832, 0.023),
    "usgs_splib07:splib07a_Melting_snow_mSnw03_ASDFRa_AREF": (0.723, 0.014),
    "usgs_splib07:splib07a_Melting_snow_mSnw04_ASDFRa_AREF": (0.668, 0.014),
    "usgs_splib07:splib07a_Melting_snow_mSnw05_ASDFRa_AREF": (0.628, 0.013),
    "usgs_splib07:splib07a_Melting_snow_mSnw08_ASDFRa_AREF": (0.614, 0.009),
    "usgs_splib07:splib07a_Melting_snow_mSnw09__slush__ASDFRa_AREF": (0.592, 0.008),
    "usgs_splib07:splib07a_Melting_snow_mSnw12__slush__ASDFRa_AREF": (0.577, 0.008),
    "usgs_splib07:splib07a_Melting_snow_mSnw14__slush__ASDFRa_AREF": (0.514, 0.007),
    "slum:Z008_sw": (0.050, 0.066),
    "usgs_splib07:splib07a_Plastic_Pipe_GDS342_Black_ASDFRa_AREF": (0.036, 0.035),
    "usgs_splib07:splib07a_Plastic_ABS_GDS341_BlackPipe_ASDFRa_AREF": (0.024, 0.017),
    "usgs_splib07:splib07a_Plastic_PETE_GDS382_Black_ASDFRa_AREF": (0.067, 0.051),
    "usgs_splib07:splib07a_Plastic_LDPE_GDS405_Black_ASDFRa_AREF": (0.015, 0.010),
    "usgs_splib07:splib07a_Fiberglass_GDS335_Wh_Roofing_ASDFRa_AREF": (0.841, 0.459),
}


@pytest.mark.parametrize("spectrum_id", sorted(PINNED))
def test_the_listed_spectrum_is_the_one_in_the_source(pack: MaterialPack, spectrum_id: str) -> None:
    # 0.003: a 5 nm bin mean against the source sample, and the three decimals of the pin
    read = np.interp([550.0, 1650.0], pack.grid.wavelength_nm, pack.get(spectrum_id).values)
    np.testing.assert_allclose(read, PINNED[spectrum_id], rtol=0, atol=0.003)


NEW_CLASSES = (
    "timber.new",
    "timber.weathered",
    "sand.dry",
    "sand.wet",
    "snow.aged",
    "snow.slush",
    "metal.black_iron",
    "polymer.black_plastic",
    "polymer.grp_white",
)


def mutated(pack: MaterialPack, spectrum_id: str, scale: float, shift_nm: float) -> np.ndarray:
    """The spectrum on the pack grid, scaled and with its axis moved by ``shift_nm``."""
    w = pack.grid.wavelength_nm
    return scale * np.interp(w, w + shift_nm, pack.get(spectrum_id).values)


def caught(pack: MaterialPack, scale: float = 1.0, shift_nm: float = 0.0) -> list[str]:
    """New classes of which some spectrum, so changed, still passes its class test."""
    classes = load_starter_definition().classes
    missed = []
    for name in NEW_CLASSES:
        test = classes[name].test
        if any(
            check_plausibility(test, pack.grid.wavelength_nm, mutated(pack, i, scale, shift_nm))
            for i in classes[name].ids
        ):
            missed.append(name)
    return missed


# What the class tests do not catch. A test that starts to catch one of these, or stops catching
# another, changes this table.
# A factor of two leaves a black plastic within 0.008 to 0.1; iron is flat, so an axis error
# hardly changes it; -20 nm keeps the wood band inside its window.
MISSED: dict[tuple[float, float], list[str]] = {
    (0.5, 0.0): ["polymer.black_plastic"],
    (2.0, 0.0): ["polymer.black_plastic"],
    (1.0, -20.0): ["timber.new", "timber.weathered", "metal.black_iron", "polymer.black_plastic"],
    (1.0, 20.0): ["sand.wet", "metal.black_iron", "polymer.black_plastic"],
}


@pytest.mark.parametrize(("scale", "shift_nm"), [(0.5, 0.0), (2.0, 0.0), (1.0, -20.0), (1.0, 20.0)])
def test_what_a_scale_or_axis_error_gets_past(
    pack: MaterialPack, scale: float, shift_nm: float
) -> None:
    assert caught(pack, scale, shift_nm) == MISSED.get((scale, shift_nm), [])


def test_swapped_spectra_are_refused_except_between_alike_classes(pack: MaterialPack) -> None:
    classes = load_starter_definition().classes
    accepted = {
        (name, other)
        for name, other in itertools.permutations(NEW_CLASSES, 2)
        if classes[name].test != classes[other].test
        and any(
            check_plausibility(classes[name].test, pack.grid.wavelength_nm, pack.get(i).values)
            for i in classes[other].ids
        )
    }
    assert accepted == SWAPS


#: (class, other class): the class's test also accepts a spectrum of the other
SWAPS: set[tuple[str, str]] = {("sand.dry", "timber.weathered")}


@pytest.mark.parametrize("number", ["03", "04"])
def test_the_rising_snow_tail_is_missing(pack: MaterialPack, number: str) -> None:
    spectrum = pack.get(f"usgs_splib07:splib07a_Melting_snow_mSnw{number}_ASDFRa_AREF")
    beyond = pack.grid.wavelength_nm > 2445
    assert np.isnan(spectrum.values[beyond]).all()
    assert np.isfinite(spectrum.values[pack.grid.wavelength_nm == 2445]).all()
    assert spectrum.record.missing_ranges_nm[-1][2] == "unreliable_in_source"


def test_the_map_builders_named_spectra_are_in_the_starter_pack(pack: MaterialPack) -> None:
    """WP-2.10b: a scene built from a map names spectra by id."""
    from orss.services.osm_scene import paving
    from orss.services.osm_scene.materials import SPECTRA

    named = {i for ids in SPECTRA.values() for i in ids} | set(paving.SPECTRA.values())
    assert named <= set(pack.ids)


@pytest.mark.parametrize("which", ["reflectance", "transmittance"])
def test_the_audit_gives_the_same_spectra_and_every_other_row_its_reason(
    which: str, pack: MaterialPack, transmittance: MaterialPack
) -> None:
    fast, build = (
        (pack, starter_pack)
        if which == "reflectance"
        else (transmittance, starter_transmittance_pack)
    )
    audit = build(examine_all=True)
    assert audit.ids == fast.ids
    assert audit.values.tobytes() == fast.values.tobytes()
    assert audit.records == fast.records
    assert audit.metadata["attributions"] == fast.metadata["attributions"]
    # every row of the release is in the audit's pack or report; the fast report counts the rest
    rows = sum(source["num_rows"] for source in audit.metadata["sources"])
    assert len(audit) + len(audit.exclusions) == rows
    assert audit.exclusions.not_examined == 0
    assert not fast.exclusions.entries
    assert fast.exclusions.not_examined == rows - len(fast)
    unlisted = audit.exclusions.by_reason("name_not_selected")
    assert unlisted
    assert all(e.detail.startswith("not in the list") for e in unlisted)
