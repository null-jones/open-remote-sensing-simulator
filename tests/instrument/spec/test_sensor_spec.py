"""Sensor spec v0 (WP-1.2 AC3, AC6).

One valid sensor, one change per test, exact issue path and code.
"""

import copy
import math
from typing import Any

import pytest

from orss.instrument.spec import (
    BandList,
    Detector,
    FramingCamera,
    GsdCamera,
    Optics,
    RegularBands,
    ResolvedBand,
    SensorSpec,
)
from orss.instrument.spec.models import MAX_BANDS, support_half_width_nm
from orss.services.specs.documents import check_data
from orss.specs.codes import IssueCode, Severity

BASE: dict[str, Any] = {
    "kind": "sensor",
    "schema_version": 0,
    "bands": {
        "type": "list",
        "items": [
            {"id": "nir", "center_nm": 840, "fwhm_nm": 40},
            {"id": "red", "center_nm": 670, "fwhm_nm": 20, "name": "Red"},
        ],
    },
    "camera": {
        "type": "framing",
        "focal_length_mm": 50,
        "pixel_pitch_um": 5,
        "columns": 100,
        "rows": 80,
    },
    "platform": {"altitude_m": 1000},
}


def sensor(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    doc.update(copy.deepcopy(changes))
    return doc


def found(doc: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    result = check_data(doc, "sensor")
    assert result.spec is None
    return [(i.path, i.code) for i in result.issues]


def regular(**fields: Any) -> dict[str, Any]:
    return {
        "type": "regular",
        "start_nm": 400,
        "stop_nm": 500,
        "step_nm": 10,
        "fwhm_nm": 10,
        **fields,
    }


# --------------------------------------------------------------------------- valid content


def test_defaults_are_documented_values() -> None:
    """WP-1.2 AC3: detector, optics, platform type and view angles default as documented."""
    spec = SensorSpec.model_validate(BASE)
    assert spec.detector == Detector()
    assert spec.optics == Optics()
    assert (spec.detector.quantum_efficiency, spec.detector.integration_time_s) == (0.7, 0.001)
    assert (spec.detector.full_well_electrons, spec.detector.read_noise_electrons) == (100_000, 10)
    assert (spec.detector.dark_current_electrons_per_s, spec.detector.bit_depth) == (10, 12)
    assert spec.detector.gain_electrons_per_dn is None
    assert (spec.optics.aperture_diameter_mm, spec.optics.transmission) == (None, 0.9)
    assert (spec.platform.type, spec.platform.view_zenith_deg, spec.platform.view_azimuth_deg) == (
        "fixed",
        0,
        0,
    )
    assert "silicon" in (Detector.__doc__ or "")
    assert "1000 nm" in (Detector.__doc__ or "")


def test_null_blocks_mean_defaults() -> None:
    """WP-1.2: optics: null and detector: null take their defaults."""
    spec = SensorSpec.model_validate(sensor(optics=None, detector=None))
    assert spec.optics == Optics()
    assert spec.detector == Detector()


def test_list_bands_keep_order_and_table_is_sorted() -> None:
    """WP-1.2 AC3: bands need not be sorted; the band table is returned sorted by centre."""
    spec = SensorSpec.model_validate(BASE)
    assert isinstance(spec.bands, BandList)
    assert [b.id for b in spec.bands.items] == ["nir", "red"]
    assert spec.band_table() == (
        ResolvedBand("red", 670.0, 20.0, 2.0, "Red", ("bands", "items", 1)),
        ResolvedBand("nir", 840.0, 40.0, 2.0, None, ("bands", "items", 0)),
    )


def test_band_shapes() -> None:
    """WP-1.2 AC3: list-level and per-band shapes; order 8 super-Gaussians."""
    bands = {
        "type": "list",
        "shape": {"type": "super_gaussian", "order": 8},
        "items": [
            {"id": "a", "center_nm": 500, "fwhm_nm": 20},
            {"id": "b", "center_nm": 600, "fwhm_nm": 20, "shape": {"type": "gaussian"}},
        ],
    }
    table = SensorSpec.model_validate(sensor(bands=bands)).band_table()
    assert [(b.id, b.order) for b in table] == [("a", 8.0), ("b", 2.0)]


def test_shape_supports_match_closed_forms() -> None:
    """WP-1.2: support at 2^-L is (FWHM/2) L^(1/n): ±1.5 FWHM Gaussian at 2^-9, ±1 FWHM at 2^-4."""
    assert support_half_width_nm(10, 2, 9) == pytest.approx(15.0)
    assert support_half_width_nm(10, 2, 4) == pytest.approx(10.0)
    assert support_half_width_nm(10, 8, 9) == pytest.approx(5 * 9 ** (1 / 8))
    assert support_half_width_nm(10, 8, 9) / 10 == pytest.approx(0.658, abs=1e-3)
    # The response there is exactly 2^-L for R = exp(-ln 2 |2x/FWHM|^n).
    x = support_half_width_nm(10, 8, 9)
    assert math.exp(-math.log(2) * abs(2 * x / 10) ** 8) == pytest.approx(2**-9)
    band = ResolvedBand("a", 500, 10)
    assert band.support_nm() == pytest.approx((485.0, 515.0))


def test_overlapping_and_unequal_bands_allowed() -> None:
    """WP-1.2 AC3: real instruments have overlapping bands of unequal width; both are allowed."""
    items = [
        {"id": "pan", "center_nm": 590, "fwhm_nm": 170},
        {"id": "green", "center_nm": 560, "fwhm_nm": 57},
        {"id": "twin", "center_nm": 560, "fwhm_nm": 10},
    ]
    table = SensorSpec.model_validate(sensor(bands={"type": "list", "items": items})).band_table()
    assert [b.id for b in table] == ["green", "twin", "pan"]  # ties broken by id


def test_regular_bands() -> None:
    """WP-1.2 AC3: evenly spaced bands; stop_nm is the last centre, as in the run's grid."""
    spec = SensorSpec.model_validate(sensor(bands=regular(stop_nm=2500, fwhm_nm=12)))
    table = spec.band_table()
    assert len(table) == 211
    assert (table[0].id, table[0].center_nm, table[-1].id, table[-1].center_nm) == (
        "b001",
        400.0,
        "b211",
        2500.0,
    )
    spec = SensorSpec.model_validate(sensor(bands=regular(stop_nm=400.3, step_nm=0.1, fwhm_nm=1)))
    assert [b.center_nm for b in spec.band_table()] == [400.0, 400.1, 400.2, 400.3]


def test_regular_band_count_survives_rounding() -> None:
    """WP-1.2: (411.2 - 400) / 0.1 is 111.99999999999989 in floating point; 113 bands result."""
    spec = SensorSpec.model_validate(sensor(bands=regular(stop_nm=411.2, step_nm=0.1, fwhm_nm=1)))
    assert isinstance(spec.bands, RegularBands)
    assert spec.bands.count() == 113
    assert spec.band_table()[-1].center_nm == 411.2


def test_band_count_limit_is_exact() -> None:
    """WP-1.2: exactly MAX_BANDS bands are accepted, one more is rejected (list and generator)."""
    ok = regular(stop_nm=400 + MAX_BANDS - 1, step_nm=1, fwhm_nm=1)
    assert len(SensorSpec.model_validate(sensor(bands=ok)).band_table()) == MAX_BANDS == 4096
    assert found(sensor(bands={**ok, "stop_nm": 400 + MAX_BANDS})) == [
        ("/bands/step_nm", IssueCode.TOO_MANY)
    ]
    items = [{"id": f"b{i}", "center_nm": 500, "fwhm_nm": 1} for i in range(MAX_BANDS)]
    SensorSpec.model_validate(sensor(bands={"type": "list", "items": items}))
    items.append({"id": "extra", "center_nm": 500, "fwhm_nm": 1})
    assert found(sensor(bands={"type": "list", "items": items})) == [
        ("/bands/items", IssueCode.WRONG_LENGTH)
    ]


def test_gsd_camera() -> None:
    """WP-1.2 AC3: a camera given by GSD and swath, with image size rounded half up."""
    spec = SensorSpec.model_validate(sensor(camera={"type": "gsd", "gsd_m": 10, "swath_m": 2560}))
    assert isinstance(spec.camera, GsdCamera)
    assert (spec.camera.columns(), spec.camera.rows()) == (256, 256)
    camera = {"type": "gsd", "gsd_m": 30, "swath_m": 3000, "along_track_m": 1515}
    spec = SensorSpec.model_validate(sensor(camera=camera))
    assert isinstance(spec.camera, GsdCamera)
    assert (spec.camera.columns(), spec.camera.rows()) == (100, 51)


def test_framing_camera_and_platform() -> None:
    """WP-1.2 AC3: framing geometry, platform altitude and view angles."""
    spec = SensorSpec.model_validate(
        sensor(platform={"altitude_m": 500, "view_zenith_deg": 20, "view_azimuth_deg": 90})
    )
    assert isinstance(spec.camera, FramingCamera)
    assert (spec.camera.columns, spec.camera.rows) == (100, 80)


# --------------------------------------------------------------------------- single-field errors


@pytest.mark.parametrize(
    ("bands", "path", "code"),
    [
        ({"type": "list", "items": []}, "/bands/items", IssueCode.WRONG_LENGTH),
        (
            {"type": "list", "items": [{"id": "a", "center_nm": 500, "fwhm_nm": 0}]},
            "/bands/items/0/fwhm_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "list", "items": [{"id": "a", "center_nm": 50, "fwhm_nm": 1}]},
            "/bands/items/0/center_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "list", "items": [{"id": "a", "center_nm": "500", "fwhm_nm": 1}]},
            "/bands/items/0/center_nm",
            IssueCode.WRONG_TYPE,
        ),
        (
            {"type": "list", "items": [{"id": "B1", "center_nm": 500, "fwhm_nm": 1}]},
            "/bands/items/0/id",
            IssueCode.INVALID_ID,
        ),
        (
            {
                "type": "list",
                "items": [{"id": "a", "center_nm": 500, "fwhm_nm": 1, "shape": {"type": "boxcar"}}],
            },
            "/bands/items/0/shape/type",
            IssueCode.INVALID_CHOICE,
        ),
        (
            {
                "type": "list",
                "shape": {"type": "super_gaussian", "order": 1},
                "items": [{"id": "a", "center_nm": 500, "fwhm_nm": 1}],
            },
            "/bands/shape/order",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {
                "type": "list",
                "shape": {"type": "super_gaussian"},
                "items": [{"id": "a", "center_nm": 500, "fwhm_nm": 1}],
            },
            "/bands/shape/order",
            IssueCode.REQUIRED,
        ),
        (regular(step_nm=0), "/bands/step_nm", IssueCode.OUT_OF_RANGE),
        (regular(step_nm=5e-324), "/bands/step_nm", IssueCode.OUT_OF_RANGE),
        (regular(fwhm_nm=1e-300), "/bands/fwhm_nm", IssueCode.OUT_OF_RANGE),
        ({"type": "response_file", "path": "srf.csv"}, "/bands/type", IssueCode.INVALID_CHOICE),
        ([{"id": "a", "center_nm": 500, "fwhm_nm": 1}], "/bands", IssueCode.WRONG_TYPE),
    ],
)
def test_band_errors(bands: object, path: str, code: IssueCode) -> None:
    """WP-1.2 AC3, AC6: centres, widths, steps and shapes are bounded; response files are gone."""
    assert found(sensor(bands=bands)) == [(path, code)]


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        (
            {
                "camera": {
                    "type": "framing",
                    "focal_length_mm": 0.001,
                    "pixel_pitch_um": 5,
                    "columns": 1,
                    "rows": 1,
                }
            },
            "/camera/focal_length_mm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {
                "camera": {
                    "type": "framing",
                    "focal_length_mm": 50,
                    "pixel_pitch_um": 1e-300,
                    "columns": 1,
                    "rows": 1,
                }
            },
            "/camera/pixel_pitch_um",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {
                "camera": {
                    "type": "framing",
                    "focal_length_mm": 50,
                    "pixel_pitch_um": 5,
                    "columns": 0,
                    "rows": 1,
                }
            },
            "/camera/columns",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {
                "camera": {
                    "type": "framing",
                    "focal_length_mm": 50,
                    "pixel_pitch_um": 5,
                    "columns": 65537,
                    "rows": 1,
                }
            },
            "/camera/columns",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {
                "camera": {
                    "type": "framing",
                    "focal_length_mm": 50,
                    "pixel_pitch_um": 5,
                    "columns": 10.0,
                    "rows": 1,
                }
            },
            "/camera/columns",
            IssueCode.WRONG_TYPE,
        ),
        (
            {"camera": {"type": "gsd", "gsd_m": 5e-324, "swath_m": 1.0e7}},
            "/camera/gsd_m",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"camera": {"type": "gsd", "gsd_m": 10, "swath_m": 100, "focal_length_mm": 5}},
            "/camera/focal_length_mm",
            IssueCode.UNKNOWN_FIELD,
        ),
        ({"camera": {"type": "pushbroom"}}, "/camera/type", IssueCode.INVALID_CHOICE),
        ({"platform": {}}, "/platform/altitude_m", IssueCode.REQUIRED),
        ({"platform": {"altitude_m": 0}}, "/platform/altitude_m", IssueCode.OUT_OF_RANGE),
        (
            {"platform": {"altitude_m": 100, "type": "orbit"}},
            "/platform/type",
            IssueCode.INVALID_CHOICE,
        ),
        (
            {"platform": {"altitude_m": 100, "view_zenith_deg": 90}},
            "/platform/view_zenith_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"platform": {"altitude_m": 100, "view_azimuth_deg": 360}},
            "/platform/view_azimuth_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"detector": {"quantum_efficiency": 1.2}},
            "/detector/quantum_efficiency",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"detector": {"quantum_efficiency": 0}},
            "/detector/quantum_efficiency",
            IssueCode.OUT_OF_RANGE,
        ),
        ({"detector": {"bit_depth": 33}}, "/detector/bit_depth", IssueCode.OUT_OF_RANGE),
        ({"detector": {"bit_depth": 12.0}}, "/detector/bit_depth", IssueCode.WRONG_TYPE),
        (
            {"detector": {"read_noise_electrons": -1}},
            "/detector/read_noise_electrons",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"detector": {"dark_current_electrons_per_s": float("inf")}},
            "/detector/dark_current_electrons_per_s",
            IssueCode.NOT_FINITE,
        ),
        (
            {"detector": {"gain_electrons_per_dn": 5e-324}},
            "/detector/gain_electrons_per_dn",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"detector": {"integration_time_s": 0}},
            "/detector/integration_time_s",
            IssueCode.OUT_OF_RANGE,
        ),
        ({"optics": {"transmission": 0}}, "/optics/transmission", IssueCode.OUT_OF_RANGE),
        (
            {"optics": {"aperture_diameter_mm": -5}},
            "/optics/aperture_diameter_mm",
            IssueCode.OUT_OF_RANGE,
        ),
    ],
)
def test_camera_platform_detector_optics_errors(
    changes: dict[str, Any], path: str, code: IssueCode
) -> None:
    """WP-1.2 AC3, AC6: every numeric field is bounded; divisors have physical minimums."""
    assert found(sensor(**changes)) == [(path, code)]


def test_unit_in_message() -> None:
    """WP-1.2 AC6: messages give the unit the field name declares."""
    result = check_data(sensor(platform={"altitude_m": 100, "view_zenith_deg": 95}))
    assert result.issues[0].message == "must be at least 0 and less than 90 degrees; got 95"


# --------------------------------------------------------------------------- cross-field errors


def test_duplicate_band_ids_reported_with_field_errors() -> None:
    """WP-1.2 AC6: a duplicate band id names the first one, even when another field is invalid."""
    items = [
        {"id": "a", "center_nm": 500, "fwhm_nm": 1},
        {"id": "b", "center_nm": 600, "fwhm_nm": 1},
        {"id": "a", "center_nm": 700, "fwhm_nm": 1},
    ]
    result = check_data(sensor(bands={"type": "list", "items": items}, platform={"altitude_m": -1}))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/bands/items/2/id", IssueCode.DUPLICATE_ID),
        ("/platform/altitude_m", IssueCode.OUT_OF_RANGE),
    ]
    assert "already used at /bands/items/0/id" in result.issues[0].message


@pytest.mark.parametrize(
    ("bands", "path", "code"),
    [
        (regular(start_nm=500, stop_nm=500), "/bands/stop_nm", IssueCode.INVALID_RANGE),
        (regular(start_nm=600, stop_nm=500), "/bands/stop_nm", IssueCode.INVALID_RANGE),
        (regular(stop_nm=425), "/bands/stop_nm", IssueCode.INVALID_RANGE),
        (regular(stop_nm=2500, step_nm=0.5), "/bands/step_nm", IssueCode.TOO_MANY),
    ],
)
def test_regular_band_range(bands: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC6: start < stop, a whole number of steps, at most MAX_BANDS bands."""
    assert found(sensor(bands=bands)) == [(path, code)]


@pytest.mark.parametrize(
    ("camera", "path", "code"),
    [
        ({"type": "gsd", "gsd_m": 10, "swath_m": 4}, "/camera/swath_m", IssueCode.INVALID_RANGE),
        ({"type": "gsd", "gsd_m": 0.01, "swath_m": 1000}, "/camera/swath_m", IssueCode.TOO_MANY),
        ({"type": "gsd", "gsd_m": 0.001, "swath_m": 1.0e7}, "/camera/swath_m", IssueCode.TOO_MANY),
        (
            {"type": "gsd", "gsd_m": 10, "swath_m": 100, "along_track_m": 4},
            "/camera/along_track_m",
            IssueCode.INVALID_RANGE,
        ),
    ],
)
def test_gsd_camera_size(camera: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC6: a GSD camera must give 1 to 65536 pixels on each side."""
    assert found(sensor(camera=camera)) == [(path, code)]


def test_gsd_camera_size_limit_is_exact() -> None:
    """WP-1.2: 65536 columns are accepted (65536.4 rounds down to them); 65536.5 rounds up."""
    for swath in (65536, 65536.4):
        spec = SensorSpec.model_validate(
            sensor(camera={"type": "gsd", "gsd_m": 1, "swath_m": swath})
        )
        assert isinstance(spec.camera, GsdCamera)
        assert spec.camera.columns() == 65536
    assert found(sensor(camera={"type": "gsd", "gsd_m": 1, "swath_m": 65536.5})) == [
        ("/camera/swath_m", IssueCode.TOO_MANY)
    ]


def test_aperture_limited_by_f_number() -> None:
    """WP-1.2 AC6: aperture at most twice the focal length (f-number >= 0.5)."""
    SensorSpec.model_validate(sensor(optics={"aperture_diameter_mm": 100}))
    assert found(sensor(optics={"aperture_diameter_mm": 100.001})) == [
        ("/optics/aperture_diameter_mm", IssueCode.PHYSICALLY_IMPOSSIBLE)
    ]
    SensorSpec.model_validate(
        sensor(
            camera={"type": "gsd", "gsd_m": 1, "swath_m": 10}, optics={"aperture_diameter_mm": 500}
        )
    )


def test_read_noise_below_full_well() -> None:
    """WP-1.2 AC6: read noise must be less than the full well."""
    SensorSpec.model_validate(
        sensor(detector={"full_well_electrons": 100, "read_noise_electrons": 99.9})
    )
    assert found(sensor(detector={"full_well_electrons": 100, "read_noise_electrons": 100})) == [
        ("/detector/read_noise_electrons", IssueCode.PHYSICALLY_IMPOSSIBLE)
    ]


# --------------------------------------------------------------------------- warnings


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        (
            {"platform": {"altitude_m": 100, "view_zenith_deg": 85}},
            "/platform/view_zenith_deg",
            IssueCode.HIGH_ZENITH,
        ),
        (
            {"detector": {"dark_current_electrons_per_s": 1e8, "integration_time_s": 0.001}},
            "/detector/dark_current_electrons_per_s",
            IssueCode.DETECTOR_SATURATION,
        ),
        (
            {
                "detector": {
                    "full_well_electrons": 1e5,
                    "gain_electrons_per_dn": 10,
                    "bit_depth": 12,
                }
            },
            "/detector/gain_electrons_per_dn",
            IssueCode.DN_RANGE_EXCEEDED,
        ),
    ],
)
def test_warnings(changes: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2: valid but doubtful sensors get warnings, not errors."""
    result = check_data(sensor(**changes))
    assert result.ok
    assert [(i.path, i.code, i.severity) for i in result.issues] == [(path, code, Severity.WARNING)]


def test_no_warning_at_thresholds() -> None:
    """WP-1.2: dark current just below the full well, and a gain that fits, are not warned."""
    detector = {
        "dark_current_electrons_per_s": 99_999,
        "integration_time_s": 1,
        "gain_electrons_per_dn": 100_000 / 4095,
    }
    assert (
        check_data(
            sensor(detector=detector, platform={"altitude_m": 100, "view_zenith_deg": 80})
        ).issues
        == ()
    )


# --------------------------------------------------------------------------- WP-1.2b: the grid


def test_minimum_fwhm_is_three_minimum_grid_steps() -> None:
    """WP-1.2b: the sensor's minimum FWHM is 3 times the run's minimum step (0.001 nm).

    The derived grid step is FWHM / 3, so a smaller FWHM could never be part of a valid run.
    The constant is compared with a margin (not equality) so no rounding is involved.
    """
    from orss.specs.base import DERIVED_GRID_SAMPLES, MIN_FWHM_NM, MIN_GRID_STEP_NM

    assert DERIVED_GRID_SAMPLES == 3.0
    assert MIN_GRID_STEP_NM == 0.001
    assert MIN_FWHM_NM / DERIVED_GRID_SAMPLES >= MIN_GRID_STEP_NM * (1 - 1e-12)
    assert MIN_FWHM_NM / DERIVED_GRID_SAMPLES <= MIN_GRID_STEP_NM * (1 + 1e-12)


@pytest.mark.parametrize("fwhm", [0.001, 0.002, 0.0029])
def test_fwhm_below_the_minimum_is_refused(fwhm: float) -> None:
    """WP-1.2b: FWHM 0.001 to 0.0029 nm (no valid grid exists for it) is out_of_range."""
    bands = {"type": "list", "items": [{"id": "a", "center_nm": 500, "fwhm_nm": fwhm}]}
    assert found(sensor(bands=bands)) == [("/bands/items/0/fwhm_nm", IssueCode.OUT_OF_RANGE)]
    assert found(sensor(bands=regular(fwhm_nm=fwhm))) == [
        ("/bands/fwhm_nm", IssueCode.OUT_OF_RANGE)
    ]


def test_the_narrowest_fwhm_gives_a_valid_derived_grid() -> None:
    """WP-1.2b: a 0.003 nm band is accepted and a run can derive a grid for it (step 0.001 nm)."""
    from orss.services.specs.crosscheck import effective_grid
    from orss.services.specs.run import RunSpec

    spec = SensorSpec.model_validate(
        sensor(bands={"type": "list", "items": [{"id": "a", "center_nm": 500, "fwhm_nm": 0.003}]})
    )
    run = RunSpec.model_validate(
        {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "s.yaml"},
            "sensor": {"path": "x.yaml"},
            "atmosphere": {"path": "a.yaml"},
            "seed": 1,
        }
    )
    grid = effective_grid(run, spec)
    assert grid.step_nm == pytest.approx(0.001, rel=1e-9, abs=0)
    assert grid.start_nm <= 500 - 0.0045 + 1e-6
    assert grid.stop_nm >= 500 + 0.0045 - 1e-6


@pytest.mark.parametrize(
    ("center", "fwhm", "shape", "ok"),
    [
        # Gaussian full support: +-1.5 FWHM. FWHM 10 -> centres from 115 to 99 985 nm.
        (100, 10, None, False),
        (100_000, 10, None, False),
        (114, 10, None, False),
        (116, 10, None, True),
        (99_984, 10, None, True),
        (99_986, 10, None, False),
        (101, 2.9, None, False),
        (99_999, 2.9, None, False),
        # A flat-topped band (order 8) is narrower in its tails: +-0.66 FWHM, so 100 + 6.6.
        (104, 10, {"type": "super_gaussian", "order": 8}, False),
        (108, 10, {"type": "super_gaussian", "order": 8}, True),
    ],
)
def test_a_listed_bands_support_must_lie_in_the_wavelength_range(
    center: float, fwhm: float, shape: dict[str, Any] | None, ok: bool
) -> None:
    """WP-1.2b: a band centred too near 100 or 100 000 nm is refused, by its own shape.

    Each case is at least 1 nm from the exact limit, so none turns on rounding.
    """
    item: dict[str, Any] = {"id": "a", "center_nm": center, "fwhm_nm": fwhm}
    if shape is not None:
        item["shape"] = shape
    doc = sensor(bands={"type": "list", "items": [item]})
    if ok:
        assert check_data(doc, "sensor").ok
    else:
        assert found(doc) == [("/bands/items/0/center_nm", IssueCode.OUT_OF_RANGE)]


def test_centre_message_gives_the_valid_range() -> None:
    """WP-1.2b: the message states the range of valid centres for that band."""
    item = {"id": "a", "center_nm": 100, "fwhm_nm": 10}
    (issue,) = check_data(sensor(bands={"type": "list", "items": [item]}), "sensor").issues
    assert "between 115 and 99985 nm" in issue.message
    assert "100 to 100000 nm" in issue.message


def test_list_shape_applies_to_the_centre_rule() -> None:
    """WP-1.2b: a band without its own shape is checked with the list's shape."""
    items = [{"id": "a", "center_nm": 108, "fwhm_nm": 10}]
    flat = {"type": "list", "shape": {"type": "super_gaussian", "order": 8}, "items": items}
    assert check_data(sensor(bands=flat), "sensor").ok
    gauss = {"type": "list", "items": items}
    assert found(sensor(bands=gauss)) == [("/bands/items/0/center_nm", IssueCode.OUT_OF_RANGE)]


@pytest.mark.parametrize(
    ("fields", "path"),
    [
        ({"start_nm": 100, "stop_nm": 200, "step_nm": 50}, "/bands/start_nm"),
        ({"start_nm": 99_900, "stop_nm": 100_000, "step_nm": 50}, "/bands/stop_nm"),
        ({"start_nm": 102, "stop_nm": 200, "step_nm": 2}, "/bands/start_nm"),
    ],
)
def test_regular_bands_support_must_lie_in_the_wavelength_range(
    fields: dict[str, Any], path: str
) -> None:
    """WP-1.2b: the first and last generated centres obey the same rule."""
    assert found(sensor(bands=regular(**fields))) == [(path, IssueCode.OUT_OF_RANGE)]
    assert check_data(sensor(bands=regular(start_nm=200, stop_nm=99_800, step_nm=100)), "sensor").ok


def test_every_accepted_band_can_be_part_of_a_valid_run() -> None:
    """WP-1.2b: the extreme accepted bands all give a valid derived grid (or the one clear issue).

    Bands at the closest accepted centres to both ends, with the narrowest and a wide FWHM.
    """
    from orss.services.specs.crosscheck import GridError, effective_grid
    from orss.services.specs.run import MAX_GRID_POINTS, RunSpec

    run = RunSpec.model_validate(
        {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "s.yaml"},
            "sensor": {"path": "x.yaml"},
            "atmosphere": {"path": "a.yaml"},
            "seed": 1,
        }
    )
    for fwhm in (0.003, 0.0031, 0.5, 2.9, 100, 10_000):
        half = 1.5 * fwhm
        for center in (100 + half + 1e-3, 100_000 - half - 1e-3):
            doc = sensor(
                bands={"type": "list", "items": [{"id": "a", "center_nm": center, "fwhm_nm": fwhm}]}
            )
            spec = SensorSpec.model_validate(doc)
            grid = effective_grid(run, spec)
            assert 100 <= grid.start_nm < grid.stop_nm <= 100_000
            assert grid.count() <= MAX_GRID_POINTS
    wide = sensor(
        bands={
            "type": "list",
            "items": [
                {"id": "a", "center_nm": 110, "fwhm_nm": 2.9},
                {"id": "b", "center_nm": 99_990, "fwhm_nm": 2.9},
            ],
        }
    )
    with pytest.raises(GridError, match="grid points"):
        effective_grid(run, SensorSpec.model_validate(wide))
