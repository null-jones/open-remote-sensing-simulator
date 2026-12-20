"""Sensor spec v0 (WP-1.2 AC3, AC6).

One valid sensor, one change per test, exact issue path and code.
"""

import copy
from typing import Any

import pytest

from orss.instrument.spec import (
    Band,
    BandList,
    Detector,
    FramingCamera,
    GsdCamera,
    Optics,
    RegularBands,
    ResponseFileBands,
    SensorSpec,
)
from orss.instrument.spec.models import MAX_BANDS
from orss.services.specs.codes import IssueCode
from orss.services.specs.documents import check_data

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


# --------------------------------------------------------------------------- valid content


def test_defaults_are_documented_values() -> None:
    """WP-1.2 AC3: detector, optics and view angles are optional with documented defaults."""
    spec = SensorSpec.model_validate(BASE)
    assert spec.detector == Detector()
    assert spec.optics == Optics()
    assert spec.detector.quantum_efficiency == 0.7
    assert spec.detector.integration_time_s == 0.001
    assert spec.detector.full_well_electrons == 100_000
    assert spec.detector.read_noise_electrons == 10
    assert spec.detector.dark_current_electrons_per_s == 10
    assert spec.detector.bit_depth == 12
    assert spec.detector.gain_electrons_per_dn is None
    assert spec.optics.aperture_diameter_mm is None
    assert spec.optics.transmission == 0.9
    assert spec.platform.view_zenith_deg == 0
    assert spec.platform.view_azimuth_deg == 0
    for name, field in {**Detector.model_fields, **Optics.model_fields}.items():
        assert field.description, name


def test_list_bands_keep_order_and_table_is_sorted() -> None:
    """WP-1.2 AC3: bands need not be sorted; the band table is returned sorted by centre."""
    spec = SensorSpec.model_validate(BASE)
    assert isinstance(spec.bands, BandList)
    assert [b.id for b in spec.bands.items] == ["nir", "red"]
    assert spec.band_table() == (Band("red", 670.0, 20.0, "Red"), Band("nir", 840.0, 40.0))


def test_overlapping_and_unequal_bands_allowed() -> None:
    """WP-1.2 AC3: real instruments have overlapping bands of unequal width; both are allowed."""
    items = [
        {"id": "pan", "center_nm": 590, "fwhm_nm": 170},
        {"id": "green", "center_nm": 560, "fwhm_nm": 57},
        {"id": "twin", "center_nm": 560, "fwhm_nm": 10},
    ]
    spec = SensorSpec.model_validate(sensor(bands={"type": "list", "items": items}))
    table = spec.band_table()
    assert table is not None
    assert [b.id for b in table] == ["green", "twin", "pan"]  # ties broken by id


def test_regular_bands() -> None:
    """WP-1.2 AC3: a generator of evenly spaced bands, stop included when on a step."""
    bands = {"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 10, "fwhm_nm": 12}
    spec = SensorSpec.model_validate(sensor(bands=bands))
    table = spec.band_table()
    assert table is not None
    assert len(table) == 211
    assert table[0] == Band("b001", 400.0, 12.0)
    assert table[-1] == Band("b211", 2500.0, 12.0)
    assert table[1].center_nm == 410.0
    # Accumulated float error is rounded away: 0.1 * 3 is not exactly 0.3.
    bands = {"type": "regular", "start_nm": 400, "stop_nm": 400.3, "step_nm": 0.1, "fwhm_nm": 1}
    spec = SensorSpec.model_validate(sensor(bands=bands))
    assert [b.center_nm for b in spec.band_table() or ()] == [400.0, 400.1, 400.2, 400.3]
    # Stop not on a step: the last centre is below stop.
    bands = {"type": "regular", "start_nm": 400, "stop_nm": 425, "step_nm": 10, "fwhm_nm": 10}
    spec = SensorSpec.model_validate(sensor(bands=bands))
    assert [b.center_nm for b in spec.band_table() or ()] == [400.0, 410.0, 420.0]
    assert isinstance(spec.bands, RegularBands)
    assert spec.bands.count() == 3


def test_regular_band_ids_widen_beyond_999() -> None:
    """WP-1.2 AC3: generated ids stay unique and sortable for large band counts."""
    bands = {"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 1, "fwhm_nm": 2}
    table = SensorSpec.model_validate(sensor(bands=bands)).band_table()
    assert table is not None
    assert (table[0].id, table[-1].id) == ("b0001", "b2101")


def test_response_file_bands() -> None:
    """WP-1.2 AC3: bands may come from a tabulated response file (not read here)."""
    spec = SensorSpec.model_validate(sensor(bands={"type": "response_file", "path": "srf/s2a.csv"}))
    assert isinstance(spec.bands, ResponseFileBands)
    assert spec.band_table() is None


def test_gsd_camera() -> None:
    """WP-1.2 AC3: a camera given directly by GSD and swath, with derived image size."""
    spec = SensorSpec.model_validate(sensor(camera={"type": "gsd", "gsd_m": 10, "swath_m": 2560}))
    assert isinstance(spec.camera, GsdCamera)
    assert (spec.camera.columns(), spec.camera.rows()) == (256, 256)
    camera = {"type": "gsd", "gsd_m": 30, "swath_m": 3000, "along_track_m": 1515}
    spec = SensorSpec.model_validate(sensor(camera=camera))
    assert isinstance(spec.camera, GsdCamera)
    assert (spec.camera.columns(), spec.camera.rows()) == (100, 51)  # 50.5 rounds half up
    camera = {"type": "gsd", "gsd_m": 10, "swath_m": 5}  # half a pixel rounds up to one
    spec = SensorSpec.model_validate(sensor(camera=camera))
    assert isinstance(spec.camera, GsdCamera)
    assert spec.camera.columns() == 1


def test_framing_camera_and_platform() -> None:
    """WP-1.2 AC3: framing geometry, platform altitude and view angles."""
    spec = SensorSpec.model_validate(
        sensor(platform={"altitude_m": 500, "view_zenith_deg": 20, "view_azimuth_deg": 90})
    )
    assert isinstance(spec.camera, FramingCamera)
    assert (spec.camera.columns, spec.camera.rows) == (100, 80)
    assert spec.platform.view_zenith_deg == 20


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
            {"type": "list", "items": [{"center_nm": 500, "fwhm_nm": 1}]},
            "/bands/items/0/id",
            IssueCode.REQUIRED,
        ),
        (
            {"type": "regular", "start_nm": 400, "stop_nm": 500, "step_nm": 0, "fwhm_nm": 1},
            "/bands/step_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"type": "regular", "start_nm": 400, "stop_nm": 500, "step_nm": 1},
            "/bands/fwhm_nm",
            IssueCode.REQUIRED,
        ),
        ({"type": "response_file", "path": "../srf.csv"}, "/bands/path", IssueCode.PATH_TRAVERSAL),
        ({"type": "response_file", "path": "C:\\srf.csv"}, "/bands/path", IssueCode.INVALID_PATH),
        ({"type": "gaussian"}, "/bands/type", IssueCode.INVALID_CHOICE),
        ([{"id": "a", "center_nm": 500, "fwhm_nm": 1}], "/bands", IssueCode.WRONG_TYPE),
    ],
)
def test_band_errors(bands: object, path: str, code: IssueCode) -> None:
    """WP-1.2 AC3, AC6: band centres and widths are bounded; ids follow the id rule."""
    assert found(sensor(bands=bands)) == [(path, code)]


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        (
            {
                "camera": {
                    "type": "framing",
                    "focal_length_mm": 0,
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
            {"camera": {"type": "framing", "focal_length_mm": 50, "columns": 1, "rows": 1}},
            "/camera/pixel_pitch_um",
            IssueCode.REQUIRED,
        ),
        (
            {"camera": {"type": "gsd", "gsd_m": -1, "swath_m": 100}},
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
            {"platform": {"altitude_m": 100, "view_zenith_deg": 90}},
            "/platform/view_zenith_deg",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"platform": {"altitude_m": 100, "view_azimuth_deg": -1}},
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
        ({"detector": {"bit_depth": 0}}, "/detector/bit_depth", IssueCode.OUT_OF_RANGE),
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
            {"detector": {"gain_electrons_per_dn": 0}},
            "/detector/gain_electrons_per_dn",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"detector": {"integration_time_s": 0}},
            "/detector/integration_time_s",
            IssueCode.OUT_OF_RANGE,
        ),
        ({"detector": {"qe": 0.5}}, "/detector/qe", IssueCode.UNKNOWN_FIELD),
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
    """WP-1.2 AC3, AC6: every numeric field of the sensor is bounded."""
    assert found(sensor(**changes)) == [(path, code)]


def test_unit_in_message() -> None:
    """WP-1.2 AC6: messages give the unit the field name declares."""
    result = check_data(sensor(platform={"altitude_m": 100, "view_zenith_deg": 95}))
    assert result.issues[0].message == "must be between 0 and 89 degrees; got 95"
    result = check_data(sensor(detector={"read_noise_electrons": -1}))
    assert result.issues[0].message == "must be between 0 and 1000000 electrons; got -1"


# --------------------------------------------------------------------------- cross-field errors


def test_duplicate_band_ids() -> None:
    """WP-1.2 AC6: duplicate band ids are reported with the first occurrence."""
    items = [
        {"id": "a", "center_nm": 500, "fwhm_nm": 1},
        {"id": "b", "center_nm": 600, "fwhm_nm": 1},
        {"id": "a", "center_nm": 700, "fwhm_nm": 1},
    ]
    result = check_data(sensor(bands={"type": "list", "items": items}))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/bands/items/2/id", IssueCode.DUPLICATE_ID)
    ]
    assert "already used at /bands/items/0/id" in result.issues[0].message


@pytest.mark.parametrize(
    ("bands", "path", "code"),
    [
        (
            {"type": "regular", "start_nm": 500, "stop_nm": 500, "step_nm": 1, "fwhm_nm": 1},
            "/bands/stop_nm",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"type": "regular", "start_nm": 600, "stop_nm": 500, "step_nm": 1, "fwhm_nm": 1},
            "/bands/stop_nm",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 0.5, "fwhm_nm": 1},
            "/bands/step_nm",
            IssueCode.TOO_MANY,
        ),
    ],
)
def test_regular_band_range(bands: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC6: a band generator needs start < stop and at most MAX_BANDS bands."""
    assert found(sensor(bands=bands)) == [(path, code)]


def test_band_count_limit_is_exact() -> None:
    """WP-1.2: exactly MAX_BANDS generated bands are accepted; one more is too_many."""
    ok = {
        "type": "regular",
        "start_nm": 400,
        "stop_nm": 400 + MAX_BANDS - 1,
        "step_nm": 1,
        "fwhm_nm": 1,
    }
    table = SensorSpec.model_validate(sensor(bands=ok)).band_table()
    assert table is not None
    assert len(table) == MAX_BANDS
    over = {**ok, "stop_nm": 400 + MAX_BANDS}
    assert found(sensor(bands=over)) == [("/bands/step_nm", IssueCode.TOO_MANY)]
    items = [{"id": f"b{i}", "center_nm": 500, "fwhm_nm": 1} for i in range(MAX_BANDS + 1)]
    assert found(sensor(bands={"type": "list", "items": items})) == [
        ("/bands/items", IssueCode.WRONG_LENGTH)
    ]


@pytest.mark.parametrize(
    ("camera", "path", "code"),
    [
        ({"type": "gsd", "gsd_m": 10, "swath_m": 4}, "/camera/swath_m", IssueCode.INVALID_RANGE),
        ({"type": "gsd", "gsd_m": 0.01, "swath_m": 1000}, "/camera/swath_m", IssueCode.TOO_MANY),
        (
            {"type": "gsd", "gsd_m": 10, "swath_m": 100, "along_track_m": 4},
            "/camera/along_track_m",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"type": "gsd", "gsd_m": 0.01, "swath_m": 100, "along_track_m": 1000},
            "/camera/along_track_m",
            IssueCode.TOO_MANY,
        ),
    ],
)
def test_gsd_camera_size(camera: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC6: a GSD camera must give 1 to 65536 pixels on each side."""
    assert found(sensor(camera=camera)) == [(path, code)]


def test_gsd_camera_size_limit_is_exact() -> None:
    """WP-1.2: 65536 columns are accepted (and 65536.4 rounds down to them); 65537 are not."""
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
    SensorSpec.model_validate(sensor(optics={"aperture_diameter_mm": 100}))  # f/0.5 exactly
    result = check_data(sensor(optics={"aperture_diameter_mm": 100.001}))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/optics/aperture_diameter_mm", IssueCode.PHYSICALLY_IMPOSSIBLE)
    ]
    assert "at most 100.0 mm" in result.issues[0].message
    # Not applicable to a GSD camera, which has no focal length.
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
