"""Cross-document validation and run bundles (WP-1.2 AC5, AC6).

Builds small documents in memory and on disk under tmp_path.
"""

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orss.atmosphere.spec import AtmosphereSpec
from orss.core.response import DEFAULT_MIN_COVERAGE
from orss.errors import SpecLoadError, SpecValidationError
from orss.instrument.spec import SensorSpec
from orss.scene.spec import SceneSpec
from orss.services.specs.crosscheck import (
    MIN_COVERAGE,
    effective_grid,
    load_run_bundle,
    validate_run_documents,
)
from orss.services.specs.documents import dump_text
from orss.services.specs.run import RunSpec
from orss.specs.codes import IssueCode, Severity

E, W = Severity.ERROR, Severity.WARNING
BAND, SPECTRUM = IssueCode.BAND_OUTSIDE_GRID, IssueCode.SPECTRUM_OUTSIDE_GRID
LEAF = "/materials/leaf/reflectance/wavelength_nm"

SCENE: dict[str, Any] = {
    "kind": "scene",
    "schema_version": 0,
    "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 0},
    "ground": {"material": "soil"},
    "materials": {
        "soil": {"reflectance": {"type": "constant", "value": 0.2}},
        "lib": {"reflectance": {"type": "library", "spectrum_ids": ["lib:x"]}},
    },
}
SENSOR: dict[str, Any] = {
    "kind": "sensor",
    "schema_version": 0,
    "bands": {
        "type": "list",
        "items": [
            {"id": "a", "center_nm": 500, "fwhm_nm": 20},
            {"id": "b", "center_nm": 800, "fwhm_nm": 40},
        ],
    },
    "camera": {"type": "gsd", "gsd_m": 1, "swath_m": 10},
    "platform": {"altitude_m": 100},
}
ATMOSPHERE: dict[str, Any] = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}}


def make_run(grid: tuple[float, float, float] | None = (400, 1000, 1), **changes: Any) -> RunSpec:
    doc: dict[str, Any] = {
        "kind": "run",
        "schema_version": 0,
        "scene": {"path": "scene.yaml"},
        "sensor": {"path": "sensor.yaml"},
        "atmosphere": {"path": "atmosphere.yaml"},
        "seed": 1,
        **changes,
    }
    if grid is not None:
        doc["spectral_grid"] = {"start_nm": grid[0], "stop_nm": grid[1], "step_nm": grid[2]}
    return RunSpec.model_validate(doc)


def check(
    run: RunSpec,
    scene: dict[str, Any] = SCENE,
    sensor: dict[str, Any] = SENSOR,
    atmosphere: dict[str, Any] = ATMOSPHERE,
    **options: Any,
) -> list[tuple[str, str, IssueCode, Severity]]:
    issues = validate_run_documents(
        run,
        SceneSpec.model_validate(scene),
        SensorSpec.model_validate(sensor),
        AtmosphereSpec.model_validate(atmosphere),
        **options,
    )
    return [(i.document, i.path, i.code, i.severity) for i in issues]


def with_bands(bands: dict[str, Any]) -> dict[str, Any]:
    return {**SENSOR, "bands": bands}


def with_table(low: float, high: float) -> dict[str, Any]:
    materials = {
        **SCENE["materials"],
        "leaf": {
            "reflectance": {"type": "tabulated", "wavelength_nm": [low, high], "values": [0.1, 0.4]}
        },
    }
    return {**SCENE, "materials": materials}


# --------------------------------------------------------------------------- spectral grid


def test_consistent_documents_have_no_issues() -> None:
    """WP-1.2 AC6: a consistent run, scene and sensor give no cross-document issues."""
    assert check(make_run()) == []


def test_derived_grid() -> None:
    """WP-1.2 AC5: an omitted grid spans the full band supports at min(1 nm, FWHM/3)."""
    sensor = SensorSpec.model_validate(SENSOR)
    grid = effective_grid(make_run(grid=None), sensor)
    # Supports span 470 to 860 nm; the derived ends are multiples of the 1 nm step around them.
    assert grid.step_nm == 1.0
    assert 469 <= grid.start_nm <= 470 + 1e-9
    assert 860 - 1e-9 <= grid.stop_nm <= 861
    narrow = SensorSpec.model_validate(
        with_bands({"type": "list", "items": [{"id": "n", "center_nm": 600, "fwhm_nm": 1.5}]})
    )
    grid = effective_grid(make_run(grid=None), narrow)
    assert grid.step_nm == 0.5
    assert (grid.start_nm, grid.stop_nm) == (597.5, 602.5)  # supports 597.75-602.25
    assert check(make_run(grid=None)) == []
    explicit = make_run(grid=(400, 900, 2))
    assert effective_grid(explicit, sensor) is explicit.spectral_grid


def test_derived_grid_failure_is_an_issue() -> None:
    """WP-1.2b: a span and narrowest band that need too many grid points give one run issue."""
    far = with_bands(
        {
            "type": "list",
            "items": [
                {"id": "x", "center_nm": 2500, "fwhm_nm": 0.06},
                {"id": "y", "center_nm": 110, "fwhm_nm": 2.9},
            ],
        }
    )
    assert check(make_run(grid=None), sensor=far) == [
        ("run", "/spectral_grid", IssueCode.TOO_MANY, E)
    ]
    (issue,) = validate_run_documents(
        make_run(grid=None),
        SceneSpec.model_validate(SCENE),
        SensorSpec.model_validate(far),
        AtmosphereSpec.model_validate(ATMOSPHERE),
    )
    # The message gives the span, the narrowest band, the step and the number of points.
    for fragment in ("105.65", "2500.09", "'x'", "0.06", "0.02 nm", "11972", "100000"):
        assert fragment in issue.message


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        # Band a needs 480 nm (core, ±1 FWHM) and 470 nm (full, ±1.5 FWHM); band b needs 840
        # and 860 nm. Each case is 0.5 nm from a threshold, so no outcome turns on rounding.
        ((469.5, 1000, 0.5), []),
        ((470.5, 1000, 0.5), [("sensor", "/bands/items/0", BAND, W)]),
        ((479.5, 1000, 0.5), [("sensor", "/bands/items/0", BAND, W)]),
        ((480.5, 1000, 0.5), [("sensor", "/bands/items/0", BAND, E)]),
        ((400, 860.5, 0.5), []),
        ((400, 859.5, 0.5), [("sensor", "/bands/items/1", BAND, W)]),
        ((400, 839.5, 0.5), [("sensor", "/bands/items/1", BAND, E)]),
    ],
)
def test_band_coverage_thresholds(grid: tuple[float, float, float], expected: list[Any]) -> None:
    """WP-1.2 AC6: core support (±1 FWHM Gaussian) uncovered is an error, full support a warning."""
    assert check(make_run(grid=grid)) == expected


def test_band_coverage_follows_shape() -> None:
    """WP-1.2: an order-8 super-Gaussian needs ±0.66 FWHM, not ±1.5 FWHM."""
    bands = {
        "type": "list",
        "shape": {"type": "super_gaussian", "order": 8},
        "items": [{"id": "a", "center_nm": 500, "fwhm_nm": 100}],
    }
    assert check(make_run(grid=(434.1, 565.9, 0.1)), sensor=with_bands(bands)) == []  # ±65.80 nm
    assert check(make_run(grid=(434.3, 565.9, 0.1)), sensor=with_bands(bands)) == [
        ("sensor", "/bands/items/0", IssueCode.BAND_OUTSIDE_GRID, W)
    ]


def test_band_outside_grid_message() -> None:
    """WP-1.2 AC6: the message gives the band, the range needed and the grid range."""
    (issue,) = validate_run_documents(
        make_run(grid=(490, 1000, 1)),
        SceneSpec.model_validate(SCENE),
        SensorSpec.model_validate(SENSOR),
        AtmosphereSpec.model_validate(ATMOSPHERE),
    )
    assert issue.value == "a"
    assert "covered from 480 to 520 nm" in issue.message
    assert "covers 490 to 1000 nm" in issue.message


def test_regular_bands_reported_once() -> None:
    """WP-1.2 AC6: generated bands are reported once, at the generator."""
    bands = {"type": "regular", "start_nm": 500, "stop_nm": 900, "step_nm": 10, "fwhm_nm": 10}
    assert (
        check(make_run(grid=(484.5, 915.5, 0.5)), sensor=with_bands(bands)) == []
    )  # needs 485-915
    assert check(make_run(grid=(491, 909, 1)), sensor=with_bands(bands)) == [
        ("sensor", "/bands", IssueCode.BAND_OUTSIDE_GRID, E)
    ]


def test_preset_sensor_gets_a_run_level_issue() -> None:
    """WP-1.2 AC6: a preset cannot be edited, so the run's grid is told the range needed."""
    found = check(make_run(grid=(481, 1000, 1)), sensor_is_preset=True)
    assert found == [
        ("run", "/spectral_grid", IssueCode.BAND_OUTSIDE_GRID, E),
        ("sensor", "/bands/items/0", IssueCode.BAND_OUTSIDE_GRID, E),
    ]
    warn_only = check(make_run(grid=(471, 1000, 1)), sensor_is_preset=True)
    assert warn_only[0] == ("run", "/spectral_grid", IssueCode.BAND_OUTSIDE_GRID, W)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        # Narrowest FWHM 20 nm: warning above 6.67 nm, error above 10 nm; steps keep a margin.
        (6, []),
        (8, [("run", "/spectral_grid/step_nm", IssueCode.GRID_TOO_COARSE, W)]),
        (9.5, [("run", "/spectral_grid/step_nm", IssueCode.GRID_TOO_COARSE, W)]),
        (12, [("run", "/spectral_grid/step_nm", IssueCode.GRID_TOO_COARSE, E)]),
    ],
)
def test_grid_resolution_thresholds(step: float, expected: list[Any]) -> None:
    """WP-1.2 AC6: step above FWHM/2 of the narrowest band is an error, above FWHM/3 a warning."""
    stop = 400 + step * 80  # a whole number of steps, past 860 nm
    assert check(make_run(grid=(400, stop, step), transfer_step_nm=12)) == expected


# ------------------------------------------------------------ materials, outputs, elevation


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        # The bands' core supports span 480 to 840 nm; each case is 0.5 nm from an edge.
        ((400, 1000), []),  # covers the grid
        ((479.5, 840.5), [("scene", LEAF, SPECTRUM, W)]),
        ((480.5, 840.5), [("scene", LEAF, SPECTRUM, E)]),
        ((479.5, 839.5), [("scene", LEAF, SPECTRUM, E)]),
    ],
)
def test_tabulated_material_coverage(table: tuple[float, float], expected: list[Any]) -> None:
    """WP-1.2 AC6: a table must cover the bands' core supports (error) and should cover the grid."""
    assert check(make_run(), scene=with_table(*table)) == expected


def test_dn_needs_an_aperture() -> None:
    """WP-1.2: 'dn' with no optics.aperture_diameter_mm is an error at the output."""
    assert check(make_run(outputs=["radiance", "dn"])) == [
        ("run", "/outputs/1", IssueCode.MISSING_DEPENDENCY, E)
    ]
    with_aperture = {**SENSOR, "optics": {"aperture_diameter_mm": 10}}
    assert check(make_run(outputs=["dn"]), sensor=with_aperture) == []


def test_elevation_mismatch_is_a_warning() -> None:
    """WP-1.2: scene origin height and atmosphere surface elevation more than 200 m apart."""
    scene = {**SCENE, "origin": {"latitude_deg": 0, "longitude_deg": 0, "height_m": 1500}}
    atmosphere = {
        **ATMOSPHERE,
        "model": {"type": "standard_profile", "profile": "tropical", "surface_elevation_m": 1300},
    }
    assert check(make_run(), scene=scene, atmosphere=atmosphere) == []
    atmosphere["model"]["surface_elevation_m"] = 1299
    assert check(make_run(), scene=scene, atmosphere=atmosphere) == [
        ("atmosphere", "/model/surface_elevation_m", IssueCode.ELEVATION_MISMATCH, W)
    ]


@pytest.mark.parametrize(
    ("altitude_m", "aod", "warned"),
    [(1500, 0.5, True), (2999, 0.31, True), (3000, 0.5, False), (1500, 0.3, False)],
)
def test_low_sensor_in_haze_is_warned_about_the_aerosol_profile(
    altitude_m: float, aod: float, warned: bool
) -> None:
    """WP-1.4j: the aerosol scale height matters below about 3 km at AOD above 0.3."""
    sensor = {**SENSOR, "platform": {**SENSOR["platform"], "altitude_m": altitude_m}}
    model = {"type": "standard_profile", "profile": "tropical", "aod_550nm": aod}
    found = check(make_run(), sensor=sensor, atmosphere={**ATMOSPHERE, "model": model})
    expected = (
        "atmosphere",
        "/model/aerosol_scale_height_m",
        IssueCode.AEROSOL_PROFILE_SENSITIVE,
        W,
    )
    assert found == ([expected] if warned else [])
    stated = {**model, "aerosol_scale_height_m": 2000}
    assert check(make_run(), sensor=sensor, atmosphere={**ATMOSPHERE, "model": stated}) == []
    # Stating the assumed value survives the canonical form, which drops defaults.
    spec = AtmosphereSpec.model_validate({**ATMOSPHERE, "model": stated})
    assert "aerosol_scale_height_m: 2000" in dump_text(spec)


# --------------------------------------------------------------------------- run bundles


def write(path: Path, data: dict[str, Any], model: type[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_text(model.model_validate(data)), encoding="utf-8")


RUN_YAML = """\
kind: run
schema_version: 0
scene: {path: docs/scene.yaml}
sensor: {path: docs/sensor.yaml}
atmosphere: {path: docs/atmosphere.yaml}
spectral_grid: {start_nm: 400, stop_nm: 1000, step_nm: 1}
seed: 3
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    # A constant in place of the library material, which warns without a material pack.
    materials = {**SCENE["materials"], "lib": {"reflectance": 0.5}}
    write(tmp_path / "docs" / "scene.yaml", {**SCENE, "materials": materials}, SceneSpec)
    write(tmp_path / "docs" / "sensor.yaml", SENSOR, SensorSpec)
    write(tmp_path / "docs" / "atmosphere.yaml", ATMOSPHERE, AtmosphereSpec)
    (tmp_path / "run.yaml").write_text(RUN_YAML, encoding="utf-8")
    return tmp_path


def bundle_issues(run_path: Path) -> list[tuple[str, str, IssueCode]]:
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(run_path)
    return [(i.document, i.path, i.code) for i in caught.value.issues]


def set_run(project: Path, old: str, new: str) -> Path:
    path = project / "run.yaml"
    path.write_text(RUN_YAML.replace(old, new), encoding="utf-8")
    return path


def test_load_run_bundle(project: Path) -> None:
    """WP-1.2 AC5: a run is loaded with the documents it references and its grid."""
    bundle = load_run_bundle(project / "run.yaml")
    assert (bundle.run.seed, bundle.sensor.platform.altitude_m, bundle.scene.ground.material) == (
        3,
        100,
        "soil",
    )
    assert bundle.spectral_grid.stop_nm == 1000
    assert bundle.warnings == ()


def test_bundle_with_presets_and_derived_grid(project: Path) -> None:
    """WP-1.2 AC5: sensor and atmosphere may be presets; the grid may be derived."""
    path = project / "run.yaml"
    path.write_text(
        RUN_YAML.replace("{path: docs/sensor.yaml}", "{preset: landsat8_oli}")
        .replace("{path: docs/atmosphere.yaml}", "{preset: midlatitude_summer_clear}")
        .replace("spectral_grid: {start_nm: 400, stop_nm: 1000, step_nm: 1}\n", ""),
        encoding="utf-8",
    )
    bundle = load_run_bundle(path)
    assert bundle.sensor.metadata.name == "Landsat 8 OLI (nominal super-Gaussian bands)"
    assert bundle.spectral_grid.start_nm < 435  # coastal band b01: 443 - 0.66 * 16


def test_bundle_returns_warnings_with_sources(project: Path) -> None:
    """WP-1.2: warnings do not stop a bundle; each issue names its source."""
    path = set_run(project, "start_nm: 400", "start_nm: 471")
    bundle = load_run_bundle(path)
    (warning,) = bundle.warnings
    assert (warning.document, warning.path, warning.severity) == ("sensor", "/bands/items/0", W)
    assert warning.source == str(project / "docs" / "sensor.yaml")


def test_missing_preset_reported_in_the_run(project: Path) -> None:
    """WP-1.2: an unknown preset is reported at run:/<kind>/preset with the available presets."""
    path = set_run(project, "{path: docs/atmosphere.yaml}", "{preset: no_such_preset}")
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(path)
    (issue,) = caught.value.issues
    assert (issue.document, issue.path, issue.code) == (
        "run",
        "/atmosphere/preset",
        IssueCode.REFERENCE_NOT_FOUND,
    )
    assert "'midlatitude_summer_clear'" in issue.message
    assert issue.source == str(path)


def test_bundle_reports_missing_documents_together(project: Path) -> None:
    """WP-1.2 AC6: every missing reference is reported at once at the referencing path."""
    (project / "docs" / "scene.yaml").unlink()
    path = set_run(project, "docs/sensor.yaml", "docs/nope.yaml")
    assert bundle_issues(path) == [
        ("run", "/scene/path", IssueCode.REFERENCE_NOT_FOUND),
        ("run", "/sensor/path", IssueCode.REFERENCE_NOT_FOUND),
    ]


def test_bundle_reports_invalid_documents_with_sources(project: Path) -> None:
    """WP-1.2 AC6: issues inside referenced documents keep their document, path and source."""
    sensor_path = project / "docs" / "sensor.yaml"
    sensor_path.write_text(
        sensor_path.read_text("utf-8").replace("altitude_m: 100.0", "altitude_m: -5"),
        encoding="utf-8",
    )
    (project / "docs" / "atmosphere.yaml").write_text(
        (project / "docs" / "scene.yaml").read_text("utf-8"), encoding="utf-8"
    )
    (project / "docs" / "scene.yaml").write_text("kind: [", encoding="utf-8")
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(project / "run.yaml")
    assert [(i.document, i.path, i.code) for i in caught.value.issues] == [
        ("atmosphere", "/kind", IssueCode.WRONG_KIND),
        ("scene", "", IssueCode.SYNTAX_ERROR),
        ("sensor", "/platform/altitude_m", IssueCode.OUT_OF_RANGE),
    ]
    sources = {i.document: i.source for i in caught.value.issues}
    assert sources["sensor"] == str(sensor_path)


def test_bundle_runs_cross_checks(project: Path) -> None:
    """WP-1.2 AC6: once all documents load, the cross-document rules run."""
    path = set_run(project, "start_nm: 400", "start_nm: 490")
    assert bundle_issues(path) == [("sensor", "/bands/items/0", IssueCode.BAND_OUTSIDE_GRID)]


def test_bundle_run_itself_invalid(project: Path) -> None:
    """WP-1.2: an unreadable or invalid run raises before anything else is read."""
    (project / "run.yaml").write_text("kind: run\n", encoding="utf-8")
    with pytest.raises(SpecValidationError):
        load_run_bundle(project / "run.yaml")
    (project / "run.yaml").write_text("{", encoding="utf-8")
    with pytest.raises(SpecLoadError) as caught:
        load_run_bundle(project / "run.yaml")
    assert caught.value.issues[0].source == str(project / "run.yaml")


# --------------------------------------------------------------------------- hostile references


def reference_issue(project: Path, relative: str) -> tuple[str, str, IssueCode]:
    path = set_run(project, "docs/sensor.yaml", relative)
    (found,) = bundle_issues(path)
    return found


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_symlinks_are_never_followed(
    project: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """WP-1.2: a final or intermediate symbolic link is refused, inside or outside the directory."""
    outside = tmp_path_factory.mktemp("outside")
    write(outside / "sensor.yaml", SENSOR, SensorSpec)
    (project / "docs" / "escape.yaml").symlink_to(outside / "sensor.yaml")
    assert reference_issue(project, "docs/escape.yaml") == (
        "run",
        "/sensor/path",
        IssueCode.INVALID_PATH,
    )
    (project / "docs" / "inside.yaml").symlink_to(project / "docs" / "sensor.yaml")
    assert reference_issue(project, "docs/inside.yaml") == (
        "run",
        "/sensor/path",
        IssueCode.INVALID_PATH,
    )
    (project / "linked").symlink_to(outside, target_is_directory=True)
    assert reference_issue(project, "linked/sensor.yaml") == (
        "run",
        "/sensor/path",
        IssueCode.INVALID_PATH,
    )


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_symlink_loop(project: Path) -> None:
    """WP-1.2: a symbolic-link loop is an issue, not a RuntimeError."""
    (project / "docs" / "loop.yaml").symlink_to(project / "docs" / "loop.yaml")
    assert reference_issue(project, "docs/loop.yaml") == (
        "run",
        "/sensor/path",
        IssueCode.INVALID_PATH,
    )


def test_long_and_odd_references(project: Path) -> None:
    """WP-1.2: a ~1019-character reference, a directory and an unsupported extension are issues."""
    long = "/".join(["d" * 250] * 4) + "/x.yaml"
    assert len(long) == 1010
    assert reference_issue(project, long)[1:] == ("/sensor/path", IssueCode.REFERENCE_NOT_FOUND)
    (project / "docs" / "folder.yaml").mkdir()
    assert reference_issue(project, "docs/folder.yaml") == (
        "run",
        "/sensor/path",
        IssueCode.INVALID_PATH,
    )
    (project / "docs" / "sensor.txt").write_text("x", encoding="utf-8")
    assert reference_issue(project, "docs/sensor.txt") == (
        "run",
        "/sensor/path",
        IssueCode.UNSUPPORTED_FILE_TYPE,
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_fifo_reference_does_not_block(project: Path, hang_guard: Any) -> None:
    """WP-1.2: a FIFO named as a referenced document is refused immediately (10 s watchdog)."""
    os.mkfifo(project / "docs" / "pipe.yaml")
    with hang_guard(10):
        found = reference_issue(project, "docs/pipe.yaml")
    assert found == ("run", "/sensor/path", IssueCode.INVALID_PATH)


def test_omit_hint_is_given_only_when_a_grid_was_supplied() -> None:
    """WP-1.2b: "omit it to derive one" appears only if the run gave a spectral_grid."""
    from orss.services.specs.crosscheck import _band_issues
    from orss.services.specs.run import RegularGrid

    sensor = SensorSpec.model_validate(SENSOR)
    narrow = RegularGrid(start_nm=600, stop_nm=700, step_nm=1)
    supplied = _band_issues(make_run(grid=(600, 700, 1)), sensor, narrow, preset=False)
    assert supplied
    assert all("omit it to derive one" in i.message for i in supplied)
    derived = _band_issues(make_run(grid=None), sensor, narrow, preset=False)
    assert [i.path for i in derived] == [i.path for i in supplied]
    assert all("omit" not in i.message for i in derived)
    assert all("derived from the sensor" in i.message for i in derived)


@pytest.mark.parametrize("center", [100.0, 100_000.0])
def test_a_band_at_the_range_limit_is_refused_by_the_sensor_not_the_run(center: float) -> None:
    """WP-1.2b: a band centred at 100 or 100 000 nm never reaches the run's band checks."""
    sensor = with_bands(
        {"type": "list", "items": [{"id": "x", "center_nm": center, "fwhm_nm": 10}]}
    )
    with pytest.raises(ValidationError, match="full support"):
        SensorSpec.model_validate(sensor)


def test_cross_document_checks_stop_collecting_at_the_cap() -> None:
    """WP-1.2b: 4 096 bands all outside the grid give MAX_ISSUES + 1 band issues, not 4 096."""
    from orss.specs.issues import MAX_ISSUES

    items = [{"id": f"b{i}", "center_nm": 1100 + 0.3 * i, "fwhm_nm": 1} for i in range(4096)]
    sensor = with_bands({"type": "list", "items": items})
    issues = validate_run_documents(
        make_run(grid=(400, 1000, 1)),
        SceneSpec.model_validate(SCENE),
        SensorSpec.model_validate(sensor),
        AtmosphereSpec.model_validate(ATMOSPHERE),
    )
    outside = [i for i in issues if i.code is IssueCode.BAND_OUTSIDE_GRID]
    assert len(outside) == MAX_ISSUES + 1  # stopped there, not at 4 096
    assert len(issues) <= MAX_ISSUES + 2  # plus the grid_too_coarse issue


def test_bundle_with_thousands_of_band_issues_is_capped_with_a_lower_bound(
    project: Path,
) -> None:
    """WP-1.2b: a bundle whose sensor has 4 096 uncovered bands lists 1000 issues, "at least"."""
    items = [{"id": f"b{i}", "center_nm": 1100 + 0.3 * i, "fwhm_nm": 1} for i in range(4096)]
    write(
        project / "docs" / "sensor.yaml", with_bands({"type": "list", "items": items}), SensorSpec
    )
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(project / "run.yaml")
    issues = caught.value.issues
    assert len(issues) == 1000
    assert issues[-1].code is IssueCode.TOO_MANY_ISSUES
    assert issues[-1].message.startswith("at least ")
    assert issues[-1].severity is Severity.ERROR


def test_the_check_asks_for_the_same_coverage_as_the_band_average() -> None:
    assert MIN_COVERAGE == DEFAULT_MIN_COVERAGE
