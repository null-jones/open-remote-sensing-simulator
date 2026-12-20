"""Cross-document validation and run bundles (WP-1.2 AC6).

Builds small documents in memory and on disk under tmp_path.
"""

import os
from pathlib import Path
from typing import Any

import pytest

from orss.atmosphere.spec import AtmosphereSpec
from orss.errors import SpecLoadError, SpecValidationError
from orss.instrument.spec import SensorSpec
from orss.scene.spec import SceneSpec
from orss.services.specs.codes import IssueCode
from orss.services.specs.crosscheck import (
    GAUSSIAN_SUPPORT_FWHM,
    band_support_nm,
    load_run_bundle,
    resolve_relative,
    validate_run_documents,
)
from orss.services.specs.documents import dump_text
from orss.services.specs.run import RunSpec

SCENE: dict[str, Any] = {
    "kind": "scene",
    "schema_version": 0,
    "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 0},
    "ground": {"material": "soil"},
    "materials": {
        "soil": {"reflectance": {"type": "constant", "reflectance": 0.2}},
        "leaf": {
            "reflectance": {
                "type": "tabulated",
                "wavelength_nm": [350, 2600],
                "reflectance": [0.1, 0.4],
            }
        },
        "lib": {"reflectance": {"type": "library", "spectrum_id": "lib:x"}},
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


def make_run(start: float = 400, stop: float = 1000, step: float = 1) -> RunSpec:
    return RunSpec.model_validate(
        {
            "kind": "run",
            "schema_version": 0,
            "scene": {"path": "scene.yaml"},
            "sensor": {"path": "sensor.yaml"},
            "atmosphere": {"path": "atmosphere.yaml"},
            "spectral_grid": {
                "type": "regular",
                "start_nm": start,
                "stop_nm": stop,
                "step_nm": step,
            },
            "seed": 1,
        }
    )


def check(
    run: RunSpec, scene: dict[str, Any] = SCENE, sensor: dict[str, Any] = SENSOR
) -> list[tuple[str, str, IssueCode]]:
    issues = validate_run_documents(
        run,
        SceneSpec.model_validate(scene),
        SensorSpec.model_validate(sensor),
        AtmosphereSpec.model_validate(ATMOSPHERE),
    )
    return [(i.document, i.path, i.code) for i in issues]


def with_bands(bands: dict[str, Any]) -> dict[str, Any]:
    return {**SENSOR, "bands": bands}


def without_leaf() -> dict[str, Any]:
    materials = {k: v for k, v in SCENE["materials"].items() if k != "leaf"}
    return {**SCENE, "materials": materials}


def test_consistent_documents_have_no_issues() -> None:
    """WP-1.2 AC6: a consistent run, scene and sensor give no cross-document issues."""
    assert check(make_run()) == []


def test_band_support() -> None:
    """WP-1.2 AC6: a Gaussian band's support is centre ± 1.5 FWHM."""
    assert GAUSSIAN_SUPPORT_FWHM == 1.5
    assert band_support_nm(500, 20) == (470, 530)


def test_band_outside_grid_exact_edges() -> None:
    """WP-1.2 AC6: bands outside the run's spectral grid; the support edge itself is inside."""
    assert check(make_run(start=470, stop=1000)) == []  # band a needs exactly 470 nm
    assert check(make_run(start=471, stop=1000)) == [
        ("sensor", "/bands/items/0", IssueCode.BAND_OUTSIDE_GRID)
    ]
    assert check(make_run(start=400, stop=860)) == []  # band b needs exactly 860 nm
    assert check(make_run(start=400, stop=859)) == [
        ("sensor", "/bands/items/1", IssueCode.BAND_OUTSIDE_GRID)
    ]


def test_band_outside_grid_message() -> None:
    """WP-1.2 AC6: the message gives the band, the support needed and the grid range."""
    (issue,) = validate_run_documents(
        make_run(start=480, stop=1000),
        SceneSpec.model_validate(without_leaf()),
        SensorSpec.model_validate(SENSOR),
        AtmosphereSpec.model_validate(ATMOSPHERE),
    )
    assert issue.value == "a"
    assert "needs 470 to 530 nm" in issue.message
    assert "covers 480 to 1000 nm" in issue.message


def test_regular_bands_outside_grid() -> None:
    """WP-1.2 AC6: generated bands are checked at both ends."""
    bands = {"type": "regular", "start_nm": 500, "stop_nm": 900, "step_nm": 10, "fwhm_nm": 10}
    sensor = with_bands(bands)
    assert check(make_run(start=485, stop=915), sensor=sensor) == []
    assert check(make_run(start=486, stop=914), sensor=sensor) == [
        ("sensor", "/bands/start_nm", IssueCode.BAND_OUTSIDE_GRID),
        ("sensor", "/bands/stop_nm", IssueCode.BAND_OUTSIDE_GRID),
    ]
    # The last generated centre (not stop_nm) decides the upper edge.
    bands = {**bands, "stop_nm": 905}
    assert check(make_run(start=485, stop=915), sensor=with_bands(bands)) == []


def test_grid_too_coarse() -> None:
    """WP-1.2 AC6: the grid step must be at most half the narrowest FWHM."""
    assert check(make_run(start=400, stop=1000, step=10)) == []  # FWHM 20 / 2
    assert check(make_run(start=400, stop=1000, step=12)) == [
        ("run", "/spectral_grid/step_nm", IssueCode.GRID_TOO_COARSE)
    ]


def test_response_file_bands_are_not_checked() -> None:
    """WP-1.2 AC6: bands in a response file cannot be checked until the file is read."""
    sensor = with_bands({"type": "response_file", "path": "srf.csv"})
    assert check(make_run(start=600, stop=700, step=50), sensor=sensor) == []


def test_tabulated_material_must_cover_grid() -> None:
    """WP-1.2 AC6: inline tabulated spectra cover the run's spectral grid (no extrapolation)."""
    assert check(make_run(start=350, stop=2600)) == []  # exactly the table's range
    assert check(make_run(start=349, stop=1000)) == [
        ("scene", "/materials/leaf/reflectance/wavelength_nm", IssueCode.SPECTRUM_OUTSIDE_GRID)
    ]
    assert check(make_run(start=400, stop=2601)) == [
        ("scene", "/materials/leaf/reflectance/wavelength_nm", IssueCode.SPECTRUM_OUTSIDE_GRID)
    ]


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
spectral_grid: {type: regular, start_nm: 400, stop_nm: 1000, step_nm: 1}
seed: 3
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    write(tmp_path / "docs" / "scene.yaml", without_leaf(), SceneSpec)
    write(tmp_path / "docs" / "sensor.yaml", SENSOR, SensorSpec)
    write(tmp_path / "docs" / "atmosphere.yaml", ATMOSPHERE, AtmosphereSpec)
    (tmp_path / "run.yaml").write_text(RUN_YAML, encoding="utf-8")
    return tmp_path


def bundle_issues(run_path: Path) -> list[tuple[str, str, IssueCode]]:
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(run_path)
    return [(i.document, i.path, i.code) for i in caught.value.issues]


def test_load_run_bundle(project: Path) -> None:
    """WP-1.2 AC5: a run is loaded with the documents it references."""
    bundle = load_run_bundle(project / "run.yaml")
    assert bundle.run.seed == 3
    assert bundle.sensor.platform.altitude_m == 100
    assert bundle.scene.ground.material == "soil"


def test_bundle_with_presets(project: Path) -> None:
    """WP-1.2 AC5: sensor and atmosphere may be presets."""
    text = RUN_YAML.replace("{path: docs/sensor.yaml}", "{preset: landsat8_oli}").replace(
        "{path: docs/atmosphere.yaml}", "{preset: midlatitude_summer_clear}"
    )
    # The panchromatic band (589.5 nm, FWHM 172.4 nm) needs 330.9 nm as a Gaussian.
    text = text.replace("start_nm: 400", "start_nm: 300").replace("stop_nm: 1000", "stop_nm: 2500")
    (project / "run.yaml").write_text(text, encoding="utf-8")
    bundle = load_run_bundle(project / "run.yaml")
    assert bundle.sensor.metadata.name == "Landsat 8 OLI (nominal Gaussian bands)"


def test_bundle_reports_missing_documents_together(project: Path) -> None:
    """WP-1.2 AC6: every missing reference is reported at once."""
    (project / "docs" / "scene.yaml").unlink()
    text = RUN_YAML.replace("docs/sensor.yaml", "docs/nope.yaml").replace(
        "{path: docs/atmosphere.yaml}", "{preset: no_such_preset}"
    )
    (project / "run.yaml").write_text(text, encoding="utf-8")
    assert bundle_issues(project / "run.yaml") == [
        ("atmosphere", "", IssueCode.REFERENCE_NOT_FOUND),
        ("run", "/scene/path", IssueCode.REFERENCE_NOT_FOUND),
        ("run", "/sensor/path", IssueCode.REFERENCE_NOT_FOUND),
    ]


def test_bundle_reports_invalid_and_wrong_kind_documents(project: Path) -> None:
    """WP-1.2 AC6: issues inside referenced documents keep their document and path."""
    (project / "docs" / "sensor.yaml").write_text(
        (project / "docs" / "sensor.yaml")
        .read_text("utf-8")
        .replace("altitude_m: 100.0", "altitude_m: -5"),
        encoding="utf-8",
    )
    (project / "docs" / "atmosphere.yaml").write_text(
        (project / "docs" / "scene.yaml").read_text("utf-8"), encoding="utf-8"
    )
    (project / "docs" / "scene.yaml").write_text("kind: [", encoding="utf-8")
    assert bundle_issues(project / "run.yaml") == [
        ("atmosphere", "/kind", IssueCode.WRONG_KIND),
        ("scene", "", IssueCode.SYNTAX_ERROR),
        ("sensor", "/platform/altitude_m", IssueCode.OUT_OF_RANGE),
    ]


def test_bundle_runs_cross_checks(project: Path) -> None:
    """WP-1.2 AC6: once all documents load, the cross-document rules run."""
    (project / "run.yaml").write_text(
        RUN_YAML.replace("start_nm: 400", "start_nm: 480"), encoding="utf-8"
    )
    assert bundle_issues(project / "run.yaml") == [
        ("sensor", "/bands/items/0", IssueCode.BAND_OUTSIDE_GRID)
    ]


def test_bundle_run_itself_invalid(project: Path) -> None:
    """WP-1.2: an unreadable or invalid run raises before anything else is read."""
    (project / "run.yaml").write_text("kind: run\n", encoding="utf-8")
    with pytest.raises(SpecValidationError):
        load_run_bundle(project / "run.yaml")
    (project / "run.yaml").write_text("{", encoding="utf-8")
    with pytest.raises(SpecLoadError):
        load_run_bundle(project / "run.yaml")


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_bundle_refuses_symlink_escape(
    project: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """WP-1.2: a reference that escapes the run's directory through a symbolic link is refused."""
    outside = tmp_path_factory.mktemp("outside")
    write(outside / "sensor.yaml", SENSOR, SensorSpec)
    (project / "docs" / "sensor.yaml").unlink()
    (project / "docs" / "sensor.yaml").symlink_to(outside / "sensor.yaml")
    assert bundle_issues(project / "run.yaml") == [("run", "/sensor/path", IssueCode.INVALID_PATH)]
    # A link that stays inside is fine.
    (project / "docs" / "sensor.yaml").unlink()
    write(project / "docs" / "real_sensor.yaml", SENSOR, SensorSpec)
    (project / "docs" / "sensor.yaml").symlink_to(project / "docs" / "real_sensor.yaml")
    load_run_bundle(project / "run.yaml")


def test_resolve_relative(tmp_path: Path) -> None:
    """WP-1.2: resolution stays inside the base directory."""
    assert resolve_relative(tmp_path, "a/b.yaml") == (tmp_path / "a" / "b.yaml").resolve()
    with pytest.raises(ValueError, match="outside"):
        resolve_relative(tmp_path / "x", "../y.yaml")
