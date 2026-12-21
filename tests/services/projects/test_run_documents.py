"""WP-1.8 AC2: documents referenced by a run are resolved inside the project."""

from pathlib import Path

import pytest

from orss.errors import SpecValidationError
from orss.services.projects import save_document
from orss.services.specs.documents import check_text

RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/flat.yaml}
sensor: {path: sensors/uav.yaml}
atmosphere: {path: atmospheres/clear.yaml}
seed: 3
outputs: [radiance]
"""


def _fill(root: Path, scene_text: str, sensor_text: str, atmosphere_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "sensor", "uav", sensor_text)
    save_document(root, "atmosphere", "clear", atmosphere_text)


def test_a_run_resolves_its_documents_inside_the_project(
    root: Path, scene_text: str, sensor_text: str, atmosphere_text: str
) -> None:
    _fill(root, scene_text, sensor_text, atmosphere_text)
    result = save_document(root, "run", "main", RUN)
    assert result.created
    assert check_text(RUN, kind="run").ok


def test_a_run_with_a_missing_document_is_refused_listing_what_exists(
    root: Path, scene_text: str
) -> None:
    save_document(root, "scene", "flat", scene_text)
    with pytest.raises(SpecValidationError) as info:
        save_document(root, "run", "main", RUN)
    paths = {i.path: i for i in info.value.issues}
    assert paths["/sensor/path"].code == "reference_not_found"
    assert "no sensor document 'uav'" in paths["/sensor/path"].message
    assert "/atmosphere/path" in paths
    assert "scene" not in " ".join(
        i.path for i in info.value.issues if i.code == "reference_not_found"
    )


def test_a_run_may_not_reach_outside_documents(
    root: Path, scene_text: str, sensor_text: str, atmosphere_text: str
) -> None:
    _fill(root, scene_text, sensor_text, atmosphere_text)
    for path in (
        "scenes/../project.yaml",
        "../x.yaml",
        "/etc/passwd",
        "other/flat.yaml",
        "scenes/Flat.yaml",
        "sensors/uav.yaml",
    ):
        text = RUN.replace("scenes/flat.yaml", path)
        with pytest.raises(SpecValidationError) as info:
            save_document(root, "run", "main", text)
        assert any(i.path == "/scene/path" for i in info.value.issues), path


def test_a_wrong_kind_reference_names_the_expected_form(
    root: Path, scene_text: str, sensor_text: str, atmosphere_text: str
) -> None:
    _fill(root, scene_text, sensor_text, atmosphere_text)
    with pytest.raises(SpecValidationError, match=r"must be 'scenes/<name>\.yaml'"):
        save_document(root, "run", "main", RUN.replace("scenes/flat.yaml", "sensors/uav.yaml"))


def test_cross_document_errors_are_reported(
    root: Path, scene_text: str, sensor_text: str, atmosphere_text: str
) -> None:
    _fill(root, scene_text, sensor_text, atmosphere_text)
    bad = RUN.replace("outputs: [radiance]", "outputs: [radiance, dn]").replace(
        "sensor: {path: sensors/uav.yaml}", "sensor: {preset: sentinel2a_msi}"
    )  # presets have no aperture
    with pytest.raises(SpecValidationError) as info:
        save_document(root, "run", "main", bad)
    assert any(i.code == "missing_dependency" for i in info.value.issues)


def test_presets_and_warnings(root: Path, run_text: str, scene_text: str) -> None:
    save_document(root, "scene", "flat_site", scene_text)
    text = run_text.replace("scenes/flat_site.yaml", "scenes/flat_site.yaml")
    result = save_document(root, "run", "main", text)
    assert result.created
    assert isinstance(result.warnings, tuple)
