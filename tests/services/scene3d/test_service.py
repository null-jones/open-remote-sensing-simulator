"""WP-2.3b: the view of a saved scene or run of a project."""

from pathlib import Path

import numpy as np
import pytest

from orss.errors import (
    DocumentNotFoundError,
    InvalidArgumentError,
    SpecValidationError,
    ViewTooLargeError,
)
from orss.services import save_document
from orss.services.projects import Workspace
from orss.services.scene3d import build_view, view_revision

EXAMPLES = Path(__file__).parents[3] / "examples"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    workspace = Workspace(tmp_path / "w", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    for kind, path in (
        ("scene", "scenes/car_park_worn.yaml"),
        ("scene", "scenes/vehicles.yaml"),
        ("sensor", "sensors/uav_multispectral.yaml"),
        ("atmosphere", "atmospheres/clear_continental.yaml"),
    ):
        save(root, kind, Path(path).stem, (EXAMPLES / path).read_text())
    return root


def save(root: Path, kind: str, name: str, text: str) -> None:
    result = save_document(
        root, kind, name, text, author="test", base_revision=head(root, kind, name)
    )
    assert result.valid, result.issues


def head(root: Path, kind: str, name: str) -> str | None:
    from orss.services import get_document

    try:
        return get_document(root, kind, name).revision.revision_id
    except DocumentNotFoundError:
        return None


def run_text(scene: str, **acquisition: object) -> str:
    extra = "".join(f"\n  {k}: {v}" for k, v in acquisition.items())
    return (
        "kind: run\nschema_version: 0\n"
        f"scene: {{path: scenes/{scene}.yaml}}\n"
        "sensor: {path: sensors/uav_multispectral.yaml}\n"
        "atmosphere: {path: atmospheres/clear_continental.yaml}\n"
        "seed: 1\noutputs: [radiance]\n" + (f"acquisition:{extra}\n" if extra else "")
    )


def test_a_scene_view_has_the_scenes_sun_and_no_camera(project: Path) -> None:
    info = build_view(project, scene="vehicles").info
    assert info.camera is None
    assert info.run is None
    assert (info.sun.zenith_deg, info.sun.azimuth_deg) == (50, 220)
    assert info.sun.source == "the scene's sun angles"


def test_a_run_view_uses_the_runs_sun_and_says_so(project: Path) -> None:
    save(project, "run", "r", run_text("vehicles", solar_zenith_deg=10, solar_azimuth_deg=80))
    info = build_view(project, run="r").info
    assert (info.sun.zenith_deg, info.sun.azimuth_deg) == (10, 80)
    assert "overrides" in info.sun.source
    assert info.scene == "vehicles"
    assert info.camera is not None
    assert len(info.camera.footprint_m) == 4


def test_the_camera_is_the_one_the_geometry_checks_use(project: Path) -> None:
    from orss.services.geometry import check_project_run
    from orss.services.geometry.camera import Camera

    save(project, "run", "r", run_text("vehicles", view_zenith_deg=25, view_azimuth_deg=70))
    bundle = check_project_run(project, "r").bundle
    camera = Camera.of(bundle.sensor, bundle.acquisition)
    info = build_view(project, run="r").info.camera
    np.testing.assert_allclose(info.position_m, camera.position_m)
    np.testing.assert_allclose(info.footprint_m, camera.footprint())
    assert (info.rows, info.columns) == (camera.rows, camera.columns)


def test_a_sun_from_a_time_needs_an_origin(project: Path) -> None:
    text = (EXAMPLES / "scenes/geolocated_field.yaml").read_text()
    save(project, "scene", "timed", text)
    info = build_view(project, scene="timed").info
    assert info.sun is None or info.sun.source.startswith("computed")


def test_the_revision_changes_when_a_document_is_saved(project: Path) -> None:
    first = view_revision(project, scene="vehicles")
    assert first == view_revision(project, scene="vehicles")
    assert first != view_revision(project, scene="vehicles", texture_px=512)
    text = (EXAMPLES / "scenes/vehicles.yaml").read_text().replace("[10, 5, 0.75]", "[11, 5, 0.75]")
    save(project, "scene", "vehicles", text)
    assert view_revision(project, scene="vehicles") != first
    save(project, "run", "r", run_text("vehicles"))
    before = view_revision(project, run="r")
    save(project, "run", "r", run_text("vehicles", view_zenith_deg=5))
    assert view_revision(project, run="r") != before


def test_the_revision_changes_with_a_mesh_file(project: Path) -> None:
    mesh = project / "documents/scenes/meshes/shed.obj"
    mesh.parent.mkdir(parents=True)
    first = view_revision(project, scene="vehicles")
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    assert view_revision(project, scene="vehicles") != first
    assert next(
        o for o in build_view(project, scene="vehicles").info.objects if o.id == "shed"
    ).drawn


def test_bad_requests_are_refused(project: Path) -> None:
    for wrong in ({}, {"scene": "a", "run": "b"}):
        with pytest.raises(InvalidArgumentError):
            build_view(project, **wrong)
    with pytest.raises(DocumentNotFoundError):
        build_view(project, scene="nothing")
    with pytest.raises(DocumentNotFoundError):
        build_view(project, run="nothing")


def test_an_oversized_scene_is_refused_with_advice(project: Path, monkeypatch) -> None:
    from orss.services.scene3d import view

    monkeypatch.setattr(view, "MAX_TRIANGLES", 10)
    with pytest.raises(ViewTooLargeError, match="fewer"):
        build_view(project, scene="vehicles")


def test_scatter_next_to_an_unreadable_mesh_is_an_error(project: Path) -> None:
    text = (EXAMPLES / "scenes/vehicles.yaml").read_text() + (
        "scatter:\n  s:\n    count: 2\n    region: {type: rectangle, size_m: [50, 50]}\n"
        "    choices:\n      - {geometry: {type: box, size_m: [1, 1, 1]}, material: white_paint,"
        " semantic_class: x}\n"
    )
    save(project, "scene", "s", text)
    with pytest.raises(SpecValidationError):
        build_view(project, scene="s")


TIMED = """kind: scene
schema_version: 0
origin: {latitude_deg: 35.2, longitude_deg: -115.6, height_m: 1500}
sun: {type: time, time_utc: "2024-06-21T19:00:00Z"}
ground: {material: a}
materials: {a: {reflectance: 0.2}}
"""


def test_a_sun_by_time_and_place_is_computed_and_said(project: Path) -> None:
    save(project, "scene", "timed", TIMED)
    sun = build_view(project, scene="timed").info.sun
    assert sun is not None
    assert sun.source == "computed from the scene's time and origin"
    # Near solar noon (19:43 UTC) at midsummer: about 35.2 - 23.4 = 12 degrees from the zenith.
    assert sun.zenith_deg == pytest.approx(15, abs=4)
    save(project, "scene", "night", TIMED.replace("19:00:00", "08:00:00"))
    night = build_view(project, scene="night").info
    assert night.sun is None
    assert any("below the horizon" in n for n in night.notes)
    save(project, "run", "t", run_text("timed"))
    assert "time and place" in build_view(project, run="t").info.sun.source


def test_the_revision_follows_the_files_beside_a_gltf(project: Path) -> None:
    text = (EXAMPLES / "scenes/vehicles.yaml").read_text().replace("shed.obj", "shed.gltf")
    save(project, "scene", "g", text)
    folder = project / "documents/scenes/meshes"
    folder.mkdir(parents=True)
    (folder / "shed.gltf").write_text("{}")
    first = view_revision(project, scene="g")
    (folder / "shed.bin").write_bytes(b"data")
    assert view_revision(project, scene="g") != first


def test_a_run_whose_scene_is_gone_still_has_a_revision(project: Path) -> None:
    save(project, "run", "r", run_text("vehicles"))
    before = view_revision(project, run="r")
    (project / "documents/scenes/vehicles.yaml").unlink()
    assert view_revision(project, run="r") != before


def test_objects_keep_the_group_the_scene_gives_them(project: Path) -> None:
    text = (EXAMPLES / "scenes/vehicles.yaml").read_text()
    assert "  car_1:\n" in text
    save(project, "scene", "v", text.replace("  car_1:\n", "  car_1:\n    group: convoy\n"))
    info = build_view(project, scene="v").info
    assert {o.id: o.group for o in info.objects}["car_1"] == "convoy"
