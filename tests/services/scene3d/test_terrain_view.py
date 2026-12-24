"""WP-2.9c-3: terrain in the 3D view.

Heights are checked against :meth:`orss.geo.TerrainSurface.height` of the simulation's mesh and
against the placement of the scene a run renders, never against the view's own code. The GLB
holds 32-bit floats relative to a local origin, so 2 mm is far above its rounding and far below
any error of a misplaced object.
"""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tests.geo.tiff_writer import GeoTiff
from view_helpers import Glb, save

from orss.errors import ElevationFileError, ElevationHashError, TerrainError
from orss.geo import LocalFrame, TerrainSurface
from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import SceneSpec
from orss.scene.terrain import load_terrain
from orss.services.geometry.camera import Camera
from orss.services.geometry.run import check_project_run
from orss.services.projects import Workspace
from orss.services.run.plan import load_run, plan_run
from orss.services.scene3d import build_view, view_of, view_revision
from orss.services.scene3d import terrain as drawing
from orss.services.scene3d import view as view_module
from orss.services.specs.crosscheck import read_mesh_extents

LAT, LON, STEP_DEG = 45.0, -3.0, 0.0002
_TOLERANCE_M = 2e-3


def hills(folder: Path, posts: int = 101) -> str:
    """A file of hills round (LAT, LON), heights 100 to about 140 m; its SHA-256."""
    at = (np.arange(posts) - posts // 2) * STEP_DEG
    latitude, longitude = np.meshgrid(LAT - at, LON + at, indexing="ij")
    east, north = LocalFrame(LAT, LON).to_local(latitude, longitude)
    z = 120.0 + 0.08 * east + 12.0 * np.sin(east / 60.0) * np.cos(north / 45.0)
    data = GeoTiff(
        z.astype(np.float32),
        scale=(STEP_DEG, STEP_DEG),
        origin=(LON - posts // 2 * STEP_DEG, LAT + posts // 2 * STEP_DEG),
        raster_type=2,
    ).bytes()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _object(shape: dict[str, Any], x: float, y: float, z: float, number: int, **more: Any) -> Any:
    return {
        "geometry": shape,
        "transform": {"translation_m": [x, y, z], **more.pop("transform", {})},
        "material": "paint",
        "semantic_class": "building",
        "instance_id": number,
        **more,
    }


def scene_document(sha: str, **more: Any) -> dict[str, Any]:
    box = {"type": "box", "size_m": [8, 6, 4]}
    return {
        "kind": "scene",
        "schema_version": 0,
        "origin": {"latitude_deg": LAT, "longitude_deg": LON},
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {
            "type": "terrain",
            "material": "grass",
            "elevation": {
                "path": "dem.tif",
                "sha256": sha,
                "vertical_datum": "EGM2008",
                "unit": "m",
                "credit": "made up",
                "max_triangles": 200_000,
            },
        },
        "materials": {
            "grass": {"reflectance": 0.2},
            "paint": {"reflectance": 0.6},
            "stone": {"reflectance": 0.3},
        },
        "objects": {
            "hut": _object(box, 25, 10, 2, 1),
            "house": _object(box, -30, 20, 2, 2, seat="plinth", plinth_material="stone"),
            "wall": _object({"type": "box", "size_m": [40, 1, 2]}, 0, -30, 1, 3, seat="drape"),
            "ball": _object({"type": "sphere", "radius_m": 2}, 15, -10, 2, 4),
            "car": _object({"type": "box", "size_m": [4, 2, 1.5]}, -10, -5, 0.75, 5, seat="tilt"),
            "raised": _object(box, 40, -25, 9, 6),
        },
        **more,
    }


SENSOR = {
    "kind": "sensor",
    "schema_version": 0,
    "bands": {
        "type": "list",
        "items": [{"id": "g", "center_nm": 550.0, "fwhm_nm": 20.0}],
    },
    "camera": {"type": "gsd", "gsd_m": 2.0, "swath_m": 128.0},
    "platform": {"altitude_m": 500.0, "view_zenith_deg": 15.0, "view_azimuth_deg": 90.0},
    "detector": {"integration_time_s": 0.001},
    "optics": {"aperture_diameter_mm": 25.0, "transmission": 0.9},
}
RUN = {
    "kind": "run",
    "schema_version": 0,
    "scene": {"path": "scenes/hill.yaml"},
    "sensor": {"path": "sensors/cam.yaml"},
    "atmosphere": {"path": "atmospheres/none.yaml"},
    "seed": 3,
    "samples_per_pixel": 4,
    "outputs": ["radiance"],
    "noise_estimate": False,
}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    workspace = Workspace(tmp_path / "w", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    sha = hills(root / "documents" / "scenes")
    scene = scene_document(
        sha,
        scatter={
            "bollards": {
                "choices": [
                    {
                        "geometry": {"type": "cylinder", "radius_m": 0.5, "height_m": 1.0},
                        "material": "paint",
                        "semantic_class": "pole",
                        "weight": 1,
                    }
                ],
                "region": {"type": "rectangle", "center_m": [0, 40], "size_m": [40, 20]},
                "count": 5,
            }
        },
    )
    atmosphere = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}}
    for kind, name, document in (
        ("scene", "hill", scene),
        ("sensor", "cam", SENSOR),
        ("atmosphere", "none", atmosphere),
        ("run", "r", RUN),
    ):
        save(root, kind, name, json.dumps(document))
    return root


def _ground_points(glb: Glb) -> np.ndarray:
    found = []
    for extras, mesh, matrix in glb.copies():
        if extras.get("ground"):
            points = glb.vertices(mesh) @ matrix[:3, :3].T + matrix[:3, 3]
            found.append(np.column_stack([points[:, 0], -points[:, 2], points[:, 1]]))
    return np.concatenate(found) + glb.origin


def _placed_all(glb: Glb, name: str) -> list[np.ndarray]:
    """The vertices of every copy under the id ``name`` (a plinth is a second one)."""
    out = []
    for extras, mesh, m in glb.copies():
        if extras["id"] == name:
            points = glb.vertices(mesh) @ m[:3, :3].T + m[:3, 3]
            out.append(np.column_stack([points[:, 0], -points[:, 2], points[:, 1]]) + glb.origin)
    return out


def _surface(root: Path, scene: dict[str, Any] | None = None) -> tuple[SceneSpec, TerrainSurface]:
    base = root / "documents"
    spec = SceneSpec.model_validate(
        scene or yaml.safe_load((base / "scenes" / "hill.yaml").read_text())
    )
    bounds, _ = read_mesh_extents(spec, base, "scenes")
    spec = expand_scatter(spec, bounds)
    return spec, load_terrain(spec, base / "scenes", cover_m=(-120, -120, 120, 120))


def test_wp29c3_1_the_ground_has_its_real_relief_and_its_colour(project: Path) -> None:
    view = build_view(project, scene="hill")
    glb = Glb(view.glb)
    points = _ground_points(glb)
    _, surface = _surface(project)
    np.testing.assert_allclose(
        points[:, 2], surface.height(points[:, 0], points[:, 1]), rtol=0, atol=_TOLERANCE_M
    )
    assert np.ptp(points[:, 2]) > 20.0  # the hills, not a plane
    assert view.info.terrain is not None
    assert view.info.terrain.step == 1
    assert view.info.terrain.height_error_m == 0.0
    assert view.info.ground.extent_m[2] - view.info.ground.extent_m[0] >= 200.0
    ground = [e for e, _, _ in glb.copies() if e.get("ground")]
    assert ground
    assert ground[0]["material"] == "grass"
    assert view.info.ground.colour == "#7c7c7c"  # reflectance 0.2, grey


def test_wp29c3_1_a_layered_ground_is_textured_on_the_relief(project: Path) -> None:
    scene = yaml.safe_load((project / "documents/scenes/hill.yaml").read_text())
    scene["materials"]["a"] = {"reflectance": 0.1}
    scene["materials"]["grass"] = {
        "type": "layered",
        "base": {"material": "stone"},
        "layers": [{"type": "patches", "material": "a", "size_m": [3.0, 8.0], "coverage": 0.4}],
    }
    save(project, "scene", "layers", json.dumps(scene))
    view = build_view(project, scene="layers", texture_px=128)
    assert any(t.target == "ground" for t in view.info.textures)
    assert np.ptp(_ground_points(Glb(view.glb))[:, 2]) > 20.0


def test_wp29c3_1_a_large_model_is_reduced_and_its_error_stated(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, surface = _surface(project)
    rect = (-100.0, -100.0, 100.0, 100.0)
    full = drawing.draw_ground(surface, rect)
    reduced = drawing.draw_ground(surface, rect, max_triangles=40)
    assert full.step == 1
    assert reduced.step > 1
    assert len(reduced.faces) <= 40
    # every point of the reduced triangles against the simulation's mesh
    rng = np.random.default_rng(1)
    corners = reduced.vertices_m.reshape(-1, 3)[reduced.faces]
    weights = rng.dirichlet([1.0, 1.0, 1.0], size=(len(corners), 300))
    inside = np.einsum("nsk,nkd->nsd", weights, corners)
    off = np.abs(inside[..., 2] - surface.height(inside[..., 0], inside[..., 1]))
    # the positions of a row of posts are straight to a few mm
    assert off.max() <= reduced.height_error_m + 5e-3
    # the bound is reached, not merely safe
    assert off.max() >= 0.8 * reduced.height_error_m
    assert reduced.height_error_m > 0.1

    monkeypatch.setattr(drawing, "MAX_GROUND_TRIANGLES", 40)
    monkeypatch.setattr(view_module, "draw_ground", lambda s, r: drawing.draw_ground(s, r, 40))
    bounds: dict[str, Any] = {}
    view = view_of(spec, name="h", run=None, revision="r", mesh_bounds=bounds, terrain=surface)
    info = view.info.terrain
    assert info is not None
    assert info.step > 1
    assert info.triangles <= 40
    note = next(n for n in view.info.notes if "drawn from every" in n)
    assert f"{info.height_error_m:.2g} m" in note


def test_wp29c3_1_the_reduction_handles_a_mesh_it_cannot_divide_evenly(project: Path) -> None:
    """Cells left over at an edge are cut across the diagonals of the mesh."""
    _, surface = _surface(project)
    whole = (-1e4, -1e4, 1e4, 1e4)  # all of the mesh, so the window cannot grow
    for limit in (50, 333, 1000):
        drawn = drawing.draw_ground(surface, whole, max_triangles=limit)
        assert len(drawn.faces) <= limit
        corners = drawn.vertices_m.reshape(-1, 3)[drawn.faces]
        rng = np.random.default_rng(limit)
        inside = np.einsum("nsk,nkd->nsd", rng.dirichlet([1, 1, 1], (len(corners), 300)), corners)
        off = np.abs(
            inside[..., 2] - surface.height(inside[..., 0], inside[..., 1], outside_nan=True)
        )
        assert np.nanmax(off) <= drawn.height_error_m + 2e-2


def test_wp29c3_2_objects_stand_where_the_run_puts_them(project: Path) -> None:
    view = build_view(project, run="r")
    glb = Glb(view.glb)
    # the references of a project's run start at its documents folder
    run_file = project / "documents" / "traced.yaml"
    shutil.copy(next((project / "documents").rglob("r.yaml")), run_file)
    bundle, pack = load_run(run_file)
    plan = plan_run(bundle, run_file.parent, pack=pack)
    scene = plan.scene
    names = list(plan.bundle.expanded_scene.objects)
    assert len(names) == 11  # six written and five scattered
    assert plan.camera.terrain is not None
    info = {o.id: o for o in view.info.objects}
    for number, name in enumerate(names):
        instance = scene.instances[number]
        mesh = scene.meshes[instance.mesh]
        traced = mesh.vertices @ instance.matrix[:, :3].T + instance.matrix[:, 3]
        drawn = _placed_all(glb, name)[0]
        for reduce in (np.min, np.max):
            np.testing.assert_allclose(
                reduce(drawn, axis=0), reduce(traced, axis=0), rtol=0, atol=_TOLERANCE_M
            )
        # the list says the base of the shape; a sphere's mesh has no vertex at its pole
        lowest = instance.matrix[2, 3] - 2.0 if name == "ball" else traced[:, 2].min()
        assert info[name].base_m == pytest.approx(lowest, abs=_TOLERANCE_M), name
    # the plinth, too: the renderer adds it after the objects
    plinth = scene.instances[len(names)]
    walls = scene.meshes[plinth.mesh].vertices
    assert len(scene.instances) == len(names) + 1
    drawn = _placed_all(glb, "house")[1]
    np.testing.assert_allclose(drawn.min(axis=0), walls.min(axis=0), rtol=0, atol=_TOLERANCE_M)
    np.testing.assert_allclose(drawn.max(axis=0), walls.max(axis=0), rtol=0, atol=_TOLERANCE_M)
    # a seated box is level with the lowest ground under it, far from the flat plane
    surface = plan.scene.terrain
    assert surface is not None
    ground = surface.height(np.array([21, 29, 21, 29]), np.array([7, 7, 13, 13]))
    assert info["hut"].base_m <= ground.min() + _TOLERANCE_M
    assert abs(info["hut"].base_m) > 1.0
    # and the drawn ground under it is the run's, within the stated error
    assert view.info.terrain is not None
    points = _ground_points(glb)
    np.testing.assert_allclose(
        points[:, 2],
        surface.height(points[:, 0], points[:, 1], outside_nan=False),
        rtol=0,
        atol=view.info.terrain.height_error_m + _TOLERANCE_M,
    )


def test_wp29c3_3_the_camera_footprint_and_framing_follow_the_ground(project: Path) -> None:
    view = build_view(project, run="r")
    check = check_project_run(project, "r")
    camera = view.info.camera
    assert camera is not None
    assert check.terrain is not None
    over = Camera.of(check.bundle.sensor, check.bundle.acquisition)
    target = float(check.terrain.height(0.0, 0.0))
    # 500 m above the ground at the point looked at, 15 degrees off nadir
    assert camera.position_m[2] == pytest.approx(target + 500.0, abs=_TOLERANCE_M)
    footprint = camera.footprint_m
    assert footprint is not None
    flat = over.footprint()
    assert flat is not None
    # the hills move where the corners fall: not the footprint of a plane
    assert np.abs(np.array(footprint) - np.array(flat)).max() > 0.5
    low, high = view.info.bounds_min_m, view.info.bounds_max_m
    assert high[2] - low[2] > 10.0  # the box round what is framed holds the relief
    terrain = view.info.terrain
    assert terrain is not None
    edge = np.array(terrain.edge_m)
    np.testing.assert_allclose(
        edge[:, 2],
        check.terrain.height(edge[:, 0], edge[:, 1]),
        rtol=0,
        atol=0.05,
    )
    assert terrain.highest_m - terrain.lowest_m > 20.0


def test_wp29c3_4_a_missing_changed_or_damaged_file_says_so(project: Path, tmp_path: Path) -> None:
    dem = project / "documents/scenes/dem.tif"
    kept = tmp_path / "kept.tif"
    shutil.copy(dem, kept)
    first = view_revision(project, scene="hill")

    changed = bytearray(dem.read_bytes())
    changed[-1] ^= 1
    dem.write_bytes(bytes(changed))
    assert view_revision(project, scene="hill") != first
    for source in ({"scene": "hill"}, {"run": "r"}):
        with pytest.raises(ElevationHashError):
            build_view(project, **source)

    dem.unlink()
    assert view_revision(project, scene="hill") != first
    with pytest.raises(TerrainError, match="names no file"):
        build_view(project, scene="hill")

    broken = kept.read_bytes()[:200]
    dem.write_bytes(broken)
    scene = yaml.safe_load((project / "documents/scenes/hill.yaml").read_text())
    scene["ground"]["elevation"]["sha256"] = hashlib.sha256(broken).hexdigest()
    save(project, "scene", "cut", json.dumps(scene))
    with pytest.raises(ElevationFileError):
        build_view(project, scene="cut")

    dem.unlink()
    dem.symlink_to(kept)
    with pytest.raises(TerrainError, match="symbolic link"):
        build_view(project, scene="hill")


def test_wp29c3_4_reading_keeps_the_limits(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from orss.errors import ElevationLimitError
    from orss.geo import elevation

    limits = elevation.ElevationLimits
    monkeypatch.setattr(elevation, "ElevationLimits", lambda: limits(max_file_bytes=100))
    with pytest.raises(ElevationLimitError, match="the limit is 100"):
        build_view(project, scene="hill")


def test_wp29c3_5_a_flat_scene_takes_no_terrain_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("a flat scene read terrain")

    for name in ("seat_scene", "draw_ground", "_terrain_ground", "_terrain_info", "plinth_mesh"):
        monkeypatch.setattr(view_module, name, forbidden)
    spec = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
            "ground": {"material": "grey"},
            "materials": {"grey": {"reflectance": 0.5}},
            "objects": {
                "a": _object({"type": "box", "size_m": [2, 2, 2]}, 3, 4, 1, 1)
                | {"material": "grey"}
            },
        }
    )
    view = view_of(spec, name="f", run=None, revision="r", mesh_bounds={})
    assert view.info.terrain is None
    assert np.all(_ground_points(Glb(view.glb))[:, 2] == 0.0)
    assert view.info.bounds_min_m == (2.0, 3.0, 0.0)
