"""Extruded polygons rendered (WP-2.10b-3): equal to the box shape, the shadow of an L-shaped
building, no light leaks or dark specks at coincident walls and at the ground, and energy."""

import math
from typing import Any

import numpy as np
import pytest

from orss.render.camera import Camera
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import compile_scene, prism_mesh
from orss.scene.spec import SceneSpec
from orss.scene.spec.models import ExtrudedPolygon

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

WL = [450.0, 650.0]
RHO = 0.5


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _prism(outline: list, top: float, holes: list | None = None) -> dict[str, Any]:
    return {"type": "extruded_polygon", "outer_m": outline, "holes_m": holes or [], "top_m": top}


def _scene(objects: dict[str, dict[str, Any]], rho: float = RHO, offset: float = 0.0) -> Any:
    """Objects ``{name: geometry or whole object}`` moved ``offset`` m east and north."""
    built = {}
    for number, (name, entry) in enumerate(objects.items()):
        obj = dict(entry) if "geometry" in entry else {"geometry": entry}
        place = obj.get("transform", {}).get("translation_m", [0.0, 0.0, 0.0])
        obj["transform"] = {"translation_m": [place[0] + offset, place[1] + offset, place[2]]}
        obj |= {"material": "m", "semantic_class": "building", "instance_id": number + 1}
        built[name] = obj
    return compile_scene(
        SceneSpec.model_validate(
            {
                "kind": "scene",
                "schema_version": 0,
                "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 90},
                "ground": {"material": "m"},
                "materials": {"m": {"reflectance": rho}},
                "objects": built,
            }
        )
    )


def _render(renderer: Renderer, block: tuple[int, int, int, int] | None = None) -> Any:
    tile = renderer.trace_tile(block or (0, 0, *renderer.image_shape))
    transfer = tile.transfer(WL)
    return transfer.k_dir[..., 0], transfer.k_sky[0, ..., 0], tile.truth, tile


# --------------------------------------------------------------------------- as the box


def test_a_rectangle_is_the_box_in_radiance_and_every_label() -> None:
    box = {"type": "box", "size_m": [6.0, 4.0, 3.0]}
    images = []
    for geometry, up in (
        (box, 1.5),
        (_prism(_rect(-3, -2, 3, 2), 3.0), 0.0),
    ):
        entry = {"geometry": geometry, "transform": {"translation_m": [1.0, 2.0, up]}}
        renderer = Renderer(
            _scene({"b": entry}),
            Camera(48, 48, 0.25, view_zenith_deg=35.0, view_azimuth_deg=200.0),
            40.0,
            130.0,
            settings=RenderSettings(samples_per_pixel=16, max_depth=8),
        )
        images.append(_render(renderer))
    (dir_a, sky_a, truth_a, _), (dir_b, sky_b, truth_b, _) = images
    assert dir_a.max() > 0.1  # something is lit
    for name in ("material_id", "class_id", "instance_id"):
        assert np.array_equal(getattr(truth_a, name), getattr(truth_b, name)), name
    for name in ("material_abundance", "class_abundance", "shadow_fraction", "height_m"):
        np.testing.assert_allclose(
            getattr(truth_a, name), getattr(truth_b, name), atol=1e-5, rtol=0, err_msg=name
        )
    # The same camera samples and directions; the two meshes split a face differently, so a
    # hit point differs by rounding only.
    np.testing.assert_allclose(dir_a, dir_b, atol=1e-6, rtol=0)
    np.testing.assert_allclose(sky_a, sky_b, atol=1e-6, rtol=0)


# --------------------------------------------------------------------------- shadows


def _meets(px: np.ndarray, py: np.ndarray, rect: tuple, step: tuple[float, float]) -> np.ndarray:
    """Does the segment from each point by ``step`` meet the rectangle (slab method)?"""
    low, high = np.zeros(px.shape), np.ones(px.shape)
    for p, d, a, b in ((px, step[0], rect[0], rect[2]), (py, step[1], rect[1], rect[3])):
        if d == 0:
            high = np.where((p >= a) & (p <= b), high, -1.0)
            continue
        t0, t1 = (a - p) / d, (b - p) / d
        low, high = np.maximum(low, np.minimum(t0, t1)), np.minimum(high, np.maximum(t0, t1))
    return low <= high


@pytest.mark.parametrize("azimuth", [130.0, 250.0])
def test_the_shadow_of_an_l_shaped_building_is_the_swept_outline(azimuth: float) -> None:
    ell = [[0, 0], [12, 0], [12, 4], [4, 4], [4, 12], [0, 12]]
    height, zenith, gsd, n = 5.0, 50.0, 0.25, 128
    renderer = Renderer(
        _scene({"l": _prism(ell, height)}),
        Camera(n, n, gsd, target_m=(6.0, 6.0, 0.0), projection="orthographic"),
        zenith,
        azimuth,
        settings=RenderSettings(samples_per_pixel=16, max_depth=1),
    )
    k_dir, _, truth, _ = _render(renderer)
    lit_value = RHO * math.cos(math.radians(zenith)) / math.pi
    east = 6.0 + (np.arange(n) + 0.5 - n / 2) * gsd
    north = 6.0 + (n / 2 - np.arange(n) - 0.5) * gsd
    x, y = np.meshgrid(east, north)
    reach = height * math.tan(math.radians(zenith))
    step = (reach * math.sin(math.radians(azimuth)), reach * math.cos(math.radians(azimuth)))
    parts = ((0.0, 0.0, 12.0, 4.0), (0.0, 0.0, 4.0, 12.0))
    half = gsd / 2
    corners = [(x + i * half, y + j * half) for i in (-1, 1) for j in (-1, 1)] + [(x, y)]

    def over(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return np.any([(px > a) & (px < c) & (py > b) & (py < d) for a, b, c, d in parts], axis=0)

    roof = np.all([over(*p) for p in corners], axis=0)
    open_ground = ~np.any([over(*p) for p in corners], axis=0)
    shaded = [np.any([_meets(*p, rect, step) for rect in parts], axis=0) for p in corners]
    # pixels whose corners and centre agree are wholly one or the other: edges to one pixel
    dark = open_ground & np.all(shaded, axis=0)
    lit = open_ground & ~np.any(shaded, axis=0)
    assert roof.sum() > 500
    assert dark.sum() > 500
    assert lit.sum() > 5000
    assert (k_dir[dark] == 0).all()
    np.testing.assert_allclose(k_dir[lit | roof], lit_value, rtol=1e-5, atol=0)
    assert (truth.instance_id[roof] == 1).all()
    np.testing.assert_allclose(truth.height_m[roof], height, atol=1e-3, rtol=0)


# --------------------------------------------------------------------------- no leaks, no specks

#: a terrace (equal heights, then a lower house), a house on a slanted shared wall, a courtyard
TERRACE = {
    "a": _prism(_rect(-12, -4, -6, 4), 6.0),
    "b": _prism(_rect(-6, -4, 0.1, 4), 6.0),
    "c": _prism([[0.1, -4], [6.3, -4], [4.7, 4], [0.1, 4]], 4.0),
    "d": _prism([[6.3, -4], [12, -4], [12, 4], [4.7, 4]], 4.0),
    "yard": _prism(_rect(-12, 8, 0, 16), 5.0, [_rect(-9, 10, -3, 14)]),
}


def _cosines(view_azimuth: float) -> list[float]:
    """cos of the sun's angle on the faces seen when the sun stands behind the camera at 45
    degrees: level faces, and the walls (square to the axes, and the two slanted ones)."""
    zenith = math.radians(45.0)
    out = [math.cos(zenith)]
    toward = (math.sin(math.radians(view_azimuth)), math.cos(math.radians(view_azimuth)))
    normals = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for dx, dy in ((-1.6, 8.0), (1.6, -8.0)):  # the slanted wall, both ways
        length = math.hypot(dx, dy)
        normals += [(dy / length, -dx / length)]
    for normal in normals:
        value = math.sin(zenith) * (normal[0] * toward[0] + normal[1] * toward[1])
        if value > 1e-6:
            out.append(value)
    return out


def _behind_the_camera(
    scene: Any, camera: Camera, block: tuple[int, int, int, int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``(value, instance_id)`` with the sun exactly behind the camera, direct light only:
    no visible point is in shadow. ``value`` is the cosine of the sun's angle on the faces."""
    renderer = Renderer(
        scene,
        camera,
        camera.view_zenith_deg,
        camera.view_azimuth_deg,
        settings=RenderSettings(samples_per_pixel=4, max_depth=1),
    )
    k_dir, _, truth, _ = _render(renderer, block)
    return k_dir * math.pi / RHO, truth.instance_id


@pytest.mark.parametrize("offset", [0.0, 5000.0])
@pytest.mark.parametrize("gsd", [0.1, 1.0])
def test_coincident_walls_and_the_ground_leave_no_leaks_or_specks(
    gsd: float, offset: float
) -> None:
    # Every sample is lit, so a pixel darker than the darkest face seen would be a leak into a
    # solid (or between two) or false self-shadowing. The scene and the camera's aim are moved
    # together, as when a run looks at a place far from the scene's origin.
    scene = _scene(TERRACE, offset=offset)
    n = round(40.0 / gsd)
    for view_azimuth in (180.0, 222.0, 37.0):
        camera = Camera(
            n,
            n,
            gsd,
            view_zenith_deg=45.0,
            view_azimuth_deg=view_azimuth,
            target_m=(offset, offset + 6.0, 0.0),
            projection="orthographic",
        )
        value, instance = _behind_the_camera(scene, camera)
        cosines = _cosines(view_azimuth)
        assert (instance > 0).sum() * gsd**2 > 200  # the buildings are in the image
        assert value.min() > min(cosines) - 1e-4
        assert value.max() < max(cosines) + 1e-4


def test_five_kilometres_from_the_ray_origin_polygons_do_no_worse_than_boxes() -> None:
    # Rays are single precision and start an offset of 2^-20 of the distance from the ray
    # origin off a surface: 5 mm at 5 km, which shadows a strip that narrow where faces meet.
    # That is the renderer's, not the shape's: the same boxes show it in the same pixels.
    far, gsd, n = 5000.0, 0.1, 400
    houses = {name: TERRACE[name] for name in ("a", "b", "yard")}
    boxes = {
        name: {
            "geometry": {"type": "box", "size_m": [w, d, h]},
            "transform": {"translation_m": [x, y, h / 2]},
        }
        for name, x, y, w, d, h in (
            ("a", -9.0, 0.0, 6.0, 8.0, 6.0),
            ("b", -2.95, 0.0, 6.1, 8.0, 6.0),
            ("yard_s", -6.0, 9.0, 12.0, 2.0, 5.0),
            ("yard_n", -6.0, 15.0, 12.0, 2.0, 5.0),
            ("yard_w", -10.5, 12.0, 3.0, 4.0, 5.0),
            ("yard_e", -1.5, 12.0, 3.0, 4.0, 5.0),
        )
    }
    view_azimuth = 222.0
    across = round(1.5 * far / gsd)  # the image reaches from the ray origin to the block
    camera = Camera(
        2 * (n + across),
        2 * (n + across),
        gsd,
        altitude_m=20_000.0,
        view_zenith_deg=45.0,
        view_azimuth_deg=view_azimuth,
        projection="orthographic",
    )
    right, up, _ = camera.axes
    centre = np.array([far, far + 6.0, 0.0])
    block = (
        round(camera.rows / 2 - centre @ up / gsd) - n // 2,
        round(camera.cols / 2 + centre @ right / gsd) - n // 2,
        n,
        n,
    )
    bad = {}
    for name, objects in (("polygons", houses), ("boxes", boxes)):
        value, instance = _behind_the_camera(_scene(objects, offset=far), camera, block)
        assert (instance > 0).sum() * gsd**2 > 200
        assert value.max() < max(_cosines(view_azimuth)) + 1e-4
        bad[name] = value < min(_cosines(view_azimuth)) - 1e-4
    assert bad["polygons"].sum() <= 40  # of 160 000; 11 measured
    assert abs(int(bad["polygons"].sum()) - int(bad["boxes"].sum())) <= 4


@pytest.mark.parametrize("offset", [0.0, 5000.0])
@pytest.mark.parametrize("gsd", [0.1, 1.0])
def test_roofs_and_the_ground_by_the_walls_are_evenly_lit_from_above(
    gsd: float, offset: float
) -> None:
    # Sun in the south: seen from above, the ground south of the row and every roof are lit.
    n = round(32.0 / gsd)
    across = round(offset / gsd)
    zenith = 35.0
    camera = Camera(n + 2 * across, n + 2 * across, gsd, projection="orthographic")
    renderer = Renderer(
        _scene(TERRACE, offset=offset),
        camera,
        zenith,
        180.0,
        settings=RenderSettings(samples_per_pixel=4, max_depth=1),
    )
    first_row = round(camera.rows / 2 - offset / gsd) - n // 2
    first_col = round(camera.cols / 2 + offset / gsd) - n // 2
    k_dir, _, truth, _ = _render(renderer, (first_row, first_col, n, n))
    x = (np.arange(n) - n / 2 + 0.5) * gsd
    x, y = np.meshgrid(x, -x)
    value = k_dir * math.pi / RHO / math.cos(math.radians(zenith))
    south = (y < -4.0 - gsd) & (np.abs(x) < 14)
    seam = (np.abs(x + 6) < 0.5 + gsd) & (np.abs(y) < 4 - gsd)  # between a and b
    assert south.sum() >= 100
    assert seam.sum() >= 4
    np.testing.assert_allclose(value[south], 1.0, rtol=1e-5, atol=0)
    np.testing.assert_allclose(value[seam], 1.0, rtol=1e-5, atol=0)
    assert np.isin(truth.instance_id[seam], (1, 2)).all()
    np.testing.assert_allclose(truth.height_m[seam], 6.0, atol=0.02, rtol=0)


# --------------------------------------------------------------------------- energy


def test_energy_under_a_white_sky_white_surfaces_give_it_all_back() -> None:
    # Every reflectance 1 and a uniform sky of radiance 1 (the k_sky basis): every visible
    # point, roof, wall, courtyard or ground, then has radiance 1.
    scene = _scene(TERRACE, rho=1.0)
    means = []
    for seed in np.random.SeedSequence(210_3).generate_state(8):
        renderer = Renderer(
            scene,
            Camera(32, 32, 1.0, view_zenith_deg=40.0, view_azimuth_deg=200.0),
            30.0,
            90.0,
            settings=RenderSettings(
                samples_per_pixel=16, max_depth=200, roulette_from=200, seed=int(seed)
            ),
        )
        _, k_sky, _, tile = _render(renderer)
        assert tile.truncated_fraction < 1e-4
        means.append(k_sky.mean())
    means = np.array(means)
    error = means.std(ddof=1) / math.sqrt(len(means))
    difference = means.mean() - 1.0
    assert abs(difference) < 0.002
    assert abs(difference) <= max(5 * error, 1e-4)


def test_energy_grey_courtyard_matches_four_boxes() -> None:
    # A courtyard as one polygon with a hole, or as four boxes: the same radiance.
    def renders(geometry: dict[str, dict[str, Any]]) -> np.ndarray:
        scene = _scene(geometry)
        out = []
        for seed in np.random.SeedSequence([210_4, len(geometry)]).generate_state(8):
            renderer = Renderer(
                scene,
                Camera(16, 16, 1.0),
                30.0,
                140.0,
                settings=RenderSettings(samples_per_pixel=32, max_depth=12, seed=int(seed)),
            )
            k_dir, k_sky, _, _ = _render(renderer)
            out.append([k_dir.mean(), k_sky.mean()])
        return np.array(out)

    boxes = {
        name: {
            "geometry": {"type": "box", "size_m": [w, d, 5.0]},
            "transform": {"translation_m": [x, y, 2.5]},
        }
        for name, x, y, w, d in (
            ("s", 0, -3, 8, 2),
            ("n", 0, 3, 8, 2),
            ("w", -3, 0, 2, 4),
            ("e", 3, 0, 2, 4),
        )
    }
    ring = {"ring": _prism(_rect(-4, -4, 4, 4), 5.0, [_rect(-2, -2, 2, 2)])}
    a, b = renders(boxes), renders(ring)
    error = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    assert (np.abs(a.mean(0) - b.mean(0)) <= 5 * error + 1e-6).all()


# --------------------------------------------------------------------------- layered roof


def test_a_layered_roof_has_the_abundances_of_its_painted_area() -> None:
    # an 8 x 8 m roof 4 m up with paint from its west edge to x = 3.25 m
    paint = {
        "type": "markings",
        "material": "paint",
        "strokes": [{"type": "segment", "start_m": [-2, 4], "end_m": [3.25, 4], "width_m": 20}],
    }
    scene = compile_scene(
        SceneSpec.model_validate(
            {
                "kind": "scene",
                "schema_version": 0,
                "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 90},
                "ground": {"material": "m"},
                "materials": {
                    "m": {"reflectance": RHO},
                    "paint": {"reflectance": 0.8},
                    "roof": {"type": "layered", "base": {"material": "m"}, "layers": [paint]},
                },
                "objects": {
                    "h": {
                        "geometry": _prism(_rect(0, 0, 8, 8), 4.0),
                        "material": "m",
                        "slots": {"roof": "roof"},
                        "semantic_class": "building",
                        "instance_id": 1,
                    }
                },
            }
        )
    )
    n, gsd = 16, 0.5  # pixel edges at whole and half metres: the paint ends half-way in column 6
    renderer = Renderer(
        scene,
        Camera(n, n, gsd, target_m=(4.0, 4.0, 4.0), projection="orthographic"),
        30.0,
        90.0,
        settings=RenderSettings(samples_per_pixel=64, max_depth=1),
    )
    _, _, truth, _ = _render(renderer)
    share = truth.material_abundance[..., scene.labels.materials.index("paint")]
    assert (truth.instance_id == 1).all()
    np.testing.assert_allclose(truth.height_m, 4.0, atol=1e-4, rtol=0)
    np.testing.assert_allclose(share[:, :6], 1.0, atol=1e-6, rtol=0)
    np.testing.assert_allclose(share[:, 7:], 0.0, atol=1e-6, rtol=0)
    # Column 6 is half painted. Its 16 x 64 samples, if independent, would give a standard
    # error of sqrt(0.25 / 1024) = 0.0156 (stratified samples do better): five of those.
    assert share[:, 6].mean() == pytest.approx(0.5, abs=0.08)


def test_the_mesh_has_the_roof_in_its_slot_and_starts_at_its_base() -> None:
    geometry = ExtrudedPolygon(
        type="extruded_polygon", outer_m=_rect(0, 0, 4, 4), base_m=2.0, top_m=5.0
    )
    mesh = prism_mesh(geometry)
    assert mesh.face_slot is not None
    z = mesh.vertices[mesh.faces, 2]
    named = np.array(mesh.slots)[mesh.face_slot]
    assert z.min() == 2.0
    assert (z[named == "roof"] == 5.0).all()
    assert (named == "roof").sum() == 2
