"""WP-8.3b: the water in the 3D view."""

from typing import Any

import numpy as np
import pytest
from view_helpers import Glb, box, scene_of

from orss.services.scene3d.colour import linear_to_srgb, srgb_to_linear
from orss.services.scene3d.view import view_of
from orss.services.scene3d.water import WATER_NM, seen_through_water

#: the surface's own reflection at normal incidence, n = 1.34: ((n - 1) / (n + 1))^2
SURFACE = (0.34 / 2.34) ** 2
SQUARE = [[-6, -6], [6, -6], [6, 6], [-6, 6]]
WEST = [[-6, -6], [-2, -6], [-2, 6], [-6, 6]]
SAND = {"reflectance": 0.5}


def water(outline: bool = True, **bottom: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "preset": "pure_water",
        "bottom": {
            "depth": 10.0,
            "material": "sand",
            "zones": [{"depth_m": 1.0, "areas": [{"outer_m": WEST}]}],
            **bottom,
        },
    }
    if outline:
        body["outline"] = {"areas": [{"outer_m": SQUARE}]}
    return body


def draw(body: dict[str, Any]) -> Any:
    scene = scene_of({"a": box(10, 0, 1, [1, 1, 2], 1)}, {"sand": SAND}, water=body)
    return view_of(scene, name="s", run=None, revision="r", mesh_bounds={})


def parts(glb: Glb) -> list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]]:
    """``(extras, triangles in scene metres (n, 3, 3), material)`` of every node."""
    out = []
    for extras, mesh, matrix in glb.copies():
        primitive = glb.json["meshes"][mesh]["primitives"][0]
        points = glb.accessor(primitive["attributes"]["POSITION"]).astype(float)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        # glTF is y up: (east, up, -north)
        scene = np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1) + glb.origin
        faces = glb.accessor(primitive["indices"]).astype(int).reshape(-1, 3)
        out.append((extras, scene[faces], glb.json["materials"][primitive["material"]]))
    return out


def test_water_of_no_depth_over_a_black_bottom_shows_the_surfaces_reflection() -> None:
    black = np.zeros_like(WATER_NM)
    # rel 7 %: n is that of each wavelength, not 1.34
    np.testing.assert_allclose(seen_through_water(black, 0.0), SURFACE, rtol=0.07)


def test_at_no_depth_the_bottom_is_seen_through_the_surface_alone() -> None:
    # F + T B rho / (1 - s rho), with T = (1 - F) / n^2 and the diffuse transmission from air
    # B = 1 - 0.066, so that from below s = 1 - B / n^2 = 0.48 (Austin, 1974, n = 1.34);
    # rel 1.5 %: n runs from 1.33 to 1.34 over these wavelengths
    diffuse = 1 - 0.066
    through = (1 - SURFACE) / 1.34**2
    expected = SURFACE + through * diffuse * 0.5 / (1 - 0.48 * 0.5)
    seen = seen_through_water(np.full_like(WATER_NM, 0.5), 0.0)
    np.testing.assert_allclose(seen, expected, rtol=0.015)


def test_deep_pure_water_glows_blue_of_its_own() -> None:
    """WP-8.1b review M5: the colour comes from the column that scatters."""
    glow = seen_through_water(np.zeros_like(WATER_NM), 300.0) - SURFACE
    blue, red = np.searchsorted(WATER_NM, [450.0, 650.0])
    assert glow[blue] > 0.01
    assert glow[blue] > 20 * glow[red]


def test_red_fades_with_depth_and_long_before_blue() -> None:
    sand = np.full_like(WATER_NM, 0.5)
    one, ten = seen_through_water(sand, 1.0), seen_through_water(sand, 10.0)
    assert np.all(ten < one)
    blue, red = np.searchsorted(WATER_NM, [450.0, 650.0])
    assert ten[red] - SURFACE < 0.05 * (ten[blue] - SURFACE)


def test_the_ground_is_left_open_over_the_water() -> None:
    nodes = parts(Glb(draw(water()).glb))
    ground = [t for extras, t, _ in nodes if extras.get("ground")]
    assert ground
    centres = np.concatenate(ground).mean(axis=1)
    inside = (np.abs(centres[:, 0]) < 5.9) & (np.abs(centres[:, 1]) < 5.9)
    assert not inside.any()
    # and there is ground round it
    assert (np.abs(centres[:, 0]) > 6).any()


def test_a_faint_surface_at_the_level_lies_over_bottoms_at_their_depths() -> None:
    nodes = parts(Glb(draw(water()).glb))
    wet = [(e, t, m) for e, t, m in nodes if e.get("water")]
    surface = [(t, m) for e, t, m in wet if "depth_m" not in e]
    assert surface
    for triangles, material in surface:
        np.testing.assert_allclose(triangles[:, :, 2], 0.0, atol=1e-5)
        assert material["alphaMode"] == "BLEND"
    lowest = {e["depth_m"]: t[:, :, 2].mean(axis=1) for e, t, _ in wet if "depth_m" in e}
    assert set(lowest) == {1.0, 10.0}
    # the 1 m step, and the deepest floor
    assert np.isclose(lowest[1.0], -1.0, atol=1e-5).any()
    assert np.isclose(lowest[10.0], -10.0, atol=1e-5).any()
    assert all(e["class"] == "water" for e, _, _ in wet)


def test_no_wall_is_drawn_and_the_bottom_goes_on_under_the_bank() -> None:
    """Walls are not simulated: every bottom is level, and beside the water it lies as at the
    nearest point of the outline."""
    wet = [(e, t) for e, t, _ in parts(Glb(draw(water()).glb)) if e.get("water")]
    for _, triangles in wet:
        np.testing.assert_allclose(np.ptp(triangles[:, :, 2], axis=1), 0.0, atol=1e-5)

    def depths_at(x: float, y: float) -> set[float]:
        found = set()
        for extras, triangles in wet:
            if "depth_m" in extras:
                low, high = triangles[:, :, :2].min(axis=1), triangles[:, :, :2].max(axis=1)
                if np.any(np.all((low <= (x, y)) & ((x, y) <= high), axis=1)):
                    found.add(extras["depth_m"])
        return found

    # the western strip is 1 m deep from x = -6 to -2: so is the bank beside it
    assert depths_at(-4.0, 0.3) == depths_at(-8.0, 0.3) == depths_at(-4.0, 8.0) == {1.0, 10.0}
    assert depths_at(3.0, 0.3) == depths_at(8.0, 0.3) == depths_at(3.0, -8.0) == {10.0}
    # and the deepest reaches far enough that a flat look does not pass it by
    assert depths_at(50.0, 0.3) == depths_at(0.0, 50.0) == {10.0}


def test_surface_and_bottom_blend_to_the_colour_told() -> None:
    view = draw(water())
    nodes = parts(Glb(view.glb))
    surface = next(m for e, _, m in nodes if e.get("water") and "depth_m" not in e)
    *top, alpha = surface["pbrMetallicRoughness"]["baseColorFactor"]
    for zone in view.info.water.zones:
        material = next(m for e, _, m in nodes if e.get("depth_m") == zone.depth_m)
        under = material["pbrMetallicRoughness"]["baseColorFactor"][:3]
        blend = alpha * linear_to_srgb(np.array(top)) + (1 - alpha) * linear_to_srgb(
            np.array(under)
        )
        told = np.array([int(zone.colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        # to the rounding of the colour told (a byte) and of the file (6 places)
        np.testing.assert_allclose(blend, told, atol=1.5 / 255)
    assert srgb_to_linear(np.array([0.0, 1.0])) == pytest.approx([0.0, 1.0])


def test_the_zones_are_told_with_their_depths_and_colours() -> None:
    info = draw(water()).info.water
    assert info.outline
    assert [z.depth_m for z in info.zones] == [10.0, 1.0]
    deep, shallow = (sum(int(z.colour[i : i + 2], 16) for i in (1, 3, 5)) for z in info.zones)
    assert shallow > deep


def test_water_with_no_outline_covers_everything() -> None:
    view = draw(water(outline=False))
    assert not view.info.water.outline
    nodes = parts(Glb(view.glb))
    assert not [1 for e, _, _ in nodes if e.get("ground")]
    west, _south, _east, north = view.info.ground.extent_m
    surface = np.concatenate([t for e, t, _ in nodes if e.get("water") and "depth_m" not in e])
    assert surface[:, :, 0].min() == pytest.approx(west, abs=1e-3)
    assert surface[:, :, 1].max() == pytest.approx(north, abs=1e-3)


def test_a_scene_without_water_has_none() -> None:
    scene = scene_of({"a": box(0, 0, 1, [1, 1, 2], 1)})
    view = view_of(scene, name="s", run=None, revision="r", mesh_bounds={})
    assert view.info.water is None


def test_the_notes_say_the_water() -> None:
    notes = draw(water()).info.notes
    assert any(n.startswith("water, level at 0 m inside its outline, 1 and 10 m") for n in notes)
