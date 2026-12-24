"""WP-2.10b-3: extruded polygons in the 3D view."""

import io
from typing import Any

import numpy as np
import pytest
from PIL import Image
from view_helpers import Glb, scene_of

from orss.scene.spec.models import SceneSpec
from orss.services.scene3d import view as view_module
from orss.services.scene3d.colour import reflectance_to_linear_rgb
from orss.services.scene3d.view import SceneView, view_of

# an L of 8 x 6 m less its 5 x 4 m corner, and a 10 x 10 m yard round a 4 x 4 m court
ELL = [[0, 0], [8, 0], [8, 2], [3, 2], [3, 6], [0, 6]]
YARD = [[0, 0], [10, 0], [10, 10], [0, 10]]
COURT = [[3, 3], [7, 3], [7, 7], [3, 7]]
RED = {"reflectance": {"type": "tabulated", "wavelength_nm": [350, 590, 610, 1100],
                       "values": [0.05, 0.05, 0.7, 0.7]}}  # fmt: skip


def prism(
    outline: list[list[float]], number: int, *, at: tuple[float, float] = (0, 0), **more: Any
) -> dict[str, Any]:
    geometry = {"type": "extruded_polygon", "outer_m": outline, "top_m": 5}
    if holes := more.pop("holes", None):
        geometry["holes_m"] = holes
    return {
        "geometry": geometry,
        "transform": {"translation_m": [*at, 0], **more.pop("transform", {})},
        "material": "paint",
        "semantic_class": "building",
        "instance_id": number,
        **more,
    }


def draw(scene: SceneSpec, **more: Any) -> SceneView:
    return view_of(scene, name="s", run=None, revision="r", mesh_bounds={}, **more)


def primitives(glb: Glb, name: str) -> list[tuple[int, np.ndarray]]:
    """``(material, (n, 3, 3) corners in scene metres)`` of each primitive of an object."""
    for extras, mesh, m in glb.copies():
        if extras["id"] == name:
            out = []
            for p in glb.json["meshes"][mesh]["primitives"]:
                points = glb.accessor(p["attributes"]["POSITION"]) @ m[:3, :3].T + m[:3, 3]
                world = np.column_stack([points[:, 0], -points[:, 2], points[:, 1]]) + glb.origin
                out.append((p["material"], world[glb.accessor(p["indices"]).reshape(-1, 3)]))
            return out
    raise KeyError(name)


def triangles(glb: Glb, name: str) -> np.ndarray:
    return np.concatenate([corners for _, corners in primitives(glb, name)])


@pytest.mark.parametrize(
    ("outline", "holes", "area"), [(ELL, None, 28.0), (YARD, [COURT], 100.0 - 16.0)]
)
def test_a_polygon_is_drawn_as_a_closed_solid_facing_outwards(
    outline: list[list[float]], holes: list[Any] | None, area: float
) -> None:
    scene = scene_of({"a": prism(outline, 1, holes=holes, at=(100, -40))})
    view = draw(scene)
    corners = triangles(Glb(view.glb), "a")
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    # divergence theorem: the signed volume of a closed mesh wound outwards is its volume
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    assert volume == pytest.approx(area * 5, rel=1e-4)  # float32 positions
    normals = np.cross(b - a, c - a) / 2
    up = normals[:, 2] > 1e-6
    assert normals[up, 2].sum() == pytest.approx(area, rel=1e-5)
    (obj,) = view.info.objects
    assert (obj.shape, obj.drawn, obj.placeholder, obj.simplified) == (
        "extruded_polygon",
        True,
        False,
        False,
    )
    assert obj.height_m == pytest.approx(5)


def test_walls_and_roof_have_their_own_colours() -> None:
    scene = scene_of({"a": prism(ELL, 1, slots={"roof": "red"})}, {"red": RED})
    view = draw(scene)
    glb = Glb(view.glb)
    parts = primitives(glb, "a")
    assert len(parts) == 2
    wanted = reflectance_to_linear_rgb([350, 590, 610, 1100], [0.05, 0.05, 0.7, 0.7])
    assert wanted is not None
    for material, corners in parts:
        flat = bool(np.ptp(corners[..., 2], axis=1).max() < 1e-4)  # the roof
        colour = glb.json["materials"][material]["pbrMetallicRoughness"]["baseColorFactor"]
        assert colour[:3] == pytest.approx(list(wanted) if flat else [0.5] * 3, abs=1e-6)


def test_equal_polygons_share_one_mesh_and_are_counted() -> None:
    scene = scene_of({"a": prism(ELL, 1), "b": prism(ELL, 2, at=(20, 0))})
    view = draw(scene)
    one = draw(scene_of({"a": prism(ELL, 1)}))
    assert view.info.stored_triangles == one.info.stored_triangles
    assert view.info.triangles - one.info.triangles == one.info.stored_triangles
    assert view.info.glb_bytes == len(view.glb)


def test_a_layered_roof_is_baked_over_the_roof() -> None:
    # red paint on the western half of the roof, grey elsewhere
    roof = {
        "type": "layered",
        "base": {"material": "paint"},
        "layers": [
            {
                "type": "markings",
                "material": "red",
                # a stroke as wide as the roof, from its west edge to its middle
                "strokes": [
                    {"type": "segment", "start_m": [100, 50], "end_m": [105, 50], "width_m": 10}
                ],
            }
        ],
    }
    scene = scene_of(
        {"a": prism(YARD, 1, at=(100, 45), slots={"roof": "roof"})}, {"red": RED, "roof": roof}
    )
    for coarse in (False, True):
        view = draw(scene, coarse=coarse)
        (obj,) = view.info.objects
        assert obj.textured
        (texture,) = [t for t in view.info.textures if t.target == "a"]
        assert view.info.coarse is coarse
        glb = Glb(view.glb)
        number = next(
            i
            for i, image in enumerate(glb.json["images"])
            if Image.open(io.BytesIO(glb.image(i))).size == (texture.width, texture.height)
        )
        pixels = np.asarray(Image.open(io.BytesIO(glb.image(number))).convert("RGB"), float)
        west, east = pixels[:, : texture.width // 4], pixels[:, -texture.width // 4 :]
        assert (west[..., 0] - west[..., 1]).min() > 100  # red
        assert np.abs(east[..., 0] - east[..., 1]).max() < 2  # grey


def test_a_polygon_over_the_limit_is_shown_as_its_box(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(view_module, "MAX_STORED_TRIANGLES", 10)
    view = draw(scene_of({"a": prism(ELL, 1, slots={"walls": "paint"})}))
    (obj,) = view.info.objects
    assert obj.simplified
    assert obj.drawn
    assert any("shown as boxes" in n for n in view.info.notes)


def test_a_shape_the_view_cannot_draw_is_its_box_with_a_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = view_module._shape
    monkeypatch.setattr(
        view_module,
        "_shape",
        lambda obj: ("unknown", (1.0, 1.0, 1.0)) if obj.instance_id == 1 else real(obj),
    )
    view = draw(scene_of({"a": prism(ELL, 1), "b": prism(ELL, 2, at=(20, 0))}))
    first, second = view.info.objects
    assert first.placeholder
    assert first.drawn
    assert "cannot draw the shape 'extruded_polygon'" in (first.note or "")
    assert second.note is None
    assert not second.placeholder
    assert any("cannot draw yet: 1 object (a)" in n for n in view.info.notes)
    assert not any("in place of the mesh" in n for n in view.info.notes)
    drawn = triangles(Glb(view.glb), "a").reshape(-1, 3)
    assert np.ptp(drawn, axis=0) == pytest.approx([8, 6, 5], rel=1e-5)


class _Cone:
    """A geometry no part of the program knows."""

    type = "cone"


def test_a_geometry_type_nothing_knows_never_raises() -> None:
    scene = scene_of({"a": prism(ELL, 1)})
    strange = scene.objects["a"].model_copy(update={"geometry": _Cone()})
    view = draw(scene.model_copy(update={"objects": {"a": strange}}))
    (obj,) = view.info.objects
    assert not obj.drawn
    assert obj.shape == "cone"
    assert "cannot draw the shape 'cone'" in (obj.note or "")


def test_a_rectangle_polygon_has_the_3d_bounds_of_a_box() -> None:
    rectangle = prism([[-3, -2], [3, -2], [3, 2], [-3, 2]], 1, at=(7, 8))
    boxed = {
        **rectangle,
        "geometry": {"type": "box", "size_m": [6, 4, 5]},
        "transform": {"translation_m": [7, 8, 2.5]},
    }
    a, b = (draw(scene_of({"a": obj})).info for obj in (rectangle, boxed))
    assert (a.bounds_min_m, a.bounds_max_m, a.triangles) == (
        b.bounds_min_m,
        b.bounds_max_m,
        b.triangles,
    )
    assert a.objects[0].size_m == b.objects[0].size_m
    assert a.objects[0].center_m == b.objects[0].center_m


def test_one_outline_with_two_roofs_is_drawn_as_two_shapes() -> None:
    """WP-2.10e: polygons share a mesh only when their roofs and facades are the same."""

    def scene(second: str) -> dict[str, Any]:
        one, two = prism(YARD, 1), prism(YARD, 2, at=(20, 0))
        one["geometry"]["roof"] = {"form": "gabled", "rise_m": 3}
        two["geometry"]["roof"] = {"form": second, "rise_m": 3}
        return {"one": one, "two": two}

    tops = []
    for second in ("gabled", "hipped"):
        drawn = draw(scene_of(scene(second), {"paint": RED}))
        tops.append(len(Glb(drawn.glb).json["meshes"]))
    assert tops[1] == tops[0] + 1
