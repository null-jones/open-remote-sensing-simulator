"""Draped solids (WP-2.9b-5b, ADR-0003 decision 4).

Oracles: on any ground, the space between two surfaces a height ``h`` apart over a footprint of
area ``A`` has volume ``A h``, and a closed mesh's area vectors sum to nothing; on a plane the
top's area is ``A sqrt(1 + a^2 + b^2)``; and ``TerrainSurface.height``, which the cutting does
not use for the tops, gives the ground under any point of them.
"""

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from tests.scene.test_placement import plane, rough, scene, terrain_of

from orss.errors import OutsideTerrainError
from orss.render.geometry import TriangleMesh
from orss.render.scene import compile_scene
from orss.scene.drape import draped_mesh
from orss.scene.placement import seat_scene
from orss.scene.recipes import car_park
from orss.scene.spec.models import ScatterChoice, SceneSpec
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.instances import instances_of, seated

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


def box(at: tuple[float, float], size: tuple[float, float, float], turn: float = 0.0,
        lift: float = 0.0) -> dict[str, Any]:  # fmt: skip
    return {
        "geometry": {"type": "box", "size_m": list(size)},
        "transform": {
            "translation_m": [*at, size[2] / 2 + lift],
            "rotation_deg": [0, 0, turn],
        },
        "seat": "drape",
    }


def kerb_ring() -> dict[str, Any]:
    """A 0.15 m wide kerb round a 20 x 12 m rectangle."""
    return {
        "geometry": {
            "type": "extruded_polygon",
            "outer_m": [[-10.15, -6.15], [10.15, -6.15], [10.15, 6.15], [-10.15, 6.15]],
            "holes_m": [[[-10, -6], [10, -6], [10, 6], [-10, 6]]],
            "top_m": 0.12,
        },
        "transform": {"translation_m": [3.0, -2.0, 0.0]},
        "seat": "drape",
    }


KERB_AREA = 20.3 * 12.3 - 20 * 12


def signed_volume(mesh: TriangleMesh) -> float:
    a, b, c = (mesh.vertices[mesh.faces[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def area_vectors(mesh: TriangleMesh) -> np.ndarray:
    a, b, c = (mesh.vertices[mesh.faces[:, k]] for k in range(3))
    return np.cross(b - a, c - a) / 2


@pytest.mark.parametrize(
    ("entry", "area", "height"),
    [
        (box((3.0, 5.0), (40.0, 0.3, 1.8), turn=33.0, lift=0.5), 12.0, 1.8),
        ({**kerb_ring(), "geometry": {**kerb_ring()["geometry"], "base_m": 0.05}}, KERB_AREA, 0.07),
    ],
)
def test_a_raised_drape_encloses_area_times_height_on_rough_ground(
    entry: dict[str, Any], area: float, height: float
) -> None:
    doc = scene({"wall": entry})
    mesh = draped_mesh("wall", doc.objects["wall"], terrain_of(rough))
    # closed: the area vectors cancel; outward: the volume is positive and exact
    np.testing.assert_allclose(area_vectors(mesh).sum(axis=0), 0.0, atol=1e-6)
    assert signed_volume(mesh) == pytest.approx(area * height, rel=1e-6, abs=0)


def test_the_top_is_the_height_above_the_ground_under_every_point() -> None:
    ground = terrain_of(rough)
    doc = scene({"hedge": box((1.0, 2.0), (30.0, 0.8, 1.5), turn=-70.0)})
    mesh = draped_mesh("hedge", doc.objects["hedge"], ground)
    corners = mesh.vertices[mesh.faces]
    normal = area_vectors(mesh)
    top = corners[normal[:, 2] > 1e-9]
    rng = np.random.default_rng(3)
    weights = rng.dirichlet((1, 1, 1), len(top))
    points = np.einsum("nk,nkj->nj", weights, top)
    np.testing.assert_allclose(
        points[:, 2], ground.height(points[:, 0], points[:, 1]) + 1.5, atol=1e-8
    )
    # resting on the ground: no underside
    assert not (normal[:, 2] < -1e-9).any()


def test_on_a_plane_the_areas_are_those_of_the_tilted_footprint() -> None:
    doc = scene({"kerb": kerb_ring()})
    mesh = draped_mesh("kerb", doc.objects["kerb"], terrain_of(plane))
    areas = area_vectors(mesh)
    walls = mesh.face_slot == 0
    tops = np.linalg.norm(areas[~walls], axis=1).sum()
    assert tops == pytest.approx(KERB_AREA * math.sqrt(1 + 0.3**2 + 0.1**2), rel=1e-6, abs=0)
    # vertical walls of a constant height: the outline's horizontal length times it
    around = 2 * (20.3 + 12.3) + 2 * (20 + 12)
    assert np.linalg.norm(areas[walls], axis=1).sum() == pytest.approx(
        around * 0.12, rel=1e-6, abs=0
    )


def test_a_thin_solid_between_two_lines_of_posts_is_whole() -> None:
    doc = scene({"rail": box((1.3, 1.1), (1.5, 0.05, 0.2), lift=1.0)})
    mesh = draped_mesh("rail", doc.objects["rail"], terrain_of(rough))
    assert signed_volume(mesh) == pytest.approx(1.5 * 0.05 * 0.2, rel=1e-6, abs=0)


def test_compiling_drapes_on_terrain_and_ignores_it_on_flat_ground() -> None:
    doc = scene({"wall": box((0.0, 0.0), (20.0, 0.3, 1.0)), "kerb": kerb_ring()})
    ground = terrain_of(plane)
    data = doc.model_dump(mode="json")
    data["ground"] = {
        "type": "terrain",
        "material": "m",
        "elevation": {"path": "dem.tif", "sha256": "0" * 64, "credit": "x"},
    }
    data["origin"] = {"latitude_deg": 45.0, "longitude_deg": -3.0}
    on_terrain = type(doc).model_validate(data)
    hilly = compile_scene(on_terrain, terrain=ground)
    for instance in hilly.instances:
        np.testing.assert_array_equal(instance.matrix, np.eye(3, 4))
        vertices = hilly.meshes[instance.mesh].vertices
        under = ground.height(vertices[:, 0], vertices[:, 1])
        assert (vertices[:, 2] - under).min() == pytest.approx(0.0, abs=1e-8)
    flat = compile_scene(doc)
    assert sorted(len(flat.meshes[i.mesh].faces) for i in flat.instances) == [12, 32]
    seats = seat_scene(on_terrain, ground)
    assert {s.seat for s in seats.values()} == {"drape"}


def test_a_drape_past_the_terrain_is_refused() -> None:
    doc = scene({"wall": box((55.0, 0.0), (30.0, 0.3, 1.0))})
    with pytest.raises(OutsideTerrainError, match=r"objects\.wall"):
        seat_scene(doc, terrain_of(plane))


def _refused(entry: dict[str, Any], **others: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as raised:
        scene({"a": entry, **others})
    return str(raised.value)


def test_drape_is_for_an_upright_solid_on_its_own() -> None:
    flat = {"geometry": {"type": "plane", "size_m": [4, 4]}, "seat": "drape"}
    assert "layers of the ground's material" in _refused(flat)
    tilted = box((0, 0), (4, 1, 1))
    tilted["transform"]["rotation_deg"] = [5, 0, 0]
    assert "stands upright" in _refused(tilted)
    grouped = {**box((0, 0), (4, 1, 1)), "group": "g"}
    assert "omit group" in _refused(grouped)
    house = {
        "geometry": {
            "type": "extruded_polygon",
            "outer_m": [[0, 0], [4, 0], [4, 4]],
            "top_m": 3,
        }
    }
    levelled = {**box((0, 0), (4, 1, 1)), "level_with": "house"}
    assert "no one level" in _refused(levelled, house=house)


def test_checks_on_terrain_judge_a_drape_by_its_height_above_the_ground() -> None:
    wall = box((0.0, 0.0), (60.0, 0.3, 1.0))
    hut = {
        "geometry": {"type": "box", "size_m": [4, 4, 3]},
        "transform": {"translation_m": [20.0, 3.0, 1.5]},
    }
    data = scene({"wall": wall, "hut": hut}).model_dump(mode="json")
    data["origin"] = {"latitude_deg": 45.0, "longitude_deg": -3.0}
    data["ground"] = {
        "type": "terrain",
        "material": "m",
        "elevation": {"path": "dem.tif", "sha256": "0" * 64, "credit": "x"},
    }
    doc = SceneSpec.model_validate(data)
    ground = terrain_of(plane)  # the wall falls 18 m from end to end
    report = check_geometry(doc, terrain=ground)
    # the draped wall is not judged; the hut, which stands as it is, is cut in (WP-2.9c)
    (cut,) = report.problems
    assert (cut.code, cut.objects) == ("sinks_into_terrain", ("hut",))
    assert report.extent is not None
    seats = seat_scene(doc, ground)
    stood = seated(instances_of(doc, {}), seats)
    wall_at = stood.names.index("wall")
    assert stood.low[wall_at, 2] == pytest.approx(seats["wall"].ground_low_m, abs=1e-9)
    assert stood.high[wall_at, 2] == pytest.approx(seats["wall"].ground_high_m + 1.0, abs=1e-9)


def test_the_car_park_recipe_drapes_its_kerbs_and_tilts_its_cars() -> None:
    document = car_park(seed=1)
    seats = {name: entry.get("seat") for name, entry in document["objects"].items()}
    assert {seats[n] for n in seats if n.startswith(("kerb_", "island_"))} == {"drape"}
    assert {seats[n] for n in seats if n.startswith("car_")} == {"tilt"}
    assert seats["building"] == "plinth"
    units = [e for n, e in document["objects"].items() if n.startswith("roof_unit_")]
    assert units
    assert {e["level_with"] for e in units} == {"building"}  # they stay on the roof
    SceneSpec.model_validate(document)


def test_a_scatter_is_not_draped() -> None:
    with pytest.raises(ValidationError, match="seat"):
        ScatterChoice.model_validate(
            {
                "geometry": {"type": "box", "size_m": [1, 1, 1]},
                "material": "m",
                "semantic_class": "rock",
                "seat": "drape",
            }
        )
