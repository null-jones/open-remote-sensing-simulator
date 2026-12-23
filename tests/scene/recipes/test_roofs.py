import math

import numpy as np
import pytest
from tests.scene.recipes.fake_library import add_asset, make_library

from orss.render import meshio
from orss.render.geometry import TriangleMesh
from orss.scene.layered import compile_scene
from orss.scene.recipes._common import Materials, parse
from orss.scene.recipes._roofs import EDGE_M, RoofArea, roof_areas, roof_surface
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.car_park import CarParkParams, car_park
from orss.scene.spec import SceneSpec


def quad(a, b, c, d):
    """Two faces of a quadrilateral, counter-clockwise."""
    return [(a, b, c), (a, c, d)]


def mesh_of(*quads):
    corners = [p for q in quads for face in q for p in face]
    return np.array(corners, float), np.arange(len(corners)).reshape(-1, 3)


def slab(x0, y0, x1, y1, z):
    return quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def test_flat_roofs_are_found_and_copings_are_left_out():
    coping = slab(0.0, 0.0, 20.0, 0.3, 6.5)
    wall = quad((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (20.0, 0.0, 6.0), (0.0, 0.0, 6.0))
    areas = roof_areas(*mesh_of(slab(0, 0, 20, 12, 6.0), coping, wall), (5.0, 1.0, 0.0),
                       sloped=False)  # fmt: skip
    (area,) = areas
    assert area.down is None
    assert area.height_m == pytest.approx(6.0)
    xs, ys = zip(*area.outer, strict=True)
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((5.0, 25.0, 1.0, 13.0))


def test_a_cornice_round_a_higher_deck_is_not_roof():
    # the lower slab shows only as a 2 m ring round the upper one
    areas = roof_areas(*mesh_of(slab(0, 0, 30, 24, 10.0), slab(2, 2, 28, 22, 11.0)),
                       (0.0, 0.0, 0.0), sloped=False)  # fmt: skip
    assert [a.height_m for a in areas] == [pytest.approx(11.0)]
    # a wide one is a lower roof, with the deck cut out of it
    areas = roof_areas(*mesh_of(slab(0, 0, 30, 24, 10.0), slab(8, 8, 22, 16, 11.0)),
                       (0.0, 0.0, 0.0), sloped=False)  # fmt: skip
    assert [len(a.holes) for a in areas] == [1, 0]


def test_the_two_sides_of_a_gable_run_down_opposite_ways():
    ridge = quad((0, 0, 4.0), (20, 0, 4.0), (20, 6, 6.0), (0, 6, 6.0))
    other = quad((0, 6, 6.0), (20, 6, 6.0), (20, 12, 4.0), (0, 12, 4.0))
    areas = roof_areas(*mesh_of(ridge, other), (0.0, 0.0, 0.0), sloped=True)
    downs = sorted(a.down for a in areas)
    assert downs == [pytest.approx((0.0, -1.0), abs=1e-6), pytest.approx((0.0, 1.0), abs=1e-6)]


LONG = RoofArea(((0.0, 0.0), (40.0, 0.0), (40.0, 12.0), (0.0, 12.0)))


def materials():
    return Materials(parse(CarParkParams, {}))


def layers_of(document):
    return {layer["name"]: layer for layer in document["layers"]}


def direction(stroke):
    (ax, ay), (bx, by) = stroke["start_m"], stroke["end_m"]
    return math.degrees(math.atan2(by - ay, bx - ax)) % 180.0


def length(stroke):
    return math.dist(stroke["start_m"], stroke["end_m"])


def test_membrane_seams_follow_the_long_side_with_few_end_laps():
    layers = layers_of(roof_surface("membrane", materials(), [LONG], seed=3))
    seams, laps = layers["seams"]["strokes"], layers["roll_ends"]["strokes"]
    assert {round(direction(s)) % 180 for s in seams} == {0}
    assert len(seams) in (11, 12)  # one a metre over 12 m
    # rolls are 8 to 15 m long, so a 40 m strip has 1 to 4 ends
    assert len(seams) <= len(laps) <= 4 * len(seams)
    assert sum(map(length, laps)) < 0.25 * sum(map(length, seams))
    assert len(layers["ponding"]["centers_m"]) >= 3
    outlines = layers["repair_edges"]["strokes"]
    assert 3 <= len(outlines) <= 5
    # every layer stops short of the edges, where the parapet stands
    for layer in layers.values():
        inside, edges = layer["masks"]
        assert inside["type"] == "inside_areas"
        assert edges["invert"] is True
        assert edges["distance_m"] == EDGE_M


def test_metal_ribs_run_down_the_slope_and_sheet_ends_across_it():
    area = RoofArea(LONG.outer, down=(0.0, 1.0))
    layers = layers_of(roof_surface("metal", materials(), [area], seed=3))
    ribs = layers["ribs"]["strokes"]
    down = [s for s in ribs if round(direction(s)) == 90]
    across = [s for s in ribs if round(direction(s)) == 0]
    assert len(down) + len(across) == len(ribs)
    assert 40 / 0.6 - 1 <= len(down) <= 40 / 0.4 + 1
    assert across
    assert {"sheets_light", "sheets_dark", "streaks", "rust"} <= set(layers)


@pytest.mark.parametrize("kind", ["membrane", "metal"])
def test_the_same_seed_gives_the_same_roof_and_it_compiles(kind):
    use = materials()
    first = roof_surface(kind, use, [LONG], seed=5)
    assert first == roof_surface(kind, materials(), [LONG], seed=5)
    assert first != roof_surface(kind, materials(), [LONG], seed=6)
    spec = SceneSpec.model_validate({
        "kind": "scene", "schema_version": 0, "seed": 1,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "roofing"},
        "materials": {**use.table, "roofing": first}, "objects": {},
    })  # fmt: skip
    surface = compile_scene(spec).surface(0)
    at = np.array([[20.0, 6.0], [20.0, 0.1], [100.0, 100.0]])
    weights = surface.weights(at)
    assert weights.sum(axis=0) == pytest.approx(1.0)
    # at the edge and outside the roof only the base shows
    assert surface.coverages(at[1:]).max() == 0.0


@pytest.mark.parametrize(("material_class", "kind"), [
    ("roof.bitumen_membrane", "membrane"), ("roof.metal_sheet", "metal"),
])  # fmt: skip
def test_a_library_roof_without_a_map_gets_its_pattern(tmp_path, monkeypatch, material_class, kind):
    root = make_library(tmp_path / "lib")
    add_asset(root, "buildings", "shed", (18.0, 12.0, 9.0), 0.1,
              [{"name": "top", "material_class": material_class}])  # fmt: skip
    vertices, faces = mesh_of(slab(-9, -6, 9, 6, 9.0))
    mesh = TriangleMesh(vertices, faces, face_slot=np.zeros(len(faces), int), slots=("top",))
    monkeypatch.setattr(meshio, "load_mesh", lambda data, path: mesh)
    library = AssetLibrary.open([root])
    document = car_park(library, bays=20, seed=1, building="shed")
    name = f"{kind}_roof_surface"
    assert document["objects"]["building"]["slots"]["top"] == name
    assert document["materials"][name]["layers"]
    SceneSpec.model_validate(document)


def test_a_mesh_that_cannot_be_read_keeps_the_plain_material(tmp_path):
    root = make_library(tmp_path / "lib")
    add_asset(root, "buildings", "shed", (18.0, 12.0, 9.0), 0.1,
              [{"name": "top", "material_class": "roof.metal_sheet"}])  # fmt: skip
    document = car_park(AssetLibrary.open([root]), bays=20, seed=1, building="shed")
    assert document["objects"]["building"]["slots"]["top"] != "metal_roof_surface"


def test_a_dark_seam_is_the_measured_roof_itself_made_darker() -> None:
    """With measured spectra the roof's spectrum is not known to the recipe: each dark tone is
    the membrane times a factor, so it is darker than its roof at every wavelength."""
    area = RoofArea(((0.0, 0.0), (30.0, 0.0), (30.0, 12.0), (0.0, 12.0)))
    use = Materials(parse(CarParkParams, {"spectra": "measured"}))
    surface = roof_surface("membrane", use, [area], seed=1)
    base = surface["base"]["material"]
    dark = [x for x in surface["layers"] if x["name"].split("_")[0] in ("seams", "ponding")]
    assert dark
    assert all(x["material"] == base and 0 < x["factor"] < 1 for x in dark)
    assert not any("seam" in name or "pond" in name for name in use.table)
    spec = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 90},
            "materials": {**use.table, "roofing": surface},
            "ground": {"material": "roofing", "semantic_class": "ground"},
            "objects": {},
        }
    )
    factors = {m.factor for m in compile_scene(spec).materials if m.material_id == base}
    assert {0.72, 0.62} <= factors
    drawn = Materials(parse(CarParkParams, {}))
    surface = roof_surface("membrane", drawn, [area], seed=1)
    assert all("factor" not in x for x in surface["layers"])
    assert "illustrative_roof_seam" in drawn.table


def test_sheet_ends_are_staggered_and_the_tones_are_close() -> None:
    area = RoofArea(((0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)), down=(0.0, 1.0))
    use = Materials(parse(CarParkParams, {}))
    surface = roof_surface("metal", use, [area], seed=2)
    strokes = [s for x in surface["layers"] if x["name"].startswith("ribs") for s in x["strokes"]]
    joints = [s for s in strokes if abs(s["start_m"][1] - s["end_m"][1]) < 1e-6]
    # ends at many places, not on a few lines over the whole roof
    assert len({round(s["start_m"][1], 1) for s in joints}) > 8
    assert max(abs(s["end_m"][0] - s["start_m"][0]) for s in joints) < 10.0
    values = lambda name: np.mean(use.table[f"illustrative_{name}"]["reflectance"]["values"])  # noqa: E731
    assert values("sheet_light") / values("sheet_dark") < 1.12


def test_a_measured_membrane_has_no_light_hand_drawn_patch() -> None:
    area = RoofArea(((0.0, 0.0), (30.0, 0.0), (30.0, 12.0), (0.0, 12.0)))
    use = Materials(parse(CarParkParams, {"spectra": "measured"}))
    surface = roof_surface("membrane", use, [area], seed=1)
    assert not any("silt" in name or "repair_old" in name for name in use.table)
    silt = [x for x in surface["layers"] if x["name"] == "silt"]
    assert silt
    assert all(x["strength"][1] <= 0.06 for x in silt)
