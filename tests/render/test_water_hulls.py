"""WP-8.9c: the inside of a floating hull stays dry.

Oracles: a box with an open top sees only its own walls and the sky, so its floor under the
water level reads as the same box standing on land; its outer walls give by geometry which
parts of each pixel are water.
"""

from __future__ import annotations

import os
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from tests.render.render_helpers import WL, settings

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.renderer import Renderer, estimate_render
from orss.render.scene import RenderScene, compile_scene
from orss.render.water_hulls import waterline_outlines
from orss.render.water_truth import water_depths
from orss.services.specs.crosscheck import expand_scene
from orss.services.specs.documents import check_text

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

SUN = (30.0, 150.0)
#: read at import: the tests' own environment hides it
_LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY")

# -- scenes -------------------------------------------------------------------------------------

#: an open box of five slabs, inside 1.2 m, outside 1.4 m, 0.5 m high with a floor of 0.05 m
OUTER_HALF, INNER_HALF, FLOOR_M, HEIGHT_M = 0.7, 0.6, 0.05, 0.5


def slabs(bottom_m: float, floating: bool, *, floor: bool = True) -> dict[str, Any]:
    """The box of five slabs, its underside at ``bottom_m``, as one group."""

    def slab(size: list[float], at: list[float]) -> dict[str, Any]:
        out = {
            "geometry": {"type": "box", "size_m": size},
            "transform": {"translation_m": [at[0], at[1], at[2] + bottom_m]},
            "material": "boat",
            "semantic_class": "boat",
            "instance_id": 1,
            "group": "box",
        }
        return out | ({"floating": True} if floating else {})

    edge = (OUTER_HALF + INNER_HALF) / 2
    thick, z = OUTER_HALF - INNER_HALF, HEIGHT_M / 2
    out = {
        "west": slab([thick, 2 * OUTER_HALF, HEIGHT_M], [-edge, 0, z]),
        "east": slab([thick, 2 * OUTER_HALF, HEIGHT_M], [edge, 0, z]),
        "south": slab([2 * INNER_HALF, thick, HEIGHT_M], [0, -edge, z]),
        "north": slab([2 * INNER_HALF, thick, HEIGHT_M], [0, edge, z]),
    }
    if floor:
        out["floor"] = slab([2 * INNER_HALF, 2 * INNER_HALF, FLOOR_M], [0, 0, FLOOR_M / 2])
    return out


def document(objects: dict[str, Any], water: bool = True, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": SUN[0], "solar_azimuth_deg": SUN[1]},
        "ground": {"material": "ground"},
        "objects": objects,
        "materials": {"ground": {"reflectance": 0.1}, "boat": {"reflectance": 0.6}},
        **extra,
    }
    if water:
        out["water"] = {"bottom": {"depth": 2.0}}
    return out


def compiled(doc: dict[str, Any], folder: Path | None = None) -> RenderScene:
    checked = check_text(yaml.safe_dump(doc), kind="scene")
    assert checked.spec is not None, checked.issues
    spec = checked.spec if folder is None else expand_scene(checked.spec, folder)
    return compile_scene(spec, assets_dir=folder)


def renderer(
    scene: RenderScene,
    seed: int = 0,
    *,
    size: int = 16,
    gsd: float = 0.1,
    view: float = 0.0,
    target: tuple[float, float] = (0.0, 0.0),
    spp: int = 16,
) -> Renderer:
    camera = Camera(
        size,
        size,
        gsd,
        view_zenith_deg=view,
        view_azimuth_deg=90.0,
        target_m=(*target, 0.0),
        projection="orthographic",
    )
    return Renderer(scene, camera, *SUN, settings=settings(samples_per_pixel=spp, seed=seed))


def layers(found: Renderer) -> dict[str, np.ndarray]:
    """The light (sun and first sky basis together), the share of each pixel that is water, the
    depth layers and the instance mask."""
    rows, cols = found.image_shape
    light = np.zeros((rows, cols, len(WL)))
    share, depth, below = (np.full((rows, cols), np.nan) for _ in range(3))
    instance = np.zeros((rows, cols), np.int64)
    water = list(found.labels.materials).index("water") if "water" in found.labels.materials else -1
    for tile in found.tiles():
        block = tile.transfer(WL)
        r, c = block.row_offset, block.col_offset
        at = np.s_[r : r + block.shape[0], c : c + block.shape[1]]
        light[at] = block.k_dir + block.k_sky[0]
        share[at] = tile.truth.material_abundance[..., water] if water >= 0 else 0.0
        instance[at] = tile.truth.instance_id
        if water >= 0:
            window = (r, c, *block.shape)
            depth[at], below[at] = water_depths(found, window)
    return {"light": light, "water": share, "depth": depth, "below": below, "instance": instance}


def mean_and_error(values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stack = np.stack(values)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1) / np.sqrt(len(stack))


# -- acceptance 1: the floor, and the edge ------------------------------------------------------


@pytest.mark.parametrize("view", [0.0, 20.0])
def test_wp89c_1_the_floor_under_water_reads_as_on_land(view: float) -> None:
    """Same box, same sun and sky: 0.2 m under the water level, and on the ground. Eight
    independent renders each; the floor's mean light within |z| < 5 and 2 %."""
    seeds = np.random.SeedSequence(8930 + int(view)).generate_state(16)
    floating = compiled(document(slabs(-0.25, True)))
    on_land = compiled(document(slabs(0.0, False), water=False))
    means = []
    for scene, floor_m, chosen in ((floating, -0.2, seeds[:8]), (on_land, FLOOR_M, seeds[8:])):
        found = []
        for seed in chosen:
            # aim at the floor's middle, so that both see the same parts of it off nadir
            r = Renderer(
                scene,
                Camera(
                    8,
                    8,
                    0.1,
                    view_zenith_deg=view,
                    view_azimuth_deg=90.0,
                    target_m=(0.0, 0.0, floor_m),
                    projection="orthographic",
                ),
                *SUN,
                settings=settings(samples_per_pixel=32, seed=int(seed)),
            )
            out = layers(r)
            assert (out["instance"] == 1).all()
            assert (out["water"] == 0).all()
            assert np.isnan(out["depth"]).all()
            found.append(out["light"].mean(axis=(0, 1)))
        means.append(mean_and_error(found))
    (wet, wet_error), (dry, dry_error) = means
    assert (np.abs(wet - dry) < 5 * np.hypot(wet_error, dry_error)).all()
    assert wet == pytest.approx(dry, rel=0.02, abs=0)


@pytest.mark.parametrize(
    ("rim", "roll_deg", "point"),
    [(0.45, 0.0, (-0.567, 0.0, -0.1)), (0.6, 7.0, (-0.612, 0.0, -0.063))],
    ids=["tumblehome", "heeled"],
)
def test_wp89c_1_sides_that_lean_out_below_the_water(
    tmp_path: Path, rim: float, roll_deg: float, point: tuple[float, float, float]
) -> None:
    """A rim narrower than the bottom, and a heeled box: ``point`` of the inner wall lies under
    the water level and outside the waterline, and takes sun and sky as the same box on land.
    Eight independent renders each, |z| < 5 and 2 %."""
    write_box(tmp_path / "box.obj", rim=rim)
    turn = {"rotation_deg": [0, roll_deg, 0]}
    raised = 0.3  # clear of the ground on land
    seeds = np.random.SeedSequence(8940 + int(roll_deg)).generate_state(16)
    wet = compiled(document({"a": mesh_box(**turn)}), tmp_path)
    dry = compiled(
        document({"a": mesh_box((0, 0, raised), floating=False, **turn)}, water=False), tmp_path
    )
    assert wet.dry is not None
    assert not wet.dry.covers(np.array([point[:2]]))[0]
    means = []
    for scene, lift, chosen in ((wet, 0.0, seeds[:8]), (dry, raised, seeds[8:])):
        found = []
        for seed in chosen:
            r = Renderer(
                scene,
                Camera(
                    4,
                    4,
                    0.01,
                    view_zenith_deg=30.0,
                    view_azimuth_deg=90.0,
                    target_m=(point[0], point[1], point[2] + lift),
                    projection="orthographic",
                ),
                *SUN,
                settings=settings(samples_per_pixel=32, seed=int(seed)),
            )
            out = layers(r)
            assert (out["instance"] == 1).all()
            assert (out["water"] == 0).all()
            found.append(out["light"].mean(axis=(0, 1)))
        means.append(mean_and_error(found))
    (afloat, afloat_error), (land, land_error) = means
    assert (np.abs(afloat - land) < 5 * np.hypot(afloat_error, land_error)).all()
    assert afloat == pytest.approx(land, rel=0.02, abs=0)


def test_wp89c_1_water_share_depth_and_labels_at_the_edge() -> None:
    """Pixels of 0.1 m whose edges are 0.025 m off the outer walls: of the column and row at
    each edge a quarter or three quarters is water, to one sub-sample (1/16 of the pixel)."""
    target = (0.025, -0.025)
    out = layers(renderer(compiled(document(slabs(-0.25, True))), target=target, spp=64))
    left = target[0] - 0.8 + 0.1 * np.arange(16)
    south = target[1] - 0.8 + 0.1 * np.arange(16)

    def inside(low: np.ndarray) -> np.ndarray:
        return (
            np.clip(np.minimum(low + 0.1, OUTER_HALF) - np.maximum(low, -OUTER_HALF), 0, 0.1) / 0.1
        )

    expected = 1.0 - np.outer(inside(south)[::-1], inside(left))
    assert set(np.round(expected, 6).ravel()) >= {0.0, 0.25, 0.75, 1.0}
    assert np.abs(out["water"] - expected).max() <= 1 / 16
    wet = expected > 1e-9  # not a rounding of 1 - 1
    assert (np.isfinite(out["depth"]) == wet).all()
    assert (np.isfinite(out["below"]) == wet).all()
    assert out["depth"][wet] == pytest.approx(2.0, abs=1e-6)
    assert (out["instance"][~wet] == 1).all()
    assert (out["instance"][expected > 1 - 1e-9] == 0).all()


# -- acceptance 3: what still fills -------------------------------------------------------------


def floor_water(scene: RenderScene, **kw: Any) -> float:
    """The share of water in the middle of the box."""
    return float(layers(renderer(scene, size=4, spp=4, **kw))["water"].mean())


def test_wp89c_3_a_box_not_named_floating_fills(tmp_path: Path) -> None:
    write_box(tmp_path / "box.obj")
    scene = compiled(document({"a": mesh_box(floating=False)}), tmp_path)
    assert scene.dry is None
    assert floor_water(scene) == 1.0


def test_wp89c_3_a_swamped_box_fills() -> None:
    """The rim 0.1 m under the water, a post of the same group out of it: the post's outline is
    all there is, so the box fills, and nothing is said."""
    objects = slabs(-0.6, True)
    objects["post"] = objects["floor"] | {
        "geometry": {"type": "box", "size_m": [0.1, 0.1, 1.0]},
        "transform": {"translation_m": [0.3, 0.3, -0.05]},
    }
    scene = compiled(document(objects))
    assert floor_water(scene) == 1.0
    assert not any("floating" in note for note in scene.issues)


def test_wp89c_3_a_box_wholly_under_water_is_refused_as_before() -> None:
    with pytest.raises(RenderError, match="wholly under the water"):
        compiled(document(slabs(-1.0, True)))


# -- acceptance 2 and 5: meshes -----------------------------------------------------------------


def write_box(
    path: Path, *, leave_out: tuple[str, ...] = (), rim: float = 0.6, slot: bool = False
) -> None:
    """An open box of single faces, 1.2 m square at the bottom and ``2 * rim`` at the top, from
    0.2 m under its origin to 0.25 above. ``slot``: the south side starts 0.05 m under the
    origin, so it is open along the floor."""
    low, high = -0.2, 0.25
    corners = [
        (x * h, y * h, z)
        for z, h in ((low, 0.6), (high, rim))
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    faces = {
        "floor": (1, 2, 3, 4),
        "south": (1, 2, 6, 5),
        "east": (2, 3, 7, 6),
        "north": (3, 4, 8, 7),
        "west": (4, 1, 5, 8),
    }
    text = [f"v {x} {y} {z}" for x, y, z in corners]
    text += ["f " + " ".join(map(str, f)) for name, f in faces.items() if name not in leave_out]
    if slot:
        text[len(corners) : len(corners)] = [f"v {x} -0.6 -0.05" for x in (-0.6, 0.6)]
        text[text.index("f 1 2 6 5")] = "f 9 10 6 5"
    path.write_text("\n".join(text) + "\n")


def mesh_box(at: tuple[float, float, float] = (0, 0, 0), number: int = 1, **extra: Any) -> dict:
    transform = {"translation_m": list(at)}
    for key in ("rotation_deg", "scale"):
        if key in extra:
            transform[key] = extra.pop(key)
    return {
        "geometry": {"type": "mesh", "path": "box.obj"},
        "transform": transform,
        "material": "boat",
        "semantic_class": "boat",
        "instance_id": number,
        "floating": True,
    } | extra


def water_at(found: Renderer, places: list[tuple[float, float, float]]) -> list[float]:
    """The water share of the pixel of each place of the ground, seen from straight above."""
    share = layers(found)["water"]
    rows, cols = found.image_shape
    gsd = found.camera.gsd_m
    return [float(share[int(rows / 2 - y / gsd), int(cols / 2 + x / gsd)]) for x, y, _ in places]


@pytest.mark.parametrize(
    "objects",
    [
        {"a": mesh_box(rotation_deg=[0, 0, 37])},
        {"a": mesh_box(scale=[1.5, 0.8, 1.2])},
        {"a": mesh_box(rotation_deg=[7, -5, 20])},
        {"a": mesh_box((-0.3, 0, 0)), "b": mesh_box((0.3, 0.1, 0.02), 2, rotation_deg=[0, 0, 30])},
    ],
    ids=["turned", "scaled", "tilted", "overlapping"],
)
def test_wp89c_5_turned_scaled_tilted_and_overlapping_boxes(
    tmp_path: Path, objects: dict[str, Any]
) -> None:
    write_box(tmp_path / "box.obj")
    scene = compiled(document(objects), tmp_path)
    assert not any("floating" in note for note in scene.issues)
    centres = [tuple(o["transform"]["translation_m"]) for o in objects.values()]
    found = renderer(scene, size=64, gsd=0.05, spp=4)
    share = layers(found)["water"]
    assert water_at(found, centres) == [0.0] * len(centres)
    # the image agrees with the geometry: what is not water in it is what is kept dry, or wall
    assert scene.dry is not None
    x = -1.6 + 0.0125 + 0.025 * np.arange(128)
    places = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    dry = scene.dry.covers(places).mean()
    assert 1.0 - share.mean() == pytest.approx(dry, abs=0.015)


def test_wp89c_5_copies_of_a_scatter(tmp_path: Path) -> None:
    write_box(tmp_path / "box.obj")
    choice = {
        "geometry": {"type": "mesh", "path": "box.obj"},
        "material": "boat",
        "semantic_class": "boat",
        "floating": True,
    }
    scatter = {
        "boats": {
            "count": 4,
            "min_spacing_m": 2.0,
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [8, 8]},
            "choices": [choice],
        }
    }
    scene = compiled(document({}, scatter=scatter), tmp_path)
    assert scene.dry is not None
    assert len(scene.dry.hulls) == 4
    centres = [(float(h.anchor[0]), float(h.anchor[1]), 0.0) for h in scene.dry.hulls]
    assert water_at(renderer(scene, size=100, gsd=0.1, spp=4), centres) == [0.0] * 4


@pytest.mark.parametrize(
    ("leave_out", "at_z", "said", "share"),
    [
        (("east",), 0.0, "does not close round", 1.0),
        (("floor",), 0.0, "open below", 1.0),
        ((), 0.5, "does not reach down", 1.0),
    ],
    ids=["hole in a side", "no bottom", "above the water"],
)
def test_wp89c_2_a_hull_that_cannot_keep_water_out_says_so(
    tmp_path: Path, leave_out: tuple[str, ...], at_z: float, said: str, share: float
) -> None:
    write_box(tmp_path / "box.obj", leave_out=leave_out)
    scene = compiled(document({"skiff": mesh_box((0, 0, at_z))}), tmp_path)
    (note,) = [n for n in scene.issues if n.startswith("floating:")]
    assert "'skiff'" in note
    assert said in note
    found = renderer(scene, size=16, spp=4)
    # where the box stands above the water its floor hides the water; elsewhere water shows
    assert water_at(found, [(0.0, 0.0, 0.0)]) == ([0.0] if at_z else [share])


@pytest.mark.external
def test_wp89c_2_the_inflatable_of_the_library_has_no_water_inside(tmp_path: Path) -> None:
    if not _LIBRARY:
        pytest.skip("ORSS_ASSET_LIBRARY is not set")
    model = Path(_LIBRARY) / "ships" / "boat_inflatable" / "third_party" / "l1.glb"
    (tmp_path / "dinghy.glb").write_bytes(model.read_bytes())
    boat = {
        "geometry": {"type": "mesh", "path": "dinghy.glb"},
        "slots": {"tubes": "boat", "boards": "boat", "rope": "boat"},
        "semantic_class": "boat",
        "instance_id": 1,
    }
    shares = {}
    for floating in (False, True):
        scene = compiled(document({"dinghy": boat | {"floating": floating}}), tmp_path)
        assert not any("floating:" in note for note in scene.issues)
        out = layers(renderer(scene, size=80, gsd=0.05, spp=4))
        u, v = np.meshgrid(np.arange(80), np.arange(80))
        x, y = -2 + 0.05 * (u + 0.5), 2 - 0.05 * (v + 0.5)
        # the middle of the boat, between the tubes, the transom and the bow
        middle = (x > -0.9) & (x < 0.8) & (np.abs(y) < 0.3)
        shares[floating] = out["water"][middle].mean()
    assert shares[False] > 0.5  # without it the floor between the seats is under water
    assert shares[True] == 0.0


# -- acceptance 4: nothing changes without floating things --------------------------------------


def test_wp89c_4_floating_without_water_changes_no_bit() -> None:
    a = layers(renderer(compiled(document(slabs(0.0, True), water=False)), view=25.0, spp=4))
    b = layers(renderer(compiled(document(slabs(0.0, False), water=False)), view=25.0, spp=4))
    assert a["light"].tobytes() == b["light"].tobytes()
    assert a["instance"].tobytes() == b["instance"].tobytes()


def test_wp89c_4_water_without_floating_things_has_no_hulls(tmp_path: Path) -> None:
    write_box(tmp_path / "box.obj")
    scene = compiled(document({"a": mesh_box(floating=False)}), tmp_path)
    assert scene.dry is None


# -- the review's cases ------------------------------------------------------------------------


def test_wp89c_5_a_thousand_copies(tmp_path: Path) -> None:
    """One tree and one outline serve every copy, whatever its heading."""
    write_box(tmp_path / "box.obj")
    choice = {
        "geometry": {"type": "mesh", "path": "box.obj"},
        "material": "boat",
        "semantic_class": "boat",
        "floating": True,
    }
    region = {"type": "rectangle", "center_m": [0, 0], "size_m": [100, 100]}
    scatter = {
        "boats": {"count": 1000, "min_spacing_m": 2.0, "region": region, "choices": [choice]}
    }
    scene = compiled(document({}, scatter=scatter), tmp_path)
    assert scene.dry is not None
    assert len(scene.dry.hulls) == 1000
    assert len({hull.shape for hull in scene.dry.hulls}) == 1
    assert scene.dry.triangles == 10
    anchors = np.stack([hull.anchor for hull in scene.dry.hulls])
    assert scene.dry.covers(anchors).all()
    assert not scene.dry.covers(anchors + 200.0).any()


def test_wp89c_1_the_trees_of_the_hulls_are_in_the_memory_estimate(tmp_path: Path) -> None:
    write_box(tmp_path / "box.obj")
    peaks = []
    for floating in (False, True):
        scene = compiled(document({"a": mesh_box(floating=floating)}), tmp_path)
        camera = Camera(8, 8, 0.1, projection="orthographic")
        peaks.append(estimate_render(scene, camera, settings(), 1, 4).peak_bytes)
    assert peaks[1] - peaks[0] == 10 * 700


def test_wp89c_3_what_lies_in_a_boat_is_not_refused(tmp_path: Path) -> None:
    """A thing wholly under the water level but in the dry inside is seen, and stays."""
    write_box(tmp_path / "box.obj")
    weight = {
        "geometry": {"type": "box", "size_m": [0.2, 0.2, 0.1]},
        "transform": {"translation_m": [0, 0, -0.14]},
        "material": "boat",
        "semantic_class": "boat",
        "instance_id": 2,
    }
    scene = compiled(document({"a": mesh_box(), "weight": weight}), tmp_path)
    out = layers(renderer(scene, size=4, gsd=0.04, spp=4))
    assert (out["instance"] == 2).all()
    assert (out["water"] == 0).all()
    outside = weight | {"transform": {"translation_m": [3, 0, -0.14]}}
    with pytest.raises(RenderError, match="wholly under the water"):
        compiled(document({"a": mesh_box(), "weight": outside}), tmp_path)


def test_wp89c_1_one_floating_part_counts_for_the_whole_group() -> None:
    objects = slabs(-0.25, True)
    del objects["floor"]["floating"]
    scene = compiled(document(objects))
    assert floor_water(scene) == 0.0


def test_wp89c_1_a_boat_partly_on_land_keeps_the_ground() -> None:
    """The water's outline covers x > 0 only: west of it the ground still hides the floor."""
    east = [[0, -5], [5, -5], [5, 5], [0, 5]]
    doc = document(slabs(-0.25, True))
    doc["water"]["outline"] = {"areas": [{"outer_m": east}]}
    out = layers(renderer(compiled(doc), spp=4))
    assert (out["instance"][5:11, 3:7] == 0).all()
    assert (out["instance"][5:11, 9:13] == 1).all()
    assert (out["water"][5:11, 9:13] == 0).all()


def ring_of_pontoons() -> dict[str, Any]:
    """Four sides and no floor, from 0.3 m under the water to 0.2 above."""
    return slabs(-0.3, True, floor=False)


def test_wp89c_3_the_pool_of_a_ring_shows_water_over_what_lies_below() -> None:
    """Seen off nadir, the pool's far wall lies under the water along the same rays: the water
    stays over it."""
    scene = compiled(document(ring_of_pontoons()))
    out = layers(renderer(scene, size=4, gsd=0.02, view=30.0, target=(-0.52, 0.0), spp=8))
    assert (out["water"] == 1).all()


def test_wp89c_1_no_light_from_below_the_level_beside_the_hull(tmp_path: Path) -> None:
    """A box open along the floor of its south side: the floor just inside sees the sun only
    through the slot, and from there through water, so it is as dark as behind a whole side."""
    seeds = np.random.SeedSequence(8950).generate_state(16)
    dark = {"materials": {"ground": {"reflectance": 0.1}, "boat": {"reflectance": 0.05}}}
    means = []
    for slot, chosen in ((True, seeds[:8]), (False, seeds[8:])):
        folder = tmp_path / str(slot)
        folder.mkdir()
        write_box(folder / "box.obj", slot=slot)
        scene = compiled(document({"a": mesh_box()}, **dark), folder)
        found = []
        for seed in chosen:
            r = renderer(scene, int(seed), size=2, gsd=0.02, target=(0.0, -0.56), spp=64)
            out = layers(r)
            assert (out["instance"] == 1).all()
            found.append(out["light"].mean(axis=(0, 1)))
        means.append(mean_and_error(found))
    (open_side, open_error), (whole, whole_error) = means
    assert (np.abs(open_side - whole) < 5 * np.hypot(open_error, whole_error)).all()
    assert open_side == pytest.approx(whole, rel=0.05, abs=0)


def test_wp89c_3_a_leak_shows_water(tmp_path: Path) -> None:
    """Looking south at the slot from inside: the ray leaves the box under water, meets nothing
    and so shows water, not a hole in the picture."""
    write_box(tmp_path / "box.obj", slot=True)
    scene = compiled(document({"a": mesh_box()}), tmp_path)
    r = Renderer(
        scene,
        Camera(
            4,
            4,
            0.01,
            view_zenith_deg=30.0,
            view_azimuth_deg=0.0,
            target_m=(0.0, -0.53, 0.0),
            projection="orthographic",
        ),
        *SUN,
        settings=settings(samples_per_pixel=8, seed=0),
    )
    out = layers(r)
    assert (out["water"] == 1).all()
    assert (out["light"] > 0).all()


def test_wp89c_1_a_hull_far_from_the_scenes_origin(tmp_path: Path) -> None:
    """The same box 500 m east and 300 north, seen there: dry, and lit as at the origin."""
    write_box(tmp_path / "box.obj")
    seeds = np.random.SeedSequence(8960).generate_state(16)
    means = []
    for at, chosen in (((500.0, 300.0), seeds[:8]), ((0.0, 0.0), seeds[8:])):
        scene = compiled(document({"a": mesh_box((*at, 0.0))}), tmp_path)
        found = []
        for seed in chosen:
            out = layers(renderer(scene, int(seed), size=4, target=at, view=20.0, spp=32))
            assert (out["instance"] == 1).all()
            assert (out["water"] == 0).all()
            found.append(out["light"].mean(axis=(0, 1)))
        means.append(mean_and_error(found))
    (far, far_error), (near, near_error) = means
    assert (np.abs(far - near) < 5 * np.hypot(far_error, near_error)).all()
    assert far == pytest.approx(near, rel=0.02, abs=0)


# -- the waterline outline ----------------------------------------------------------------------


def path(*points: tuple[float, float]) -> list[list[tuple[float, float]]]:
    return [[a, b] for a, b in pairwise(points)]


def square(x0: float, y0: float, x1: float, y1: float) -> list:
    return path((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))


def area(ring: np.ndarray) -> float:
    """By the shoelace rule."""
    x, y = ring[:, 0], ring[:, 1]
    return abs(float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))) / 2


@pytest.mark.parametrize(
    ("segments", "areas"),
    [
        (square(0, 0, 1, 1), [1.0]),
        # two concentric loops: two sets, the inner one inside the outer
        (square(0, 0, 3, 3) + square(1, 1, 2, 2), [1.0, 9.0]),
        # two squares that overlap: one outline, their union
        (square(0, 0, 2, 2) + square(1, 1, 3, 3), [7.0]),
        # two arms and two cross pieces that reach past them: the inside is enclosed
        (
            square(0, 0, 4, 1) + square(0, 3, 4, 4) + path((1, 0.5), (1, 3.5))
            + path((3, 0.5), (3, 3.5)),
            [12.0],
        ),
        # a loose end outwards adds nothing
        (square(0, 0, 1, 1) + path((1, 0.5), (2, 0.5)), [1.0]),
        # open lines enclose nothing
        (path((0, 0), (1, 0), (1, 1)), []),
    ],
    ids=["square", "nested", "overlapping", "arms", "spur", "open"],
)  # fmt: skip
def test_wp89c_waterline_outlines(segments: list, areas: list[float]) -> None:
    rings = waterline_outlines(np.array(segments, np.float64).reshape(-1, 2, 2))
    assert sorted(area(r) for r in rings) == pytest.approx(areas)
