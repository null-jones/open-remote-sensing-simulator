"""WP-1.13c part 2: the renderer draws layered surfaces."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, renders, settings, small_camera, z_of_means

from orss.errors import SpecValidationError
from orss.render.materials import Curve, constant_curve
from orss.render.renderer import Renderer
from orss.render.scene import RenderScene, compile_scene
from orss.scene.spec.models import SceneSpec

#: these tests are about the Python tracer
pytestmark = pytest.mark.usefixtures("python_tracer")

SUN = (40.0, 150.0)
R1, R2 = 0.15, 0.75


def document(ground: Any, wall: str | None = None, **materials: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40, "solar_azimuth_deg": 150},
        "ground": {"material": "floor", "semantic_class": "road"},
        "materials": {
            "low": {"reflectance": R1},
            "high": {"reflectance": R2},
            "floor": ground,
            **materials,
        },
    }
    if wall is not None:  # a wall along the north edge of the view, lit from the south
        doc["objects"] = {
            "wall": {
                "geometry": {"type": "box", "size_m": [12, 0.2, 4]},
                "transform": {"translation_m": [0, 2.2, 2]},
                "material": wall,
                "semantic_class": "building",
                "instance_id": 1,
            }
        }
    return doc


def layered(*layers: dict[str, Any], base: str = "low") -> dict[str, Any]:
    return {"type": "layered", "base": {"material": base}, "layers": list(layers)}


def uniform_mix(share: float) -> dict[str, Any]:
    """``share`` of ``high`` everywhere: a blend with sharpness 0 has the shares at every point."""
    return {
        "type": "layered",
        "base": {
            "blend": [
                {"material": "low", "share": 1 - share},
                {"material": "high", "share": share},
            ],
            "sharpness": 0,
        },
    }


def layered_of(first: str, second: str, share: float) -> dict[str, Any]:
    """``share`` of ``second`` everywhere, as a layered surface of two named materials."""
    return {
        "type": "layered",
        "base": {
            "blend": [
                {"material": first, "share": 1 - share},
                {"material": second, "share": share},
            ],
            "sharpness": 0,
        },
    }


NOISE = {"type": "noise", "material": "high", "coverage": 0.4, "scales_m": [1.5, 0.3]}


def compiled(doc: dict[str, Any], **kwargs: Any) -> RenderScene:
    return compile_scene(SceneSpec.model_validate(doc), **kwargs)


def renderer(scene: RenderScene, seed: int = 0, **kw: Any) -> Renderer:
    camera = kw.pop("camera", small_camera(gsd=0.5))
    return Renderer(scene, camera, *SUN, settings=settings(seed=seed, **kw))


def truth_of(found: Renderer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(K_dir, K_sky, abundance) of one render."""
    rows, cols = found.image_shape
    k_dir = np.zeros((rows, cols, len(WL)))
    k_sky = np.zeros((len(found.sky_bases), rows, cols, len(WL)))
    abundance = np.zeros((rows, cols, len(found.labels.materials)))
    for tile in found.tiles():
        block = tile.transfer(WL)
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        k_dir[r : r + h, c : c + w] = block.k_dir
        k_sky[:, r : r + h, c : c + w] = block.k_sky
        abundance[r : r + h, c : c + w] = tile.truth.material_abundance
    return k_dir, k_sky, abundance


def seeds(count: int, entropy: int) -> list[int]:
    return [int(s) for s in np.random.SeedSequence(entropy).generate_state(count)]


def spectrum(first: float, last: float) -> dict[str, Any]:
    return {
        "type": "tabulated",
        "wavelength_nm": [400, 600, 900],
        "values": [first, (first + last) / 2, last],
    }


@pytest.mark.parametrize(
    "spectra",
    [(R1, R2), (spectrum(0.05, 0.4), spectrum(0.85, 0.5))],
    ids=["grey", "coloured"],
)
def test_flat_layered_pixels_are_the_abundance_mixture_of_their_materials(
    spectra: tuple[Any, Any],
) -> None:
    """Flat ground, so each plain material renders exactly; a layered pixel must equal its
    abundances times those, up to the noise of the picks (|z| < 5 over 24 renders)."""
    own = {
        name: {"reflectance": value} for name, value in zip(("low", "high"), spectra, strict=True)
    }
    plain = {name: truth_of(renderer(compiled(document(own[name])))) for name in own}
    scene = compiled(document(layered(NOISE), **own))
    low, high = scene.labels.materials.index("low"), scene.labels.materials.index("high")
    d_dir, d_sky, mixed = [], [], []
    for seed in seeds(24, 1301):
        k_dir, k_sky, abundance = truth_of(renderer(scene, seed))
        a1, a2 = abundance[..., low : low + 1], abundance[..., high : high + 1]
        d_dir.append(k_dir - (a1 * plain["low"][0] + a2 * plain["high"][0]))
        d_sky.append(k_sky[0] - (a1 * plain["low"][1][0] + a2 * plain["high"][1][0]))
        mixed.append(a2)
    assert 0.2 < np.mean(mixed) < 0.6  # both materials are there
    for differences in (np.stack(d_dir), np.stack(d_sky)):
        error = differences.std(0, ddof=1) / np.sqrt(len(differences))
        # The camera hit records both materials, so little or no noise is left: the floor
        # on the error is float32 rounding, which is not a random quantity.
        z = differences.mean(0) / np.maximum(error, 1e-6)
        assert np.abs(z).max() < 5
        # and over the whole image, where only rounding is left
        assert np.abs(differences.mean(axis=(0, 1, 2))).max() < 1e-5


def test_later_bounces_see_the_layers() -> None:
    """With a wall beside a uniformly mixed ground, every pixel (wall included) must equal the
    plain scene whose ground has the mixed reflectance: the pick at each vertex is independent,
    so the expectation of the product is the product of the mixtures."""
    share = 0.4
    mixed = R1 * (1 - share) + R2 * share
    wall = {"wall_grey": {"reflectance": 0.8}}
    camera = small_camera(8, 8, 0.6, view_zenith_deg=40.0, view_azimuth_deg=180.0)

    def make(ground: Any, shift: int) -> Any:
        scene = compiled(document(ground, "wall_grey", **wall))
        return lambda seed: renderer(scene, seed + shift, camera=camera, samples_per_pixel=64)

    a_dir, a_sky = renders(make(uniform_mix(share), 0), 16, 1302)
    b_dir, b_sky = renders(make({"reflectance": mixed}, 7), 16, 1303)
    assert np.abs(z_of_means(a_dir, b_dir)).max() < 5
    assert np.abs(z_of_means(a_sky, b_sky)).max() < 5
    assert a_sky.mean() == pytest.approx(b_sky.mean(), rel=0.01, abs=0)
    # The wall pixels do depend on the ground: the test would see a wrong mixture.
    dark_sky = renders(make({"reflectance": R1}, 3), 8, 1304)[1]
    wall_pixels = truth_of(renderer(compiled(document(uniform_mix(share), "wall_grey", **wall)),
                                    camera=camera))[2]  # fmt: skip
    on_wall = wall_pixels.max(axis=-1) > 0
    assert on_wall.any()
    assert b_sky.mean() > 1.2 * dark_sky.mean()
    # Every path picks for itself, so each render is near the mixture: about 0.01 of the
    # effect from it (root mean square), against 0.07 when the paths of a batch share one number.
    each = a_sky[:, :, on_wall].mean(axis=(1, 2, 3))
    mixed_wall = b_sky[:, :, on_wall].mean()
    effect = mixed_wall - dark_sky[:, :, on_wall].mean()
    assert np.sqrt(np.mean((each - mixed_wall) ** 2)) < 0.03 * effect


def test_one_material_layered_equals_the_plain_material() -> None:
    wall = {"wall_grey": {"reflectance": 0.8}}
    camera = small_camera(8, 8, 0.6, view_zenith_deg=40.0, view_azimuth_deg=180.0)

    def make(ground: Any, shift: int) -> Any:
        scene = compiled(document(ground, "wall_grey", **wall))
        return lambda seed: renderer(scene, seed + shift, camera=camera, samples_per_pixel=64)

    a = renders(make({"type": "layered", "base": {"material": "high"}}, 0), 12, 1305)
    b = renders(make({"reflectance": R2}, 11), 12, 1306)
    for first, second in zip(a, b, strict=True):
        assert np.abs(z_of_means(first, second)).max() < 5


@pytest.mark.parametrize(("x", "y"), [(0.0, 0.0), (41.0, -27.0)], ids=["origin", "elsewhere"])
def test_abundances_sum_to_one_and_are_the_fractions_averaged_over_the_pixel(
    x: float, y: float
) -> None:
    stripe = {
        "type": "markings",
        "material": "paint",
        "strokes": [
            {
                "type": "segment",
                "start_m": [x - 3, y + 0.3],
                "end_m": [x + 3, y + 0.3],
                "width_m": 0.4,
            }
        ],
    }
    scene = compiled(document(layered(NOISE, stripe), paint={"reflectance": 0.5}))
    camera = small_camera(gsd=0.5, target_m=(x, y, 0.0))
    found = renderer(scene, camera=camera, samples_per_pixel=256)
    abundance = truth_of(found)[2]
    assert np.abs(abundance.sum(-1) - 1).max() < 1e-6
    assert scene.layered is not None
    rows, cols = found.image_shape
    n = 40
    u, v = np.meshgrid((np.arange(cols * n) + 0.5) / n, (np.arange(rows * n) + 0.5) / n)
    origin, direction = found.camera.rays(u.ravel(), v.ravel(), np.zeros(3))
    xy = (origin - origin[:, 2:] / direction[:, 2:] * direction)[:, :2]
    ((at, table_rows, fractions, _, _),) = scene.layered.fractions(
        np.full(len(xy), scene.ground_material), xy
    )
    dense = np.zeros((len(xy), len(scene.labels.materials)))
    for row, fraction in zip(table_rows, fractions, strict=True):
        dense[at, scene.material_name[row]] += fraction
    expected = dense.reshape(rows, n, cols, n, -1).mean(axis=(1, 3))
    # 256 stratified samples of a pixel: 0.03 is above six standard errors of such a mean
    assert np.abs(abundance - expected).max() < 0.03
    paint = scene.labels.materials.index("paint")
    assert abundance[..., paint].max() > 0.6


def test_reflectance_one_conserves_energy() -> None:
    white = {"low": {"reflectance": 1.0}, "high": {"reflectance": 1.0}}
    doc = document(layered(NOISE))
    doc["materials"].update(white)
    k_dir, k_sky, _ = truth_of(renderer(compiled(doc)))
    assert k_sky[0] == pytest.approx(np.ones_like(k_sky[0]), abs=1e-6)
    assert k_dir == pytest.approx(
        np.full(k_dir.shape, np.cos(np.radians(SUN[0])) / np.pi), rel=1e-6, abs=0
    )


def test_results_do_not_depend_on_threads_and_only_the_noise_on_tiles_and_batches() -> None:
    scene = compiled(document(layered(NOISE), "high"))
    camera = small_camera(16, 16, 0.25)

    def run(seed: int = 5, **kw: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return truth_of(renderer(scene, seed, camera=camera, tile_size=8, **kw))

    one = run(workers=1)
    four = run(workers=4)
    for a, b in zip(one, four, strict=True):
        assert np.array_equal(a, b)

    def means(**kw: Any) -> np.ndarray:
        out = []
        for seed in seeds(12, 1307 + len(kw) + sum(kw.values())):
            found = renderer(scene, seed, camera=camera, **{"tile_size": 8, **kw})
            k_dir, _, abundance = truth_of(found)
            out.append([k_dir.mean(), *abundance.mean(axis=(0, 1))])
        return np.array(out)

    reference = means()
    for other in (means(tile_size=16), means(samples_per_batch=3)):
        assert np.abs(z_of_means(reference, other)).max() < 5


def test_hits_far_outside_the_area_and_on_edges_are_defined() -> None:
    stripe = {
        "type": "markings",
        "material": "high",
        "strokes": [{"type": "segment", "start_m": [0, 0], "end_m": [1, 0], "width_m": 0.2}],
    }
    doc = document(layered(stripe, NOISE))
    doc["materials"]["floor"]["area"] = {"type": "rectangle", "size_m": [4, 4]}
    scene = compiled(doc)
    assert scene.layered is not None
    xy = np.array([[0.5, 0.1], [0.0, 0.0], [1e6, -1e6], [3e12, 0.0], [-1e30, 1e30]])
    ((_, _, fractions, _, _),) = scene.layered.fractions(np.full(5, scene.ground_material), xy)
    assert np.isfinite(fractions).all()
    assert fractions.sum(axis=0) == pytest.approx(np.ones(5), abs=1e-12)
    # A ray that grazes the horizon meets the ground beyond any drawing and still renders.
    low = small_camera(8, 8, 2.0, altitude_m=100.0, view_zenith_deg=80.0)
    k_dir, k_sky, abundance = truth_of(renderer(scene, camera=low))
    seen = abundance.sum(-1) > 0
    assert np.isfinite(k_sky[0][seen]).all()
    assert seen.any()
    assert np.isfinite(k_dir[seen]).all()


def test_dirt_and_drawn_materials_are_in_the_labels_and_abundances() -> None:
    doc = document({"reflectance": 0.1}, "high", grit={"reflectance": 0.3})
    doc["objects"]["wall"]["dirt"] = {"material": "grit", "amount": 0.25}
    doc["objects"]["wall"]["geometry"]["size_m"] = [4, 4, 1]
    doc["objects"]["wall"]["transform"]["translation_m"] = [0, 0, 0.5]
    scene = compiled(doc)
    found = renderer(scene, camera=small_camera(16, 16, 0.5))
    abundance = truth_of(found)[2]
    names = scene.labels.materials
    top = abundance[..., names.index("grit")]
    assert top.max() == pytest.approx(0.25, abs=1e-6)
    assert abundance[..., names.index("high")].max() == pytest.approx(0.75, abs=1e-6)


class _Bright:
    """A resolver whose every class is very bright."""

    def spectrum(self, spectrum_id: str) -> Curve:
        return constant_curve(0.9)

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        return Curve(f"bright:{class_id}", WL, np.array([0.5, 0.95, 0.9]))


@pytest.mark.parametrize("inline", [False, True], ids=["material", "inline_class"])
def test_brightness_over_one_names_the_material_and_the_layer(inline: bool) -> None:
    what: dict[str, Any] = {"class": "soil.dry.sand"} if inline else {"material": "sand"}
    layer = {"type": "noise", "coverage": 0.2, "brightness": {"cv": 0.2}, **what}
    doc = document(layered(layer))
    if not inline:
        doc["materials"]["sand"] = {"reflectance": {"type": "class", "class": "soil.dry.sand"}}
    with pytest.raises(SpecValidationError) as caught:
        compiled(doc, resolver=_Bright())
    (issue,) = caught.value.issues
    assert issue.path == "/materials/floor/layers/0/brightness/cv"
    label = "class:soil.dry.sand" if inline else "sand"
    assert f"material {label!r} in layer 0 of surface 'floor'" in issue.message
    assert "cannot exceed 1" in issue.message


def test_too_many_material_labels_are_refused() -> None:
    doc = document(layered(NOISE))
    doc["objects"] = {}
    for i in range(130):
        doc["materials"][f"m{i:03d}"] = {"reflectance": 0.1 + i / 1000}
        doc["objects"][f"o{i:03d}"] = {
            "geometry": {"type": "box", "size_m": [1, 1, 1]},
            "transform": {"translation_m": [3 * i, 50, 0.5]},
            "material": f"m{i:03d}",
            "semantic_class": "thing",
            "instance_id": i + 1,
        }
    with pytest.raises(Exception, match="at most 128"):
        compiled(doc)
    del doc["materials"]["floor"]["layers"]
    doc["materials"]["floor"] = {"reflectance": 0.2}
    assert compiled(doc).layered is None  # plain scenes keep their old limit


class _Leaves:
    """A resolver whose leaf spectrum has a transmittance."""

    def spectrum(self, spectrum_id: str) -> Curve:
        return constant_curve(0.4)

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        return constant_curve(0.4)

    def transmittance(self, reflectance: Curve) -> Curve | None:
        return constant_curve(0.3)


def test_leaves_stay_leaves_beside_layers_and_dirty_ones_are_reported() -> None:
    leaf = {"reflectance": {"type": "class", "class": "vegetation.leaf.oak"}}
    doc = document(layered(NOISE), "leaf", leaf=leaf)
    doc["objects"]["wall"]["geometry"] = {"type": "plane", "size_m": [2, 2]}
    clean = compiled(doc, resolver=_Leaves())
    assert any(c.key == "constant:0.3" for c in clean.materials.curves)
    assert clean.issues == ()
    doc["objects"]["wall"]["dirt"] = {"material": "low", "amount": 0.1}
    dirty = compiled(doc, resolver=_Leaves())
    assert not any(c.key == "constant:0.3" for c in dirty.materials.curves)
    assert "drawn opaque" in dirty.issues[0]


def test_members_of_a_group_keep_their_own_layers_and_dirt() -> None:
    """Three boxes of one group (one instance): one plain, one dirty, one layered."""
    doc = document(
        {"reflectance": 0.1},
        deck=uniform_mix(0.5),
        grit={"reflectance": 0.3},
    )
    doc["objects"] = {
        name: {
            "geometry": {"type": "box", "size_m": [1, 2, 0.5]},
            "transform": {"translation_m": [x, 0, 0.25]},
            "material": material,
            "semantic_class": "vehicle",
            "instance_id": 7,
            "group": "truck",
        }
        for name, x, material in (("plain", -1.2, "high"), ("dirty", 0.0, "high"),
                                  ("worn", 1.2, "deck"))
    }  # fmt: skip
    doc["objects"]["dirty"]["dirt"] = {"material": "grit", "amount": 0.25}
    scene = compiled(doc)
    found = renderer(scene, camera=small_camera(8, 36, 0.1), samples_per_pixel=16)
    abundance = truth_of(found)[2]
    names = scene.labels.materials
    low, high, grit = (abundance[4, :, names.index(n)] for n in ("low", "high", "grit"))
    columns = {"plain": 6, "dirty": 18, "worn": 30}
    expected = {"plain": (0.0, 1.0, 0.0), "dirty": (0.0, 0.75, 0.25), "worn": (0.5, 0.5, 0.0)}
    for name, column in columns.items():
        got = (low[column], high[column], grit[column])
        assert got == pytest.approx(expected[name], abs=1e-6), name


def test_dirt_on_a_plain_material_is_mixed_not_picked() -> None:
    """The same amount of dirt all over an opaque diffuse object is one mixed reflectance:
    the same image as a clean object of that reflectance (so no noise of choosing), the same
    mean as choosing paint or dirt for each path (|z| < 5), and the same abundances."""
    share = 0.3
    mixed = R1 * (1 - share) + R2 * share
    camera = small_camera(8, 8, 0.6, view_zenith_deg=40.0, view_azimuth_deg=180.0)
    grit = {"grit": {"reflectance": R2}, "body": {"reflectance": R1}}

    def wall(material: str, dirt: float = 0.0, **extra: Any) -> RenderScene:
        doc = document({"reflectance": 0.5}, material, **grit, **extra)
        if dirt:
            doc["objects"]["wall"]["dirt"] = {"material": "grit", "amount": dirt}
        return compiled(doc)

    def make(scene: RenderScene, shift: int = 0) -> Any:
        return lambda seed: renderer(scene, seed + shift, camera=camera, samples_per_pixel=64)

    dirty, clean = wall("body", share), wall("grey", grey={"reflectance": mixed})
    dirty_dir, dirty_sky, dirty_share = truth_of(make(dirty)(5))
    clean_dir, clean_sky, _ = truth_of(make(clean)(5))
    assert dirty_dir == pytest.approx(clean_dir, rel=1e-5, abs=1e-9)
    assert dirty_sky == pytest.approx(clean_sky, rel=1e-5, abs=1e-9)

    # the stochastic version of the same wall: a layered surface, which picks for each path
    picked = wall("speckle", speckle=layered_of("body", "grit", share))
    a_dir, a_sky = renders(make(dirty), 16, 1310)
    b_dir, b_sky = renders(make(picked, 7), 16, 1311)
    assert np.abs(z_of_means(a_dir, b_dir)).max() < 5
    assert np.abs(z_of_means(a_sky, b_sky)).max() < 5
    # choosing is what made it noisy
    wall_noise = lambda runs: runs.std(0, ddof=1).max()  # noqa: E731
    assert wall_noise(b_dir) > 2 * wall_noise(a_dir)

    _, _, picked_share = truth_of(make(picked)(5))
    for name, expected in (("body", 1 - share), ("grit", share)):
        found = dirty_share[..., dirty.labels.materials.index(name)]
        other = picked_share[..., picked.labels.materials.index(name)]
        assert found == pytest.approx(other, abs=1e-6)
        assert found.max() == pytest.approx(expected, rel=1e-6, abs=0)


def _ramp(*names: str) -> dict[str, Any]:
    return {
        "type": "layered",
        "base": {
            "type": "ramp",
            "scales_m": [1.5, 0.3],
            "stops": [
                {"material": name, "share": share, "semantic_class": label}
                for name, share, label in zip(
                    names, (0.5, 0.3, 0.2), ("vegetation", "vegetation", "soil"), strict=True
                )
            ],
        },
    }


@pytest.mark.parametrize(
    "spectra",
    [(R1, 0.3, R2), (spectrum(0.05, 0.4), spectrum(0.3, 0.1), spectrum(0.85, 0.5))],
    ids=["grey", "coloured"],
)
def test_a_ramp_pixel_is_the_abundance_mixture_of_its_stops_and_the_labels_follow(
    spectra: tuple[Any, Any, Any],
) -> None:
    """WP-1.13p-1: flat ground, so each plain material renders exactly; a ramp pixel must equal
    its abundances times those (|z| < 5 over 24 renders), and each label class the abundances of
    the stops that carry it."""
    values = dict(zip(("low", "mid", "high"), spectra, strict=True))
    own = {name: {"reflectance": value} for name, value in values.items()}
    plain = {name: truth_of(renderer(compiled(document(own[name])))) for name in own}
    scene = compiled(document(_ramp("low", "mid", "high"), **own))
    at = [scene.labels.materials.index(name) for name in values]
    classes = scene.labels.classes
    d_dir, d_sky, shares = [], [], []
    for seed in seeds(24, 1302):
        found = renderer(scene, seed)
        k_dir, k_sky, abundance = truth_of(found)
        parts = [abundance[..., i : i + 1] for i in at]
        d_dir.append(k_dir - sum(a * plain[n][0] for a, n in zip(parts, values, strict=True)))
        d_sky.append(k_sky[0] - sum(a * plain[n][1][0] for a, n in zip(parts, values, strict=True)))
        shares.append([a.mean() for a in parts])
    assert np.mean(shares, axis=0).min() > 0.05  # all three are there
    for differences in (np.stack(d_dir), np.stack(d_sky)):
        error = differences.std(0, ddof=1) / np.sqrt(len(differences))
        z = differences.mean(0) / np.maximum(error, 1e-6)
        assert np.abs(z).max() < 5
        assert np.abs(differences.mean(axis=(0, 1, 2))).max() < 1e-5

    ((tile),) = tuple(renderer(scene, camera=small_camera(8, 8, 0.5)).tiles())
    of_material, of_class = tile.truth.material_abundance, tile.truth.class_abundance
    soil = of_class[..., classes.index("soil")]
    green = of_class[..., classes.index("vegetation")]
    low, mid, high = (of_material[..., i] for i in at)  # the soil stop is "high"
    assert soil == pytest.approx(high, abs=1e-6)
    assert green == pytest.approx(low + mid, abs=1e-6)


def test_a_layer_with_its_own_class_takes_that_share_of_the_class_truth() -> None:
    """Paint of class ``road_marking`` over half of each pixel row, the same paint without a
    class beside it: class abundances are the layer's coverage, sum to 1, and follow the layer
    even where the material is the same as the base's."""
    half = {
        "type": "noise",
        "material": "low",  # the base's own material: only the class differs
        "coverage": 1.0,
        "masks": [{"type": "inside_polygon", "polygon_m": [[-9, -9], [0, -9], [0, 9], [-9, 9]]}],
        "semantic_class": "road_marking",
    }
    scene = compiled(document(layered(half)))
    found = renderer(scene, camera=small_camera(8, 8, 0.5))
    classes = found.labels.classes
    assert sorted(classes) == ["road", "road_marking"]
    ((tile),) = tuple(found.tiles())
    share = tile.truth.class_abundance
    marked, road = classes.index("road_marking"), classes.index("road")
    assert share.sum(axis=-1) == pytest.approx(np.ones((8, 8)), abs=1e-6)
    assert share[..., marked] + share[..., road] == pytest.approx(share.sum(axis=-1), abs=1e-6)
    west, east = share[:, :4, marked], share[:, 4:, marked]
    assert west == pytest.approx(np.ones_like(west), abs=1e-6)
    assert east == pytest.approx(np.zeros_like(east), abs=1e-6)
    assert (tile.truth.class_id[:, :4] == marked).all()
    assert (tile.truth.class_id[:, 4:] == road).all()
    # one material, so the material truth does not split
    low = found.labels.materials.index("low")
    assert tile.truth.material_abundance[..., low] == pytest.approx(np.ones((8, 8)), abs=1e-6)


class _NoLeaves:
    """A resolver that knows no leaf transmittance."""

    def transmittance(self, reflectance: Curve) -> None:
        return None


@pytest.mark.parametrize("order", [("clean", "dirty"), ("dirty", "clean")])
def test_one_paint_used_clean_and_dirty_compiles_in_either_order(order: tuple[str, str]) -> None:
    doc = document({"reflectance": R1}, grit={"reflectance": 0.3})
    doc["objects"] = {}
    for number, name in enumerate(order, 1):
        doc["objects"][name] = _box(number, "high")
    doc["objects"]["dirty"]["dirt"] = {"material": "grit", "amount": 0.2}
    assert compiled(doc).layered is not None


@pytest.mark.parametrize("shape", ["ground_and_dirty_box", "layered_plane", "layered_mesh"])
def test_a_material_used_plain_and_in_a_surface_compiles(shape: str, tmp_path: Path) -> None:
    doc = document({"reflectance": R1}, grit={"reflectance": 0.3}, deck=layered(NOISE))
    doc["ground"]["material"] = "low"
    if shape == "ground_and_dirty_box":
        doc["ground"]["material"] = "high"
        doc["objects"] = {"b": _box(1, "high", dirt={"material": "grit", "amount": 0.2})}
    else:
        geometry: dict[str, Any] = {"type": "plane", "size_m": [2, 2]}
        if shape == "layered_mesh":
            (tmp_path / "t.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            geometry = {"type": "mesh", "path": "t.obj"}
        doc["objects"] = {"b": _box(1, "deck") | {"geometry": geometry}}
    scene = compile_scene(SceneSpec.model_validate(doc), assets_dir=tmp_path, resolver=_NoLeaves())
    assert scene.layered is not None


def _box(instance_id: int, material: str, **more: Any) -> dict[str, Any]:
    return {
        "geometry": {"type": "box", "size_m": [1, 1, 1]},
        "transform": {"translation_m": [2.5 * instance_id, 0, 0.5]},
        "material": material,
        "semantic_class": "vehicle",
        "instance_id": instance_id,
        **more,
    }


def test_an_areas_mask_is_drawn_with_its_labels() -> None:
    """A square of ``high`` with its own class over the middle four pixels of eight."""
    square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    layer = {
        "type": "noise",
        "material": "high",
        "coverage": 1,
        "semantic_class": "lawn",
        "masks": [{"type": "inside_areas", "areas": [{"outer_m": square}]}],
    }
    scene = compiled(document(layered(layer)))
    found = renderer(scene, camera=small_camera(8, 8, 0.5))
    share = truth_of(found)[2][..., scene.labels.materials.index("high")]
    expected = np.zeros((8, 8))
    expected[2:6, 2:6] = 1.0
    assert share == pytest.approx(expected, abs=1e-6)
