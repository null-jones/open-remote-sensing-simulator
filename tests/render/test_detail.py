"""Maps over mesh slots (``detail``): lookup, labels, reflectance and the refusals."""

import hashlib
import io
import tracemalloc
import zlib
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.detail import _grey_png
from orss.render.layered import LayeredSurfaces
from orss.render.materials import (
    Lambertian,
    MaterialTable,
    Mixture,
    Texture,
    constant_curve,
)
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import compile_scene
from orss.scene.spec import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

WL = np.array([550.0, 850.0])
SLOT, SECOND, DIRT, GROUND = (0.5, 0.3), (0.1, 0.6), (0.2, 0.2), (0.05, 0.05)
SIDE_M = 4.0


def png(values: np.ndarray, mode: str | None = None) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.asarray(values, np.uint8), mode).save(out, "PNG")
    return out.getvalue()


def quad(tmp_path, repeats: float = 1.0, uv: bool = True) -> str:
    """A flat square of 4 m seen from above: u east, v north, ``repeats`` of the map across."""
    half = SIDE_M / 2
    text = "".join(f"v {x} {y} 1\n" for x, y in [(-half, -half), (half, -half), (half, half)])
    text += f"v {-half} {half} 1\n"
    if uv:
        r = repeats
        text += f"vt 0 0\nvt {r} 0\nvt {r} {r}\nvt 0 {r}\nusemtl face\nf 1/1 2/2 3/3 4/4\n"
    else:
        text += "usemtl face\nf 1 2 3 4\n"
    (tmp_path / "quad.obj").write_text(text)
    return "quad.obj"


def spectrum(values) -> dict:
    return {
        "reflectance": {
            "type": "tabulated",
            "wavelength_nm": WL.tolist(),
            "values": list(values),
        }
    }


def scene(tmp_path, data: bytes, entry: dict, *, sha: str | None = None, **more) -> SceneSpec:
    (tmp_path / "map.png").write_bytes(data)
    obj = {
        "geometry": {"type": "mesh", "path": more.pop("path", None) or quad(tmp_path)},
        "slots": {"face": "slot"},
        "detail": {
            "face": {
                "map": {"path": "map.png", "sha256": sha or hashlib.sha256(data).hexdigest()},
                **entry,
            }
        },
        "semantic_class": "building",
        "instance_id": 1,
        **more,
    }
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 90},
            "materials": {
                "slot": spectrum(SLOT),
                "second": spectrum(SECOND),
                "grime": spectrum(DIRT),
                "soil": spectrum(GROUND),
            },
            "ground": {"material": "soil", "semantic_class": "ground"},
            "objects": {"face": obj},
        }
    )


def render(tmp_path, spec, pixels: int = 8, gsd: float = 0.5, spp: int = 64, seed: int = 1):
    built = compile_scene(spec, assets_dir=tmp_path)
    settings = RenderSettings(
        samples_per_pixel=spp, seed=seed, max_depth=2, surface_reflectance=True
    )
    renderer = Renderer(built, Camera(pixels, pixels, gsd), 30.0, 90.0, settings=settings)
    (tile,) = renderer.tiles()
    return built, tile


def abundance(built, tile) -> dict[str, np.ndarray]:
    found = tile.truth.material_abundance
    return {name: found[..., i] for i, name in enumerate(built.labels.materials)}


HALF = np.array([[0, 0, 255, 255]] * 4)  # west: the slot's material, east: the second


def test_a_mixed_slot_shows_each_material_where_the_map_says(tmp_path):
    built, tile = render(tmp_path, scene(tmp_path, png(HALF), {"mix": "second"}), gsd=0.5)
    found = abundance(built, tile)
    # columns are west to east; the map's edges are half a texel (0.5 m) wide ramps
    np.testing.assert_allclose(found["slot"][:, 1:3], 1.0, atol=1e-5)  # float32 sums
    np.testing.assert_allclose(found["second"][:, 5:7], 1.0, atol=1e-5)  # float32 sums
    np.testing.assert_allclose(found["slot"] + found["second"], 1.0, atol=1e-5)  # float32 sums
    label = tile.surface_reflectance(WL)
    np.testing.assert_allclose(
        label[:, 1:3], np.broadcast_to(SLOT, (8, 2, 2)), rtol=1e-4
    )  # float32 sums over the samples
    np.testing.assert_allclose(
        label[:, 5:7], np.broadcast_to(SECOND, (8, 2, 2)), rtol=1e-4
    )  # float32 sums over the samples
    k = tile.transfer(WL)
    sun = np.asarray(k.k_dir, np.float64)
    # Lambertian under the same sun: radiance is proportional to the reflectance
    ratio = sun[:, 5:7].mean((0, 1)) / sun[:, 1:3].mean((0, 1))
    np.testing.assert_allclose(ratio, np.divide(SECOND, SLOT), rtol=1e-3)


def test_the_maps_first_row_is_the_far_side_of_v_and_it_repeats(tmp_path):
    values = np.zeros((8, 8))
    values[:4, 4:] = 255  # image top right: u above 0.5, v above 0.5
    path = quad(tmp_path, repeats=2.0)
    built, tile = render(
        tmp_path, scene(tmp_path, png(values), {"mix": "second"}, path=path), pixels=16, gsd=0.25
    )
    found = abundance(built, tile)["second"]
    # two repeats of 2 m: in each, the north-east quarter (row 0 is north)
    where = np.zeros((16, 16))
    for row in (0, 8):
        for col in (4, 12):
            where[row : row + 4, col : col + 4] = 1
    inside = where.copy()
    # leave out the pixels on the edges of the quarters, where the look-up ramps
    near = np.zeros((16, 16), bool)
    for edge in (0, 3, 4, 7, 8, 11, 12, 15):
        near[edge, :] = near[:, edge] = True
    np.testing.assert_allclose(found[~near], inside[~near], atol=1e-5)  # float32 sums


def test_many_texels_in_one_pixel_average_by_area(tmp_path):
    """An irregular map with 256 texels in the one pixel: each render is noisy, their mean is
    the map's mean, and the noise stays below that of 64 independent positions."""
    values = np.random.default_rng(3).integers(0, 2, (16, 16)) * 255
    values[:5, :9] = 255  # not a regular pattern that could line up with the samples
    share = values.mean() / 255
    spec = scene(tmp_path, png(values), {"mix": "second"})
    found = []
    for seed in np.random.SeedSequence(5).generate_state(40):
        built, tile = render(tmp_path, spec, pixels=1, gsd=SIDE_M, seed=int(seed))
        found.append(abundance(built, tile)["second"].item())
    found = np.array(found)
    error = found.std(ddof=1) / np.sqrt(len(found))
    assert abs(found.mean() - share) < 5 * error, (found.mean(), share)
    assert found.std(ddof=1) < 0.5 / np.sqrt(64)


@pytest.mark.parametrize(("limit", "level"), [(0.2, 255), (0.3, 1)])
def test_a_brightness_map_scales_every_wavelength_alike(tmp_path, limit, level):
    spec = scene(tmp_path, png(np.full((4, 4), level)), {"brightness": limit})
    built, tile = render(tmp_path, spec)
    factor = 1 + limit * (level - 128) / 127
    label = tile.surface_reflectance(WL)[2:6, 2:6]
    np.testing.assert_allclose(
        label, factor * np.broadcast_to(SLOT, label.shape), rtol=1e-4
    )  # float32 sums over the samples
    np.testing.assert_allclose(
        abundance(built, tile)["slot"][2:6, 2:6], 1.0, atol=1e-5
    )  # float32 sums


def test_the_cap_holds_the_reflectance_at_one_and_says_so(tmp_path):
    values = np.full((4, 4), 128)
    values[:, 2:] = 255
    spec = scene(tmp_path, png(values), {"brightness": 0.3})
    spec = SceneSpec.model_validate(
        {
            **spec.model_dump(mode="json", by_alias=True, exclude_defaults=True),
            "materials": {
                "slot": spectrum((0.9, 0.3)),
                "second": spectrum(SECOND),
                "grime": spectrum(DIRT),
                "soil": spectrum(GROUND),
            },
        }
    )
    built, tile = render(tmp_path, spec)
    label = tile.surface_reflectance(WL)
    # where the map asks for 1.3 it gets 1 / 0.9, at both wavelengths
    np.testing.assert_allclose(
        label[2:6, 6], np.broadcast_to((1.0, 0.3 / 0.9), (4, 2)), rtol=1e-4
    )  # float32 sums over the samples
    np.testing.assert_allclose(
        label[2:6, 1], np.broadcast_to((0.9, 0.3), (4, 2)), rtol=1e-4
    )  # float32 sums over the samples
    sun = tile.transfer(WL).k_dir
    np.testing.assert_allclose(sun[2:6, 6, 0] / sun[2:6, 1, 0], 1 / 0.9, rtol=1e-3)
    assert any("held back" in note and "%" in note for note in built.issues)


def test_dirt_over_a_mapped_slot_covers_both_materials(tmp_path):
    spec = scene(
        tmp_path,
        png(HALF),
        {"mix": "second"},
        dirt={"material": "grime", "amount": 0.25},
    )
    built, tile = render(tmp_path, spec)
    found = abundance(built, tile)
    np.testing.assert_allclose(found["grime"][:, 1:7], 0.25, atol=1e-5)  # float32 sums
    np.testing.assert_allclose(found["slot"][:, 1:3], 0.75, atol=1e-5)  # float32 sums
    np.testing.assert_allclose(found["second"][:, 5:7], 0.75, atol=1e-5)  # float32 sums
    label = tile.surface_reflectance(WL)
    for columns, base in ((slice(1, 3), SLOT), (slice(5, 7), SECOND)):
        wanted = 0.75 * np.array(base) + 0.25 * np.array(DIRT)
        np.testing.assert_allclose(
            label[:, columns], np.broadcast_to(wanted, (8, 2, 2)), rtol=1e-4
        )  # float32 sums over the samples
    sun = tile.transfer(WL).k_dir
    wanted = (0.75 * np.array(SECOND) + 0.05) / (0.75 * np.array(SLOT) + 0.05)
    ratio = sun[:, 5:7].mean((0, 1)) / sun[:, 1:3].mean((0, 1))
    np.testing.assert_allclose(ratio, wanted, rtol=1e-3)


def test_a_mixed_slot_says_that_windows_do_not_glint(tmp_path):
    built, _ = render(tmp_path, scene(tmp_path, png(HALF), {"mix": "second"}), spp=4)
    assert any("no glint" in note for note in built.issues)


def declared(width: int, height: int, body: bytes = b"\0" * 16) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
        )

    head = width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes([8, 0, 0, 0, 0])
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(body))
        + chunk(b"IEND", b"")
    )


GOOD = png(HALF)
BAD = {
    "huge": (declared(100_000, 100_000), "on a side"),
    "too wide": (declared(4097, 1), "on a side"),
    "colour": (png(np.zeros((4, 4, 3))), "single-channel"),
    "alpha": (png(np.zeros((4, 4, 2)), "LA"), "single-channel"),
    "jpeg": (b"\xff\xd8\xff\xe0" + b"\0" * 40, "not a PNG"),
    "trailing": (GOOD + b"x", "after its end"),
    "cut": (GOOD[:-20], "cut short"),
    "no end": (GOOD[:-12], "no end"),
    "checksum": (GOOD[:-13] + b"\0" + GOOD[-12:], "checksum"),
    "more pixels": (declared(2, 2, b"\0" * 1000), "exactly the pixels"),
    "fewer pixels": (declared(4096, 4096), "exactly the pixels"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_a_file_that_is_not_a_plain_grey_map_is_refused(tmp_path, name):
    data, message = BAD[name]
    with pytest.raises(RenderError, match=message) as caught:
        compile_scene(scene(tmp_path, data, {"mix": "second"}), assets_dir=tmp_path)
    assert caught.value.pointer == "/objects/face/detail/face/map"


def test_a_tiny_file_declaring_a_huge_picture_costs_no_memory():
    data = declared(100_000, 100_000)
    assert len(data) < 200
    tracemalloc.start()
    with pytest.raises(RenderError):
        _grey_png(data)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1_000_000


def test_a_compressed_bomb_is_unpacked_no_further_than_declared():
    data = declared(2, 2, b"\0" * 50_000_000)
    tracemalloc.start()
    with pytest.raises(RenderError, match="exactly the pixels"):
        _grey_png(data)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1_000_000


def test_another_file_than_the_documents_is_refused(tmp_path):
    with pytest.raises(RenderError, match="has SHA-256"):
        compile_scene(scene(tmp_path, GOOD, {"mix": "second"}, sha="0" * 64), assets_dir=tmp_path)


def test_a_mesh_without_texture_coordinates_cannot_be_mapped(tmp_path):
    spec = scene(tmp_path, GOOD, {"mix": "second"}, path=quad(tmp_path, uv=False))
    with pytest.raises(RenderError, match="texture coordinates"):
        compile_scene(spec, assets_dir=tmp_path)


def test_coordinates_far_out_are_refused(tmp_path):
    spec = scene(tmp_path, GOOD, {"mix": "second"}, path=quad(tmp_path, repeats=2e4))
    with pytest.raises(RenderError, match="at most"):
        compile_scene(spec, assets_dir=tmp_path)


def test_a_slot_the_mesh_lacks_is_refused(tmp_path):
    spec = scene(tmp_path, GOOD, {"mix": "second"})
    data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    entry = data["objects"]["face"]
    entry["detail"] = {"roof": entry["detail"]["face"]}
    with pytest.raises(RenderError, match="no material slot 'roof'"):
        compile_scene(SceneSpec.model_validate(data), assets_dir=tmp_path)


@pytest.mark.parametrize(
    "entry", [{}, {"mix": "second", "brightness": 0.1}, {"brightness": 0.4}, {"mix": "none"}]
)
def test_the_document_refuses(tmp_path, entry):
    with pytest.raises(ValueError, match=r"mix|brightness|material"):
        scene(tmp_path, GOOD, entry)


@pytest.mark.parametrize("what", ["scale", "weight"])
def test_a_map_on_the_material_of_a_layer_is_refused(tmp_path, what):
    """compile_scene never makes one; a scene built from parts must not either, or the label
    would leave the map out."""
    spec = scene(tmp_path, png(HALF), {"mix": "second"}, dirt={"material": "grime", "amount": 0.25})
    built = compile_scene(spec, assets_dir=tmp_path)
    assert built.layered is not None
    (entry,) = built.layered.entries
    if what == "scale":
        texture = Texture(np.full((2, 2), 0.5))
        rows = [Lambertian(constant_curve(0.2), texture)]
    else:
        rows = [Mixture(constant_curve(0.2), constant_curve(0.3), Texture(np.full((2, 2), 0.5)))]
    table = MaterialTable([*built.materials.materials, *rows])
    layered = LayeredSurfaces(
        np.append(built.layered.entry_of, -1),
        (replace(entry, materials=np.array([len(table.materials) - 1]), under_map=False),),
    )
    with pytest.raises(RenderError, match=rf"materials\[0\]: a {what} map"):
        replace(built, materials=table, layered=layered)


def test_a_brightness_map_beside_a_mix_changes_the_first_material_only(tmp_path):
    """The mix map puts the second material on the right half; the brightness map darkens the
    whole quad, and must reach the left half alone: labels and radiance against closed forms."""
    b = 0.2
    levels = np.full((64, 64), 1, np.uint8)  # factor 1 - b everywhere
    shade = tmp_path / "shade.png"
    shade.write_bytes(png(levels))
    second = {"path": "shade.png", "sha256": hashlib.sha256(shade.read_bytes()).hexdigest()}
    both = {"mix": "second", "brightness": b, "brightness_map": second}
    _, plain = render(tmp_path, scene(tmp_path, png(HALF), {"mix": "second"}))
    _, mapped = render(tmp_path, scene(tmp_path, png(HALF), both))
    ratio = np.asarray(mapped.transfer(WL).k_dir) / np.asarray(plain.transfer(WL).k_dir)
    assert ratio[:, 1:3] == pytest.approx(1 - b, rel=1e-4, abs=0)  # away from the edge ramps
    assert ratio[:, 5:7] == pytest.approx(1.0, rel=1e-4, abs=0)
    label = mapped.surface_reflectance(WL)
    np.testing.assert_allclose(
        label[:, 1:3], np.broadcast_to(np.multiply(SLOT, 1 - b), (8, 2, 2)), rtol=1e-4
    )
    np.testing.assert_allclose(label[:, 5:7], np.broadcast_to(SECOND, (8, 2, 2)), rtol=1e-4)


@pytest.mark.parametrize(
    "extra",
    [
        {"mix": "second", "brightness": 0.2},
        {"mix": "second", "brightness_map": {"path": "m.png", "sha256": "0" * 64}},
    ],
)
def test_the_two_maps_go_together(tmp_path, extra):
    with pytest.raises(ValidationError, match="brightness_map"):
        scene(tmp_path, png(HALF), extra)


def test_the_label_follows_the_brightness_factor_point_by_point(tmp_path):
    """An irregular brightness map, many texels to a pixel: the label must change by the same
    factor as the sunlit radiance, pixel by pixel, and the factors must average out as the
    map's own do (mean level 128, so 1)."""
    rng = np.random.default_rng(5)
    half = rng.integers(1, 256, 512)
    levels = rng.permutation(np.concatenate([half, 256 - half])).reshape(32, 32).astype(np.uint8)
    b = 0.3
    _, plain = render(tmp_path, scene(tmp_path, png(np.full((32, 32), 128)), {"brightness": b}))
    _, mapped = render(tmp_path, scene(tmp_path, png(levels), {"brightness": b}))
    radiance = np.asarray(mapped.transfer(WL).k_dir) / np.asarray(plain.transfer(WL).k_dir)
    label = mapped.surface_reflectance(WL) / plain.surface_reflectance(WL)
    np.testing.assert_allclose(label, radiance, rtol=1e-4)  # float32 sums over the samples
    assert np.ptp(label) > 0.05  # the map does vary from pixel to pixel
    assert label.min() >= 1 - b
    assert label.max() <= 1 + b
    # 8 x 8 pixels of 0.5 m see the whole 4 m quad once: texel mean 1, sampled 64 times a pixel
    assert label.mean() == pytest.approx(1.0, abs=0.01)


def test_too_many_map_pixels_names_the_models_that_hold_the_most(tmp_path, monkeypatch):
    monkeypatch.setattr("orss.render.detail.MAX_SCENE_TEXELS", 15)
    spec = scene(tmp_path, png(HALF), {"mix": "second"})  # one 4 x 4 map
    with pytest.raises(RenderError, match=r"quad\S* 0.0 million \(1 uses\).*details: none"):
        compile_scene(spec, assets_dir=tmp_path)


@pytest.mark.parametrize("off", ["object", "scene"])
def test_none_draws_without_maps(tmp_path, off):
    spec = scene(tmp_path, png(HALF), {"mix": "second"})
    raw = spec.model_dump(mode="json", by_alias=True, exclude_none=True)
    raw["details"] = {"set": raw["objects"]["face"]["detail"]}
    raw["objects"]["face"]["detail"] = "set"
    named_built, named = render(tmp_path, SceneSpec.model_validate(raw))
    assert abundance(named_built, named)["second"].max() > 0.9
    if off == "object":
        raw["objects"]["face"]["detail"] = "none"
    else:
        raw["details"] = "none"
    built, tile = render(tmp_path, SceneSpec.model_validate(raw))
    assert "second" not in built.labels.materials
