"""Maps over mesh slots (``detail``): lookup, labels, reflectance and the refusals."""

import hashlib
import io
import json
import struct
import tracemalloc
import zlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.detail import _grey_png
from orss.render.layered import LayeredSurfaces
from orss.render.materials import (
    Curve,
    Lambertian,
    MaterialTable,
    Mixture,
    Texture,
    constant_curve,
)
from orss.render.renderer import Renderer, RenderSettings, estimate_render
from orss.render.scene import compile_scene
from orss.render.split import _diffuse
from orss.scene.layered import used_spectra
from orss.scene.scatter import expand_scatter
from orss.scene.spec import SceneSpec
from orss.services.run import plan
from orss.services.run.plan import _object_path
from orss.services.specs.crosscheck import check_mesh_slots, map_pixels_of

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


def named(tmp_path, name: str, data: bytes) -> dict:
    """Write a map and name it as a document does."""
    (tmp_path / name).write_bytes(data)
    return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}


def scene(tmp_path, data: bytes, entry: dict, *, sha: str | None = None, **more) -> SceneSpec:
    """A scene with one mapped quad. ``entry`` is short: ``mix`` a material, ``brightness`` a
    largest change; ``data`` is the mix map if there is one and else the brightness map, and
    ``shade`` names the brightness map when both are wanted."""
    (tmp_path / "map.png").write_bytes(data)
    default = {"path": "map.png", "sha256": sha or hashlib.sha256(data).hexdigest()}
    detail = {}
    if "mix" in entry:
        detail["mix"] = {"material": entry["mix"], "map": default}
    if "brightness" in entry:
        detail["brightness"] = {
            "max_change": entry["brightness"],
            "map": entry.get("shade", default),
        }
    obj = {
        "geometry": {"type": "mesh", "path": more.pop("path", None) or quad(tmp_path)},
        "slots": {"face": "slot"},
        "detail": {"face": detail},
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


def render(
    tmp_path, spec, pixels: int = 8, gsd: float = 0.5, spp: int = 64, seed: int = 1, depth: int = 2
):
    built = compile_scene(spec, assets_dir=tmp_path)
    settings = RenderSettings(
        samples_per_pixel=spp, seed=seed, max_depth=depth, surface_reflectance=True
    )
    renderer = Renderer(built, Camera(pixels, pixels, gsd), 30.0, 90.0, settings=settings)
    (tile,) = renderer.tiles()
    return built, tile


def abundance(built, tile) -> dict[str, np.ndarray]:
    found = tile.truth.material_abundance
    return {name: found[..., i] for i, name in enumerate(built.labels.materials)}


HALF = np.array([[0, 0, 255, 255]] * 4)  # west: the slot's material, east: the second
#: the camera is a perspective one: 1 m up a pixel reaches 1 mm past its ground edge, so a few
#: samples of the pixels beside the map's ramp take about 0.001 of the other material
EDGE_ATOL = 1e-4


def test_a_mixed_slot_shows_each_material_where_the_map_says(tmp_path):
    built, tile = render(tmp_path, scene(tmp_path, png(HALF), {"mix": "second"}), gsd=0.5)
    found = abundance(built, tile)
    # columns are west to east; the map's edges are half a texel (0.5 m) wide ramps
    np.testing.assert_allclose(found["slot"][:, 1:3], 1.0, atol=EDGE_ATOL)
    np.testing.assert_allclose(found["second"][:, 5:7], 1.0, atol=EDGE_ATOL)
    np.testing.assert_allclose(found["slot"] + found["second"], 1.0, atol=EDGE_ATOL)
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


@pytest.mark.parametrize(("limit", "level"), [(0.2, 255), (0.3, 1), (0.3, 64), (0.2, 192)])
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
    np.testing.assert_allclose(found["grime"][:, 1:7], 0.25, atol=EDGE_ATOL)
    np.testing.assert_allclose(found["slot"][:, 1:3], 0.75, atol=EDGE_ATOL)
    np.testing.assert_allclose(found["second"][:, 5:7], 0.75, atol=EDGE_ATOL)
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


def chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data).to_bytes(4, "big")
    return len(data).to_bytes(4, "big") + kind + data + crc


def header(width: int, height: int, depth: int = 8, colour: int = 0) -> bytes:
    size = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    return chunk(b"IHDR", size + bytes([depth, colour, 0, 0, 0]))


def declared(width: int, height: int, body: bytes = b"\0" * 16, between: bytes = b"") -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + header(width, height)
        + between
        + chunk(b"IDAT", zlib.compress(body))
        + chunk(b"IEND", b"")
    )


def with_header(width: int, height: int, **kind: int) -> bytes:
    """A good 4 x 2 map with a second header after the first."""
    return declared(4, 2, (b"\0" + b"d" * 4) * 2, header(width, height, **kind))


def with_chunks(count: int) -> bytes:
    return declared(4, 4, (b"\0" + b"d" * 4) * 4, chunk(b"IDAT", b"") * count)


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
    # a decoder takes its word from the last header, whatever the first one said
    "second header": (with_header(9, 1), "second header"),
    "second header, 16 bit": (with_header(1, 2, depth=16), "second header"),
    "second header, huge colour": (with_header(13_000, 13_000, colour=2), "second header"),
    "tiny chunks": (with_chunks(70_000), "chunks"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_a_file_that_is_not_a_plain_grey_map_is_refused(tmp_path, name):
    data, message = BAD[name]
    with pytest.raises(RenderError, match=message) as caught:
        compile_scene(scene(tmp_path, data, {"mix": "second"}), assets_dir=tmp_path)
    assert caught.value.pointer == "/objects/face/detail/face/mix/map"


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
    spec = scene(tmp_path, GOOD, {"mix": "second"}, path=quad(tmp_path, repeats=1001.0))
    with pytest.raises(RenderError, match="at most"):
        compile_scene(spec, assets_dir=tmp_path)


def test_a_slot_the_mesh_lacks_is_refused(tmp_path):
    spec = scene(tmp_path, GOOD, {"mix": "second"})
    data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    entry = data["objects"]["face"]
    entry["detail"] = {"roof": entry["detail"]["face"]}
    with pytest.raises(RenderError, match="no material slot 'roof'"):
        compile_scene(SceneSpec.model_validate(data), assets_dir=tmp_path)


MAP = {"path": "m.png", "sha256": "0" * 64}


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"mix": {"material": "second"}},
        {"mix": {"map": MAP}},
        {"mix": {"material": "none", "map": MAP}},
        {"mix": "second", "map": MAP},
        {"brightness": {"max_change": 0.4, "map": MAP}},
        {"brightness": {"max_change": 0.1}},
        {"brightness": 0.1},
    ],
)
def test_the_document_refuses(tmp_path, entry):
    data = scene(tmp_path, GOOD, {"mix": "second"}).model_dump(
        mode="json", by_alias=True, exclude_defaults=True
    )
    data["objects"]["face"]["detail"]["face"] = entry
    with pytest.raises(ValidationError, match=r"mix|brightness|material"):
        SceneSpec.model_validate(data)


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


def test_a_mapped_material_is_not_split_at_the_first_hit():
    """The split records the plain spectra, which would leave a map's factor out."""
    half = Texture(np.full((2, 2), 0.5))
    a, b = constant_curve(0.2), constant_curve(0.3)
    table = MaterialTable(
        [Lambertian(a), Lambertian(a, half), Mixture(a, b, 0.5, half), Mixture(a, b, half)]
    )
    assert _diffuse(table).tolist() == [True, False, False, False]


def test_a_brightness_map_beside_a_mix_changes_the_first_material_only(tmp_path):
    """The mix map puts the second material on the right half; the brightness map darkens the
    whole quad, and must reach the left half alone: labels and radiance against closed forms."""
    b = 0.2
    levels = np.full((64, 64), 1, np.uint8)  # factor 1 - b everywhere
    shade = named(tmp_path, "shade.png", png(levels))
    both = {"mix": "second", "brightness": b, "shade": shade}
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
    built, _ = render(tmp_path, SceneSpec.model_validate(raw))
    assert "second" not in built.labels.materials


def test_a_map_in_thousands_of_pieces_is_read_in_little_memory():
    data = with_chunks(60_000)
    tracemalloc.start()
    assert _grey_png(data).shape == (4, 4)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1_000_000


def vee(tmp_path) -> str:
    """Two slopes of one slot that face each other, so that light bounces between them."""
    text = "v -2 -2 3\nv 0 -2 1\nv 0 2 1\nv -2 2 3\nv 2 -2 3\nv 2 2 3\n"
    text += "vt 0 0\nvt 0.5 0\nvt 0.5 1\nvt 0 1\nvt 1 0\nvt 1 1\nusemtl face\n"
    text += "f 1/1 2/2 3/3 4/4\nf 2/2 5/5 6/6 3/3\n"
    (tmp_path / "vee.obj").write_text(text)
    return "vee.obj"


def with_materials(spec: SceneSpec, **more) -> SceneSpec:
    data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    data["materials"].update({name: spectrum(values) for name, values in more.items()})
    return SceneSpec.model_validate(data)


@pytest.mark.parametrize("level", [0, 102, 255], ids=["own", "shared", "second"])
def test_a_brightness_factor_is_the_same_as_a_brighter_material_after_bounces(tmp_path, level):
    """A brightness map of one level under a mix map of one level, on slopes that light each
    other: the same radiance, sun and sky, and the same label as with the slot's spectrum
    itself multiplied. The second material is left alone, on every bounce."""
    b = 0.3
    factor = 1 + b * (255 - 128) / 127
    path = vee(tmp_path)
    mix = png(np.full((4, 4), level))
    shade = named(tmp_path, "shade.png", png(np.full((4, 4), 255)))
    mapped = scene(tmp_path, mix, {"mix": "second", "brightness": b, "shade": shade}, path=path)
    plain = with_materials(
        scene(tmp_path, mix, {"mix": "second"}, path=path), slot=np.multiply(SLOT, factor)
    )
    _, a = render(tmp_path, mapped, depth=6, spp=256)
    _, b_tile = render(tmp_path, plain, depth=6, spp=256)
    ours, theirs = a.transfer(WL), b_tile.transfer(WL)
    np.testing.assert_allclose(ours.k_dir, theirs.k_dir, rtol=1e-4)  # float32 sums
    np.testing.assert_allclose(ours.k_sky, theirs.k_sky, rtol=1e-4)  # float32 sums
    np.testing.assert_allclose(a.surface_reflectance(WL), b_tile.surface_reflectance(WL), rtol=1e-4)
    shallow = render(tmp_path, mapped, depth=1, spp=256)[1].transfer(WL)
    assert np.mean(ours.k_dir) > 1.05 * np.mean(shallow.k_dir)  # the bounces do matter


def two_quads(tmp_path, first: dict, second: dict) -> SceneSpec:
    """Two mapped quads of 4 m side by side, west and east, with the same materials."""
    spec = scene(tmp_path, png(np.full((4, 4), 128)), {"brightness": 0.1})
    data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    one = data["objects"]["face"]
    data["objects"] = {
        name: {
            **one,
            "instance_id": number,
            "detail": {"face": {"brightness": entry}},
            "transform": {"translation_m": [x, 0, 0]},
        }
        for name, number, entry, x in (("west", 1, first, -2.0), ("east", 2, second, 2.0))
    }
    return SceneSpec.model_validate(data)


@pytest.mark.parametrize(
    ("first", "second"),
    [((0.3, 64), (0.3, 192)), ((0.1, 192), (0.3, 192))],
    ids=["other maps", "other limits"],
)
def test_each_object_is_drawn_with_its_own_map_and_limit(tmp_path, first, second):
    entries = [
        {"max_change": limit, "map": named(tmp_path, f"{level}.png", png(np.full((4, 4), level)))}
        for limit, level in (first, second)
    ]
    _, tile = render(tmp_path, two_quads(tmp_path, *entries), pixels=16)
    label = tile.surface_reflectance(WL)
    for columns, (limit, level) in ((slice(2, 6), first), (slice(10, 14), second)):
        wanted = np.multiply(SLOT, 1 + limit * (level - 128) / 127)
        found = label[6:10, columns]
        np.testing.assert_allclose(found, np.broadcast_to(wanted, found.shape), rtol=1e-4)


@pytest.mark.parametrize("across", [True, False], ids=["left and right", "top and bottom"])
def test_the_lookup_wraps_at_the_edges_of_the_map(tmp_path, across):
    values = np.zeros((4, 4))
    if across:
        values[:, 3] = 255  # the right column, which u just above 0 blends with
    else:
        values[0, :] = 255  # the top row, which v just above 0 blends with
    built, tile = render(tmp_path, scene(tmp_path, png(values), {"mix": "second"}), spp=1024)
    found = abundance(built, tile)["second"]
    edge = found[:, 0] if across else found[7, :]
    # the first pixel spans half a texel from the edge, where the neighbour's weight falls
    # from 0.5 to 0: a mean of 0.25
    assert edge == pytest.approx(0.25, abs=0.02, rel=0)  # 1024 positions a pixel


class Leafy:
    """Every spectrum comes with a transmittance."""

    def curve(self, name, instance_id, spectrum=None):
        return constant_curve(0.2)

    def transmittance(self, reflectance):
        return constant_curve(0.1)


def test_a_leaf_spectrum_cannot_be_mapped(tmp_path):
    with pytest.raises(RenderError, match="leaf spectrum"):
        compile_scene(
            scene(tmp_path, GOOD, {"mix": "second"}), assets_dir=tmp_path, resolver=Leafy()
        )


def test_the_maps_of_a_scene_have_a_limit_together(tmp_path, monkeypatch):
    monkeypatch.setattr("orss.render.detail.MAX_SCENE_TEXELS", 20)
    shade = named(tmp_path, "shade.png", png(np.full((4, 4), 9)))
    both = {"mix": "second", "brightness": 0.1, "shade": shade}
    with pytest.raises(RenderError, match="pixels together"):
        compile_scene(scene(tmp_path, GOOD, both), assets_dir=tmp_path)


@pytest.mark.parametrize("amount", [0.25, 1.0])
def test_dirt_of_the_slots_own_material_covers_the_second_one_too(tmp_path, amount):
    spec = scene(
        tmp_path, png(HALF), {"mix": "second"}, dirt={"material": "slot", "amount": amount}
    )
    built, tile = render(tmp_path, spec)
    found = abundance(built, tile)
    np.testing.assert_allclose(found["slot"][:, 1:3], 1.0, atol=EDGE_ATOL)
    np.testing.assert_allclose(found["slot"][:, 5:7], amount, atol=EDGE_ATOL)
    np.testing.assert_allclose(found["second"][:, 5:7], 1 - amount, atol=EDGE_ATOL)
    wanted = (1 - amount) * np.array(SECOND) + amount * np.array(SLOT)
    label = tile.surface_reflectance(WL)[:, 5:7]
    np.testing.assert_allclose(label, np.broadcast_to(wanted, label.shape), rtol=1e-4)


def glb_two_primitives(tmp_path, textured: tuple[bool, bool]) -> str:
    """Two squares of one material, with texture coordinates or not."""
    squares = [
        np.array([(x, 1, 2), (x + 2, 1, 2), (x + 2, 1, -2), (x, 1, -2)], np.float32)  # y up
        for x in (-2, 0)
    ]
    uv = np.array([(0, 1), (1, 1), (1, 0), (0, 0)], np.float32)
    index = np.array([0, 1, 2, 0, 2, 3], np.uint16)
    parts = [squares[0].tobytes(), squares[1].tobytes(), uv.tobytes(), index.tobytes()]
    body = b"".join(parts)
    offsets = np.cumsum([0] + [len(p) for p in parts])
    accessors = [
        {
            "bufferView": i,
            "componentType": 5126,
            "count": 4,
            "type": "VEC3",
            "min": q.min(0).tolist(),
            "max": q.max(0).tolist(),
        }
        for i, q in enumerate(squares)
    ]
    accessors.append({"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"})
    accessors.append({"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"})
    primitives = [
        {
            "attributes": {"POSITION": i, **({"TEXCOORD_0": 2} if has else {})},
            "indices": 3,
            "material": 0,
        }
        for i, has in enumerate(textured)
    ]
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [{"name": "face"}],
        "meshes": [{"primitives": primitives}],
        "buffers": [{"byteLength": len(body)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": int(offsets[i]), "byteLength": len(p)}
            for i, p in enumerate(parts)
        ],
        "accessors": accessors,
    }
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    body += b"\0" * (-len(body) % 4)
    glb = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(body))
    glb += struct.pack("<I4s", len(text), b"JSON") + text
    glb += struct.pack("<I4s", len(body), b"BIN\0") + body
    (tmp_path / "two.glb").write_bytes(glb)
    return "two.glb"


def test_a_slot_with_texture_coordinates_on_part_of_it_is_refused(tmp_path):
    spec = scene(
        tmp_path, GOOD, {"mix": "second"}, path=glb_two_primitives(tmp_path, (False, True))
    )
    with pytest.raises(RenderError, match=r"slot 'face'.*every face"):
        compile_scene(spec, assets_dir=tmp_path)
    spec = scene(tmp_path, GOOD, {"mix": "second"}, path=glb_two_primitives(tmp_path, (True, True)))
    compile_scene(spec, assets_dir=tmp_path)


def scattered(tmp_path) -> SceneSpec:
    spec = scene(tmp_path, GOOD, {"mix": "second"})
    data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    one = data["objects"].pop("face")
    del one["instance_id"]
    data["scatter"] = {
        "quads": {
            "count": 2,
            "region": {"type": "rectangle", "center_m": [0, 0], "size_m": [60, 60]},
            "min_spacing_m": 6,
            "choices": [one],
        }
    }
    return SceneSpec.model_validate(data)


def test_scattered_copies_keep_their_maps(tmp_path):
    spec = expand_scatter(scattered(tmp_path), {"quad.obj": ((-2, -2, 1), (2, 2, 1))})
    assert len(spec.objects) == 2
    built = compile_scene(spec, assets_dir=tmp_path)
    assert any(isinstance(m, Mixture) for m in built.materials.materials)


def test_a_fault_in_a_scattered_copy_is_named_in_the_scatter_entry(tmp_path):
    spec = scattered(tmp_path)
    expanded = expand_scatter(spec, {"quad.obj": ((-2, -2, 1), (2, 2, 1))})
    pointer = f"/objects/{next(iter(expanded.objects))}/detail/face/mix/map"
    found = _object_path(spec, expanded, pointer, "")
    assert found == "/scatter/quads/choices/0/detail/face/mix/map"


def test_the_document_check_finds_what_is_wrong_with_maps(tmp_path):
    good = scene(tmp_path, GOOD, {"mix": "second"})
    assert check_mesh_slots(good, tmp_path) == []

    def found(change) -> str:
        data = good.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        change(data["objects"]["face"]["detail"])
        issues = check_mesh_slots(SceneSpec.model_validate(data), tmp_path)
        return "; ".join(f"{i.path}: {i.message}" for i in issues)

    def chosen(detail) -> dict:
        return detail["face"]["mix"]["map"]

    assert "roof" in found(lambda d: d.update(roof=d.pop("face")))
    assert "SHA-256" in found(lambda d: chosen(d).update(sha256="0" * 64))
    assert "/detail/face/mix/map" in found(lambda d: chosen(d).update(path="none.png"))
    (tmp_path / "rgb.png").write_bytes(png(np.zeros((4, 4, 3))))
    rgb = hashlib.sha256((tmp_path / "rgb.png").read_bytes()).hexdigest()
    assert "single-channel" in found(lambda d: chosen(d).update(path="rgb.png", sha256=rgb))


def test_a_layered_material_cannot_be_mapped(tmp_path):
    data = scene(tmp_path, GOOD, {"mix": "second"}).model_dump(
        mode="json", by_alias=True, exclude_defaults=True
    )
    data["materials"]["worn"] = {"type": "layered", "base": {"material": "slot"}, "layers": []}
    data["objects"]["face"]["slots"] = {"face": "worn"}
    with pytest.raises(ValidationError, match="detail"):
        SceneSpec.model_validate(data)


def test_the_second_material_counts_as_used(tmp_path):
    spec = scene(tmp_path, GOOD, {"mix": "second"})
    assert "second" in used_spectra(spec)[0]


@pytest.mark.parametrize("what", ["without maps", "with maps"])
def test_an_object_without_maps_adds_nothing_to_the_input_hash(tmp_path, monkeypatch, what):
    fed: list[bytes] = []

    class Recorder:
        def update(self, data: bytes) -> None:
            fed.append(data)

        def hexdigest(self) -> str:
            return "0" * 64

    spec = scene(tmp_path, GOOD, {"mix": "second"})
    if what == "without maps":
        data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        del data["objects"]["face"]["detail"]
        spec = SceneSpec.model_validate(data)
    sensor = SimpleNamespace(model_dump=lambda **_: {"optics": {"blur": None}, "bands": {}})
    air = SimpleNamespace(model_dump=lambda **_: {}, model=None)
    run = SimpleNamespace(model_dump=lambda **_: {}, acquisition=None, outputs=())
    bundle = SimpleNamespace(run=run, scene=spec, sensor=sensor, atmosphere=air)
    monkeypatch.setattr(plan.hashlib, "sha256", Recorder)
    solar = SimpleNamespace(is_synthetic=True)
    plan._input_hash(bundle, {}, (), False, 4, None, solar)
    assert (b'"detail"' in b"".join(fed)) == (what == "with maps")


def test_a_scenes_memory_estimate_counts_the_pixels_of_its_maps(tmp_path):
    spec = scene(tmp_path, GOOD, {"mix": "second"})
    assert map_pixels_of(spec, tmp_path, "") == 16


# counts what the Python tracer holds
@pytest.mark.usefixtures("python_tracer")
def test_the_renderer_counts_the_memory_of_the_maps(tmp_path):
    built = compile_scene(scene(tmp_path, GOOD, {"mix": "second"}), assets_dir=tmp_path)
    camera = Camera(8, 8, 1.0, 100.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), "orthographic")
    settings = RenderSettings(samples_per_pixel=1)
    held = sum(texture.values.nbytes for texture in built.materials.textures)
    assert held > 0
    with_maps = estimate_render(built, camera, settings, 1, 2).peak_bytes
    built.materials.textures.clear()
    assert with_maps - estimate_render(built, camera, settings, 1, 2).peak_bytes == held


class Library:
    """One library spectrum: the run sees it up to ``stop_nm``, the pack holds all of it."""

    WAVELENGTH = np.array([450.0, 700.0, 2400.0])
    VALUES = np.array([0.7, 0.7, 0.9])

    def __init__(self, stop_nm: float) -> None:
        self.run = self.WAVELENGTH[stop_nm >= self.WAVELENGTH]

    def spectrum(self, spectrum_id: str) -> Curve:
        return Curve("pack:test:x", self.run, self.VALUES[: self.run.size])

    def draw(self, class_id, rng) -> Curve:
        raise AssertionError("no class here")

    def whole(self, curve: Curve) -> Curve:
        return (
            Curve("whole:test:x", self.WAVELENGTH, self.VALUES)
            if curve.key == "pack:test:x"
            else curve
        )


@pytest.mark.parametrize("dirty", [False, True], ids=["clean", "dirt"])
def test_the_cap_does_not_depend_on_the_wavelengths_of_the_run(tmp_path, dirty):
    """The spectrum is brightest (0.9) beyond the shorter run; both runs hold the map back at
    the same factor and draw 550 nm alike."""
    more = {"dirt": {"material": "grime", "amount": 0.2}} if dirty else {}
    spec = scene(tmp_path, png(np.full((4, 4), 255)), {"brightness": 0.3}, **more)
    data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    data["materials"]["slot"] = {"reflectance": {"type": "library", "spectrum_ids": ["test:x"]}}
    spec = SceneSpec.model_validate(data)
    found = []
    for stop_nm in (700.0, 2400.0):
        built = compile_scene(spec, assets_dir=tmp_path, resolver=Library(stop_nm))
        settings = RenderSettings(samples_per_pixel=16, seed=1, surface_reflectance=True)
        (tile,) = Renderer(built, Camera(8, 8, 0.5), 30.0, 90.0, settings=settings).tiles()
        found.append(tile.surface_reflectance(np.array([550.0, 600.0]))[2:6, 2:6, 0])
    np.testing.assert_allclose(found[0], found[1], rtol=1e-6)
    # 1.3 is held at 1 / peak, the peak being 0.9, or 0.8 * 0.9 + 0.2 * 0.2 under dirt
    peak = 0.8 * 0.9 + 0.2 * DIRT[0] if dirty else 0.9
    base = 0.8 * 0.7 + 0.2 * DIRT[0] if dirty else 0.7
    np.testing.assert_allclose(found[0], base * min(1.3, 1 / peak), rtol=1e-3)


def test_a_brightness_map_alone_holds_on_every_bounce(tmp_path):
    """On slopes that light each other, a map of one level gives what the slot's spectrum
    itself multiplied gives, path for path."""
    path = vee(tmp_path)
    mapped = scene(tmp_path, png(np.full((4, 4), 1)), {"brightness": 0.3}, path=path)
    data = mapped.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    del data["objects"]["face"]["detail"]
    data["materials"]["slot"] = spectrum(np.multiply(SLOT, 0.7))  # 1 + 0.3 (1 - 128) / 127
    _, a = render(tmp_path, mapped, depth=6, spp=256)
    _, plain = render(tmp_path, SceneSpec.model_validate(data), depth=6, spp=256)
    ours, theirs = a.transfer(WL), plain.transfer(WL)
    np.testing.assert_allclose(ours.k_dir, theirs.k_dir, rtol=1e-4)  # float32 sums
    np.testing.assert_allclose(ours.k_sky, theirs.k_sky, rtol=1e-4)  # float32 sums


def test_a_mix_map_alone_holds_on_every_bounce(tmp_path):
    """A mix map of one level w against a plain material of the mean spectrum: for Lambertian
    surfaces the two have the same expected radiance after any number of bounces."""
    level = 153
    w = level / 255
    path = vee(tmp_path)
    mapped = scene(tmp_path, png(np.full((4, 4), level)), {"mix": "second"}, path=path)
    data = mapped.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    del data["objects"]["face"]["detail"]
    data["materials"]["slot"] = spectrum((1 - w) * np.array(SLOT) + w * np.array(SECOND))
    plain = SceneSpec.model_validate(data)
    seeds = np.random.SeedSequence(20261222).generate_state(12)
    means = []
    for spec in (mapped, plain):
        runs = [render(tmp_path, spec, depth=6, spp=256, seed=int(s))[1] for s in seeds]
        means.append(np.array([r.transfer(WL).k_dir.mean((0, 1)) for r in runs]))
    ours, theirs = means
    error = np.sqrt((ours.var(0, ddof=1) + theirs.var(0, ddof=1)) / len(seeds))
    assert np.all(np.abs(ours.mean(0) - theirs.mean(0)) < 5 * error), (ours.mean(0), theirs.mean(0))
    # the later bounces that a fault would get wrong are far larger than what can be told apart
    shallow = render(tmp_path, plain, depth=1, spp=256)[1].transfer(WL).k_dir.mean((0, 1))
    assert np.all(theirs.mean(0) - shallow > 20 * error)


def test_a_map_that_mixes_in_glass_is_refused_by_name(tmp_path):
    spec = scene(tmp_path, png(HALF), {"mix": "second"})
    document = spec.model_dump(mode="json", by_alias=True, exclude_unset=True)
    document["materials"]["second"] = {"type": "glass", "glass": "clear", "thickness_mm": 4.0}
    with pytest.raises(RenderError, match="not glass or metal"):
        compile_scene(SceneSpec.model_validate(document), assets_dir=tmp_path)
