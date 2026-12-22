"""The 3D view against the renderer: the same run, seen from the same camera.

The renderer's own camera rays are cast into the view's glTF, and the unlit base colour found
there is compared, object by object, with the renderer's ``surface_reflectance`` over the same
pixels. The three numbers compared are the view's: linear sRGB. The run has a band every 10 nm
from 400 to 700 nm, so the renderer's reflectance spectrum can be turned into those three by
the same colour function (tested against published values in ``test_colour.py``).

Only pixels that lie wholly on one thing count (all five rays of a pixel meet it, and all the
renderer's camera samples saw one material: a sliver thinner than the rays' margin is in the
renderer's mean), so no tolerance is spent on edges. A layered surface can be added as another
material: its texture is sampled where the rays land and averaged over the object, as its
abundances are in the rendered pixels.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import band_list, sensor_document
from view_helpers import Glb, save

from orss.core import SpectralGrid
from orss.materials import MaterialPack
from orss.render.camera import Camera
from orss.services.geometry.run import check_project_run
from orss.services.projects import Workspace
from orss.services.run.api import run_simulation
from orss.services.scene3d import build_view
from orss.services.scene3d.colour import reflectance_to_linear_rgb
from orss.services.scene3d.spectra import PackSpectra

GRID = SpectralGrid(np.arange(380.0, 1001.0, 5.0))
BANDS_NM = np.arange(400.0, 701.0, 10.0)
PIXELS, GSD_M, ALTITUDE_M = 64, 0.5, 200.0
SEED = 11
#: Linear sRGB, 0 to 1. What differs is only how the spectrum is sampled: the view integrates
#: it every 5 nm, the renderer gives it averaged over bands 10 nm wide, which smooths the step
#: spectra below. Measured: at most 0.0042. The closest two materials differ by 0.045.
TOLERANCE = 0.008
#: pure pixels an object must have for its comparison to mean anything
MIN_PIXELS = 12


def step(low: float, high: float, edge_nm: float) -> np.ndarray:
    return np.where(GRID.wavelength_nm > edge_nm, high, low)


def bump(centre_nm: float, level: float = 0.5) -> np.ndarray:
    return 0.05 + level * np.exp(-0.5 * ((GRID.wavelength_nm - centre_nm) / 40.0) ** 2)


def tabulated(values: np.ndarray) -> str:
    return (
        f"{{type: tabulated, wavelength_nm: {GRID.wavelength_nm.tolist()}, "
        f"values: {np.round(values, 5).tolist()}}}"
    )


#: the spectra of one class, different enough that a wrong draw shows
SOILS = (step(0.05, 0.5, 600), bump(450), bump(550), step(0.3, 0.3, 500), bump(620), bump(500))


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    return make_pack(
        GRID,
        [Spec(v, class_name="soil.dry.loam") for v in SOILS]
        + [Spec(step(0.5, 0.08, 500), class_name="paint.automotive.blue", collection="c2")],
    )


MATERIALS = {
    "asphalt": "0.12",
    "white": "0.75",
    "red": tabulated(step(0.04, 0.6, 590)),
    "green": tabulated(bump(540)),
    "drawn": "{type: class, class: soil.dry.loam, draw: per_instance}",
    "chosen": "{type: library, spectrum_ids: ['c2:s0006']}",
}
#: name: (material, shape, centre (east, north), yaw_deg). No two places mirror each other.
OBJECTS = {
    "red_box": ("red", "type: box, size_m: [6, 3, 1]", (-10.0, 9.0), 0),
    "green_box": ("green", "type: box, size_m: [3, 5, 2]", (7.0, 10.0), 30),
    "white_slab": ("white", "type: plane, size_m: [5, 3]", (-9.0, -2.0), 0),
    "blue_drum": ("chosen", "type: cylinder, radius_m: 2, height_m: 1", (9.0, -1.0), 0),
    "soil_a": ("drawn", "type: box, size_m: [3, 3, 1]", (-8.0, -10.0), 0),
    "soil_b": ("drawn", "type: box, size_m: [3, 3, 1]", (0.0, -7.0), 45),
    "soil_c": ("drawn", "type: box, size_m: [3, 3, 1]", (8.0, -11.0), 0),
    "soil_d": ("drawn", "type: box, size_m: [3, 3, 1]", (-1.0, 3.0), 0),
}


def scene_text() -> str:
    objects = "".join(
        f"  {name}: {{geometry: {{{shape}}}, material: {material}, semantic_class: thing, "
        f"instance_id: {number}, transform: {{translation_m: [{east}, {north}, "
        f"{0.05 if 'plane' in shape else 1.0}], rotation_deg: [0, 0, {yaw}]}}}}\n"
        for number, (name, (material, shape, (east, north), yaw)) in enumerate(OBJECTS.items(), 1)
    )
    materials = "".join(f"  {k}: {{reflectance: {v}}}\n" for k, v in MATERIALS.items())
    return (
        "kind: scene\nschema_version: 0\n"
        "sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 150}\n"
        f"ground: {{material: asphalt}}\nobjects:\n{objects}materials:\n{materials}"
    )


@dataclass(frozen=True)
class Rendered:
    root: Path
    pack: MaterialPack
    instance: np.ndarray  # (rows, cols)
    reflectance: np.ndarray  # (rows, cols, bands)
    whole: np.ndarray  # (rows, cols): every camera sample saw the same material


@pytest.fixture(scope="module")
def rendered(pack: MaterialPack, tmp_path_factory: pytest.TempPathFactory) -> Rendered:
    """A project with the scene and a run of it, and that run simulated."""
    top = tmp_path_factory.mktemp("against")
    workspace = Workspace(top / "w", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    sensor = sensor_document(pixels=PIXELS, gsd_m=GSD_M, altitude_m=ALTITUDE_M)
    sensor["bands"] = band_list([(float(c), 10.0) for c in BANDS_NM])
    save(root, "sensor", "narrow", yaml.safe_dump(sensor))
    save(root, "atmosphere", "none", "kind: atmosphere\nschema_version: 0\nmodel: {type: none}\n")
    save(root, "scene", "s", scene_text())
    save(
        root,
        "run",
        "r",
        "kind: run\nschema_version: 0\nscene: {path: scenes/s.yaml}\n"
        "sensor: {path: sensors/narrow.yaml}\natmosphere: {path: atmospheres/none.yaml}\n"
        f"seed: {SEED}\nsamples_per_pixel: 4\n"
        "outputs: [radiance, surface_reflectance, instance_mask, abundance]\n",
    )
    report = run_simulation(
        check_project_run(root, "r").bundle, root / "documents", top / "out", pack=pack
    )
    import zarr

    product = zarr.open_group(Path(report.output_dir) / "product.zarr", mode="r")
    return Rendered(
        root,
        pack,
        np.asarray(product["instance_mask"]),
        np.asarray(product["surface_reflectance"]),
        np.asarray(product["abundance"]).max(axis=-1) > 1 - 1e-6,
    )


@dataclass(frozen=True)
class Drawn:
    """Every triangle of a view, in scene ``(east, north, up)`` metres."""

    corners: np.ndarray  # (n, 3, 3)
    uvs: np.ndarray  # (n, 3, 2)
    instance: np.ndarray  # (n,)
    colour: np.ndarray  # (n, 3), linear base colour factor
    texture: np.ndarray  # (n,), image number or -1
    images: tuple[np.ndarray, ...]  # linear


def linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def drawn_from(glb: Glb) -> Drawn:
    corners, uvs, instance, colour, texture = [], [], [], [], []
    for extras, mesh, matrix in glb.copies():
        matrix = matrix.astype(np.float64)
        for primitive in glb.json["meshes"][mesh]["primitives"]:
            attributes = primitive["attributes"]
            points = glb.accessor(attributes["POSITION"]).astype(np.float64)
            world = points @ matrix[:3, :3].T + matrix[:3, 3]
            enu = np.column_stack([world[:, 0], -world[:, 2], world[:, 1]]) + glb.origin
            faces = glb.accessor(primitive["indices"]).reshape(-1, 3)
            pbr = glb.json["materials"][primitive["material"]]["pbrMetallicRoughness"]
            uv = attributes.get("TEXCOORD_0")
            uv = np.zeros((len(points), 2)) if uv is None else glb.accessor(uv)
            number = -1
            if "baseColorTexture" in pbr:
                number = glb.json["textures"][pbr["baseColorTexture"]["index"]]["source"]
            corners.append(enu[faces])
            uvs.append(uv[faces])
            instance += [extras["instance_id"]] * len(faces)
            colour += [pbr["baseColorFactor"][:3]] * len(faces)
            texture += [number] * len(faces)
    images = tuple(
        linear(np.asarray(Image.open(io.BytesIO(glb.image(i))).convert("RGB")) / 255.0)
        for i in range(len(glb.json.get("images", [])))
    )
    return Drawn(
        np.concatenate(corners),
        np.concatenate(uvs),
        np.array(instance),
        np.array(colour),
        np.array(texture),
        images,
    )


def seen(
    drawn: Drawn, origins: np.ndarray, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(instance, linear colour)`` of what each ray meets first (Moller and Trumbore)."""
    nearest = np.full(len(origins), np.inf)
    instance = np.full(len(origins), -1)
    colour = np.zeros((len(origins), 3))
    for i, (a, b, c) in enumerate(drawn.corners):
        e1, e2 = b - a, c - a
        p = np.cross(directions, e2)
        det = p @ e1
        ok = np.abs(det) > 1e-12
        inverse = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = origins - a
        u = np.einsum("ij,ij->i", s, p) * inverse
        q = np.cross(s, e1)
        v = np.einsum("ij,ij->i", directions, q) * inverse
        t = (q @ e2) * inverse
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0) & (t < nearest)
        nearest[hit] = t[hit]
        instance[hit] = drawn.instance[i]
        colour[hit] = drawn.colour[i]
        if drawn.texture[i] >= 0:
            image = drawn.images[drawn.texture[i]]
            w = np.column_stack([1 - u - v, u, v])[hit]
            uv = (w @ drawn.uvs[i]) % 1.0
            column = (uv[:, 0] * image.shape[1]).astype(int)
            row = (uv[:, 1] * image.shape[0]).astype(int)
            colour[hit] *= image[row, column]
    return instance, colour


@dataclass(frozen=True)
class Comparison:
    misplaced: int  # pure pixels on which view and renderer see different things
    pixels: dict[int, int]  # pure pixels per instance id
    difference: dict[int, float]  # largest channel difference per instance id


def compare(drawn: Drawn, rendered: Rendered) -> Comparison:
    camera = Camera(PIXELS, PIXELS, GSD_M, altitude_m=ALTITUDE_M)
    offsets = [(0.5, 0.5), (0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)]
    columns, rows = np.meshgrid(np.arange(PIXELS), np.arange(PIXELS))
    instances, colours = [], []
    for du, dv in offsets:
        origins, directions = camera.rays(columns.ravel() + du, rows.ravel() + dv)
        instance, colour = seen(drawn, origins, directions)
        instances.append(instance.reshape(PIXELS, PIXELS))
        colours.append(colour.reshape(PIXELS, PIXELS, 3))
    pure = np.all([i == instances[0] for i in instances], axis=0) & (instances[0] >= 0)
    colour = np.mean(colours, axis=0)
    # the renderer's mask has its no-data value where there is no object: the ground
    theirs = np.maximum(rendered.instance, 0)
    pixels, difference = {}, {}
    for number in np.unique(instances[0][pure]):
        where = pure & (instances[0] == number) & (theirs == number) & rendered.whole
        pixels[int(number)] = int(where.sum())
        if not where.any():
            continue
        truth = reflectance_to_linear_rgb(BANDS_NM, rendered.reflectance[where].mean(axis=0))
        assert truth is not None
        difference[int(number)] = float(np.abs(colour[where].mean(axis=0) - truth).max())
    return Comparison(int((pure & (instances[0] != theirs)).sum()), pixels, difference)


EVERY = set(range(len(OBJECTS) + 1))  # the ground (0) and each object


def agrees(found: Comparison) -> bool:
    return (
        found.misplaced == 0
        and set(found.difference) == EVERY
        and min(found.pixels.values()) >= MIN_PIXELS
        and max(found.difference.values()) <= TOLERANCE
    )


@pytest.fixture(scope="module")
def view(rendered: Rendered) -> Drawn:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ORSS_MATERIAL_PACK", str(rendered.pack.save(rendered.root / "pack.parquet")))
        patch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
        return drawn_from(Glb(build_view(rendered.root, run="r").glb))


def test_the_view_has_each_object_where_and_as_the_renderer_sees_it(
    view: Drawn, rendered: Rendered
) -> None:
    """Acceptance (WP-2.3d): same scene, top view, unlit base colour against the renderer's
    surface_reflectance, per object."""
    found = compare(view, rendered)
    assert found.misplaced == 0
    assert set(found.difference) == EVERY
    assert min(found.pixels.values()) >= MIN_PIXELS, found.pixels
    assert max(found.difference.values()) <= TOLERANCE, found.difference


def test_it_catches_swapped_materials(view: Drawn, rendered: Rendered) -> None:
    numbers = {name: number for number, name in enumerate(OBJECTS, 1)}
    red, green = view.instance == numbers["red_box"], view.instance == numbers["green_box"]
    colour = view.colour.copy()
    colour[red], colour[green] = view.colour[green][0], view.colour[red][0]
    found = compare(replace(view, colour=colour), rendered)
    assert not agrees(found)
    assert found.difference[numbers["red_box"]] > 10 * TOLERANCE
    assert found.difference[numbers["green_box"]] > 10 * TOLERANCE


@pytest.mark.parametrize("axis", [0, 1], ids=["east", "north"])
def test_it_catches_a_mirrored_axis(view: Drawn, rendered: Rendered, axis: int) -> None:
    corners = view.corners.copy()
    corners[:, :, axis] *= -1
    found = compare(replace(view, corners=corners), rendered)
    assert not agrees(found)
    assert found.misplaced > 100


def test_it_catches_a_wrong_seed(rendered: Rendered) -> None:
    spectra = PackSpectra(rendered.pack, SEED + 1, np.arange(400.0, 701.0, 10.0), [(400.0, 700.0)])
    found = compare(
        drawn_from(Glb(build_view(rendered.root, run="r", spectra=spectra).glb)), rendered
    )
    assert found.misplaced == 0  # the same places
    assert not agrees(found)
    assert max(found.difference.values()) > 5 * TOLERANCE
    # only what is drawn per object changes
    drawn = {n for n, (name, o) in enumerate(OBJECTS.items(), 1) if o[0] == "drawn"}
    assert {n for n, d in found.difference.items() if d > TOLERANCE} <= drawn
