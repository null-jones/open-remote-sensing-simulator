"""WP-2.13k with the real asset library: the class map of small renders against the scene's own
geometry, the instances, the same bytes and the fractions at 5 m. Needs ``ORSS_ASSET_LIBRARY``."""

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from orss.factory import labels
from orss.factory.chip import export_chip
from orss.factory.documents import SceneDocuments, scene_documents
from orss.factory.draws import SceneDraw, draw_facts, draw_scene
from orss.factory.labels import CLASSES, INSTANCE_CLASSES
from orss.factory.spec import DatasetSpec
from orss.render.assets import AssetFiles
from orss.render.camera import Camera
from orss.render.geometry import transform_matrix
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.spec.models import SceneSpec
from orss.services.datasets import render_scene
from orss.services.run.plan import open_leaves, open_materials

# read before conftest hides the variable from the tests
LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY")
pytestmark = [
    pytest.mark.external,
    pytest.mark.slow,
    pytest.mark.skipif(not LIBRARY, reason="needs ORSS_ASSET_LIBRARY"),
]

PIXEL_M, CHIP_PX, SUBSAMPLES, POINTS = 0.4, 256, 4, 20
#: window centres, metres east and north: quay, stacks, gate, depot; one more on a storage tank
WINDOWS = [(-60.0, -105.0), (0.0, 10.0), (130.0, 90.0), (-140.0, 92.0), (-20.0, 135.0)]
#: thinner than a pixel, or with gaps between leaves: no pixel is wholly theirs
_THIN = ("pole", "other_object")
_SKIP = 255


def _spec(**values: Any) -> DatasetSpec:
    return DatasetSpec.model_validate(
        {
            "kind": "dataset",
            "schema_version": 0,
            "seed": 1,
            "count": 8,
            "splits": {"train": 1, "val": 0, "test": 0, "test_assets": 0},
            "held_out_assets": [],
            "lawn": {"share": 0},
            "terminal": {"share": 1, "surroundings_m": 200, "ship_share": 1, "fill": {
                "min": 0.8, "max": 0.8}},
            "view": {"gsd_m": {"min": PIXEL_M, "max": PIXEL_M}, "off_nadir_deg": {
                "min": 0, "max": 0}, "offset_share": 0},
            "sensor": {"altitude_m": 2000, "chip_px": CHIP_PX, "blur": None},
            "samples_per_pixel": {"terminal": 4},
            **values,
        }
    )  # fmt: skip


def _standard(draw: SceneDraw) -> SceneDraw:
    """The draw on the terminal's fixed plan, which the windows were chosen on."""
    parameters = {k: v for k, v in draw.parameters.items() if k not in ("layout", "site")}
    return dataclasses.replace(
        draw, parameters=parameters, view=dataclasses.replace(draw.view, at_quay=False)
    )


def _render(
    spec: DatasetSpec, draw: SceneDraw, centre: tuple[float, float], work: Path
) -> tuple[SceneDocuments, dict[str, Any], Path]:
    assert LIBRARY
    library = AssetLibrary.open([LIBRARY])
    documents = scene_documents(spec, draw, library)
    run = json.loads(json.dumps(documents.run))
    run["acquisition"]["scene_centre_offset_m"] = list(centre)
    documents = dataclasses.replace(documents, run=run)
    work.mkdir()
    made = render_scene(
        documents, work, library=library, pack=open_materials(None), leaves=open_leaves(None)
    )
    install_assets(documents.scene, library, work)
    out = work / "chip"
    chip = export_chip(
        made.run_dir, made.scene, made.sensor, work, out, "00000", draw_facts(spec, draw),
        input_hash=made.input_hash,
    )  # fmt: skip
    return documents, chip, out


def _expected(
    scene: SceneSpec, document: Mapping[str, Any], work: Path, camera: Camera
) -> NDArray[np.uint8]:
    """The class of each pixel that the scene's geometry alone makes certain (a class id), else
    ``_SKIP``: the ground's labelled areas, then each object's triangles from the lowest up,
    drawn at four times the resolution, kept where a whole 3 x 3 block of pixels agrees."""
    scale = SUBSAMPLES
    size = (camera.cols * scale, camera.rows * scale)
    canvas = Image.new("L", size, CLASSES.index("ground"))
    draw = ImageDraw.Draw(canvas)

    def fill(points: NDArray[np.float64], value: int) -> None:
        draw.polygon([(float(x) * scale, float(y) * scale) for x, y in points], fill=value)

    def stroke(line: Mapping[str, Any], value: int) -> None:
        path = line.get("points_m") or [line["start_m"], line["end_m"]]
        ring = camera.project(np.array([[x, y, 0.0] for x, y in path]))[0] * scale
        width = max(1, round(line["width_m"] / camera.gsd_m * scale))
        # a narrow line is mixed with what it crosses: certain only where it is wide
        wide = line["width_m"] >= 3 * camera.gsd_m
        points = [(float(x), float(y)) for x, y in ring]
        draw.line(points, fill=value if wide else _SKIP, width=width, joint="curve")

    ground = document["materials"][document["ground"]["material"]]
    for layer in ground["layers"]:
        name = layer.get("semantic_class")
        if name is None:
            continue
        value = CLASSES.index(name) if layer.get("coverage", 1.0) >= 1.0 else _SKIP
        for line in layer.get("strokes", []):
            if line["type"] in ("segment", "polyline"):
                stroke(line, value)
        for mask in layer.get("masks", []):
            for area in mask.get("areas", []):
                ring = np.array([[x, y, 0.0] for x, y in area["outer_m"]])
                fill(camera.project(ring)[0], value)
    files, loaded = AssetFiles(work), {}
    triangles: list[tuple[float, NDArray[np.float64], int]] = []
    for name, obj in scene.objects.items():
        mesh, size_m = labels._mesh(scene, name, files, loaded)
        t = obj.transform
        matrix = transform_matrix(t.translation_m, t.rotation_deg, t.scale)
        matrix[:, :3] *= size_m
        placed = mesh.vertices @ matrix[:, :3].T + matrix[:, 3]
        corners = camera.project(placed)[0][mesh.faces]
        value = labels._ALIASES.get(obj.semantic_class, obj.semantic_class)
        # leaf cards have gaps: a tree model's own pixels are not certain
        leafy = value == "tree" and obj.geometry.type == "mesh"
        low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
        if high[0] < 0 or high[1] < 0 or low[0] > camera.cols or low[1] > camera.rows:
            continue
        heights = placed[mesh.faces][:, :, 2].mean(axis=1)
        number = _SKIP if leafy else CLASSES.index(value)
        triangles += [(float(z), c, number) for z, c in zip(heights, corners, strict=True)]
    for _, corners, value in sorted(triangles, key=lambda item: item[0]):
        fill(corners, value)
    fine = np.asarray(canvas)
    blocks = fine.reshape(camera.rows, scale, camera.cols, scale).transpose(0, 2, 1, 3)
    low, high = blocks.min(axis=(2, 3)), blocks.max(axis=(2, 3))
    pure = np.where(low == high, low, _SKIP).astype(np.int16)
    around = np.pad(pure, 1, constant_values=_SKIP)
    agree = np.ones(pure.shape, bool)
    for dr in range(3):
        for dc in range(3):
            agree &= around[dr : dr + camera.rows, dc : dc + camera.cols] == pure
    return np.where(agree, pure, _SKIP).astype(np.uint8)


def _instances(scene: SceneSpec, instance: NDArray[Any]) -> set[int]:
    present = set(np.unique(instance).tolist())
    return {
        o.instance_id
        for o in scene.objects.values()
        if o.semantic_class in INSTANCE_CLASSES and o.instance_id in present
    }


def test_wp213k_class_map_agrees_with_the_scene_and_instances_with_what_is_visible(
    tmp_path: Path,
) -> None:
    spec = _spec()
    draw = _standard(draw_scene(spec, 0))
    found: dict[str, list[tuple[int, bool]]] = {}
    windows = list(WINDOWS)
    library = AssetLibrary.open([LIBRARY or ""])
    tanks = [
        o
        for o in scene_documents(spec, draw, library).scene["objects"].values()
        if o["semantic_class"] == "tank"
    ]
    if tanks:
        windows.append(tuple(tanks[0]["transform"]["translation_m"][:2]))
    for number, centre in enumerate(windows):
        work = tmp_path / f"w{number}"
        documents, chip, out = _render(spec, draw, centre, work)
        scene = SceneSpec.model_validate(documents.scene)
        place = documents.run["acquisition"]
        camera = Camera(
            CHIP_PX, CHIP_PX, chip["gsd_m"], 2000.0, 0.0, place["view_azimuth_deg"],
            heading_deg=place["image_top_azimuth_deg"], target_m=(*centre, 0.0),
        )  # fmt: skip
        expected = _expected(scene, documents.scene, work, camera)
        with Image.open(out / "mask_class.png") as picture:
            classes = np.asarray(picture)
        for value in np.unique(expected[expected != _SKIP]):
            where = expected == value
            found.setdefault(CLASSES[value], []).extend(
                (number, bool(ok)) for ok in (classes[where] == value)
            )
        with Image.open(out / "mask_instance.png") as picture:
            instance = np.asarray(picture)
        annotated = json.loads((out / "annotations.json").read_text())["annotations"]
        assert {a["instance_id"] for a in annotated} == _instances(scene, instance)
        assert chip["instances"] == len(annotated)
    rng = np.random.default_rng(1)
    wrong = {}
    checked = {}
    for name, points in sorted(found.items()):
        if name in _THIN or len(points) < POINTS:
            continue
        chosen = rng.choice(len(points), POINTS, replace=False)
        checked[name] = len(points)
        wrong[name] = sum(not points[i][1] for i in chosen)
    share = {n: round(float(np.mean([ok for _, ok in found[n]])), 4) for n in checked}
    print(  # noqa: T201 - reported with pytest -s
        "certain pixels by class", checked
    )
    print("agreeing share of all certain pixels", share)  # noqa: T201
    assert {"water", "ground", "road", "container", "ship", "crane", "truck", "vehicle",
            "building"} <= set(checked)  # fmt: skip
    assert wrong == dict.fromkeys(wrong, 0), share


def test_wp213k_the_same_request_gives_the_same_values(tmp_path: Path) -> None:
    spec = _spec(sensor={"altitude_m": 2000, "chip_px": 64})
    draw = _standard(draw_scene(spec, 1))
    first = _render(spec, draw, (0.0, 0.0), tmp_path / "a")[1]
    second = _render(spec, draw, (0.0, 0.0), tmp_path / "b")[1]
    assert first["sha256_of_values"] == second["sha256_of_values"]


def test_wp213k_mixed_pixels_at_5_m_carry_fractions_that_sum_to_one(tmp_path: Path) -> None:
    spec = _spec(
        view={"gsd_m": {"min": 5, "max": 5}, "off_nadir_deg": {"min": 0, "max": 0}},
        sensor={"altitude_m": 10_000, "chip_px": 64},
    )
    draw = _standard(draw_scene(spec, 0))
    out = _render(spec, draw, (0.0, 0.0), tmp_path / "far")[2]
    abundance = np.load(out / "abundance.npy")
    total = abundance.sum(axis=2, dtype=np.float64)
    np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-6)
    mixed = (abundance.max(axis=2) < 0.9).mean()
    print(  # noqa: T201 - reported with pytest -s
        "share of mixed pixels", round(float(mixed), 3)
    )
    assert mixed > 0.1
