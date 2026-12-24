"""WP-2.11h: a chip's labels from one pass over its mask, numbered by what the chip shows."""

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from tests.factory import test_chip as hand
from tests.factory.fake_run import _box_glb, fake_render
from tests.scene.recipes.fake_library import make_library
from tests.services.test_datasets import small

from orss.factory import labels
from orss.factory.assemble import split_annotations
from orss.factory.checks import (
    chip_problems,
    damaged_files,
    file_digests,
    hash_record,
    value_digest,
)
from orss.factory.chip import CHIP_FORMAT_VERSION, _annotation, export_chip
from orss.factory.documents import scene_documents
from orss.factory.draws import draw_scene
from orss.factory.labels import VehicleLabel
from orss.render.camera import Camera
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.spec.models import SceneSpec
from orss.services.datasets import build_dataset

HASH = "sha256:" + "0" * 64


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path_factory.mktemp("lib") / "library")])


def _export(folder: Path, image_id: int = 7, **car: Any) -> tuple[Path, dict[str, Any]]:
    instance = car.get("instance_id", 1)
    run = hand._run(
        folder / "run",
        instance_value=instance,
        labels={"instance_mask": {"0": "ground", str(instance): "car"}},
    )
    out = folder / "out"
    found = export_chip(
        run, hand._scene(**car), hand.SENSOR, folder, out, f"{image_id:05d}",
        {"split": "val"}, image_id=image_id, input_hash=HASH,
    )  # fmt: skip
    return out, found


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


# -- criterion 1: the mini dataset -----------------------------------------------------


def _loop_labels(mask: NDArray[Any], wanted: list[int]) -> dict[int, tuple[Any, ...]]:
    """Box, area and run lengths as they were made before: the whole mask for each object."""
    found = {}
    for instance in wanted:
        chosen = mask == instance
        rows, columns = np.flatnonzero(chosen.any(axis=1)), np.flatnonzero(chosen.any(axis=0))
        if not rows.size:
            continue
        box = (
            int(columns[0]),
            int(rows[0]),
            int(columns[-1] - columns[0] + 1),
            int(rows[-1] - rows[0] + 1),
        )
        found[instance] = (box, int(chosen.sum()), labels.uncompressed_rle(chosen))
    return found


def test_wp211h_c1_labels_of_the_mini_dataset_s_scenes_equal_a_loop(
    tmp_path: Path, library: AssetLibrary
) -> None:
    spec = small(20)
    camera = Camera(128, 128, 0.3, 120.0)
    annotated = 0
    for index in range(spec.count):
        documents = scene_documents(spec, draw_scene(spec, index), library)
        work = tmp_path / str(index)
        work.mkdir()
        install_assets(documents.scene, library, work)
        for path in (work / "assets").rglob("*.glb"):
            path.write_bytes(_box_glb())
        scene = SceneSpec.model_validate(documents.scene)
        # every object stamped where the camera sees its middle, later ones over earlier
        mask = np.zeros((128, 128), np.int32)
        for obj in scene.objects.values():
            (column, row), _ = camera.project(np.array(obj.transform.translation_m))
            column, row = int(column), int(row)
            if obj.instance_id and -4 < row < 132 and -4 < column < 132:
                mask[max(row - 3, 0) : row + 4, max(column - 2, 0) : column + 3] = obj.instance_id
        wanted = {
            o.instance_id
            for o in scene.objects.values()
            if o.semantic_class in labels.INSTANCE_CLASSES
        }
        oracle = _loop_labels(mask, sorted(wanted))
        found = labels.vehicle_labels(mask, scene, work, camera)
        assert [v.instance_id for v in found] == list(oracle)
        for label in found:
            box, area, rle = oracle[label.instance_id]
            assert (label.bbox, label.visible_px, label.segmentation) == (box, area, rle)
        annotated += len(found)
    assert annotated > 100  # the scenes have vehicles to get wrong


# -- criterion 2: the chip's own numbers -----------------------------------------------


def test_wp211h_c2_a_chip_numbers_what_it_shows_and_says_what_each_is(tmp_path: Path) -> None:
    out, facts = _export(tmp_path, instance_id=70_000)  # above 16 bits: refused before
    mask = np.asarray(Image.open(out / "mask_instance.png"))
    assert sorted(set(mask.ravel().tolist())) == [0, 1]
    assert np.array_equal(mask == 1, hand.MASK)
    with (out / "instances.csv").open(newline="") as table:
        assert list(csv.reader(table)) == [
            ["number", "instance_id", "name", "class", "pixels"],
            ["1", "70000", "car", "vehicle", str(int(hand.MASK.sum()))],
        ]
    (annotation,) = _json(out / "annotations.json")["annotations"]
    assert (annotation["instance_id"], annotation["scene_instance_id"]) == (1, 70_000)
    assert annotation["id"] == 7 * 65536 + 1
    assert (facts["format_version"], facts["seen_instances"]) == (CHIP_FORMAT_VERSION, 1)
    assert chip_problems(out) == []


def test_wp211h_c2_the_table_is_hashed_and_checked(tmp_path: Path) -> None:
    out, _ = _export(tmp_path)
    hash_record(out).write_text(json.dumps(file_digests(out)))
    assert damaged_files(out) == []
    table = out / "instances.csv"
    table.write_text(table.read_text().replace(",car,", ",van,"))
    assert damaged_files(out) == ["instances.csv"]
    assert chip_problems(out) == ["annotation car: instances.csv says otherwise"]
    table.unlink()
    assert damaged_files(out) == ["instances.csv"]
    assert any("cannot be read" in p for p in chip_problems(out))


def test_wp217i_a_table_the_csv_reader_refuses_is_reported(tmp_path: Path) -> None:
    out, _ = _export(tmp_path)
    assert chip_problems(out) == []
    table = out / "instances.csv"
    table.write_text(table.read_text().replace(",car,", "," + "x" * 200_000 + ","))
    (said,) = chip_problems(out)
    assert said.startswith("a file cannot be read: Error:")


def _as_before(out: Path, scene_ids: Mapping[int, int]) -> None:
    """The chip as the code before wrote it: the scene's ids in the mask, no table."""
    mask = np.asarray(Image.open(out / "mask_instance.png"))
    old = mask.copy()
    for number, instance in scene_ids.items():
        old[mask == number] = instance
    Image.fromarray(old).save(out / "mask_instance.png")
    chip = _json(out / "chip.json")
    del chip["format_version"], chip["seen_instances"]
    chip["sha256_of_values"]["mask_instance"] = value_digest(old)
    (out / "chip.json").write_text(json.dumps(chip))
    coco = _json(out / "annotations.json")
    for annotation in coco["annotations"]:
        instance = annotation.pop("scene_instance_id")
        annotation["instance_id"] = instance
        annotation["id"] = chip["image_id"] * 65536 + instance
    (out / "annotations.json").write_text(json.dumps(coco))
    (out / "instances.csv").unlink()


def test_wp211h_c2_a_chip_of_before_is_still_read(tmp_path: Path) -> None:
    out, _ = _export(tmp_path, instance_id=9)
    _as_before(out, {1: 9})
    assert chip_problems(out) == []
    assert sorted(file_digests(out)) == [
        "ATTRIBUTION.md",
        "annotations.json",
        "attributions.json",
        "chip.json",
    ]


# -- criterion 3: COCO ids -------------------------------------------------------------


def _label(instance: int) -> VehicleLabel:
    rle = {"size": [1, 1], "counts": [0, 1]}
    return VehicleLabel(instance, "x", (0, 0, 1, 1), rle, 1, 1.0, 1.0, False, True)


def test_wp211h_c3_ids_never_collide_and_stay_when_a_set_grows(tmp_path: Path) -> None:
    rng = np.random.default_rng(211)
    for trial in range(150):
        count = int(rng.integers(1, 7))
        # scene ids far above 16 bits, of which image_id * 65536 + id would collide
        shown = [
            sorted(set(rng.choice([1, 2, 65_537, 131_073, 2**31 - 1], rng.integers(1, 5))))
            for _ in range(count)
        ]
        splits = [str(s) for s in rng.choice(["train", "val", "test"], count)]
        sets = []
        for size in (count, count + int(rng.integers(1, 4))):
            chips = {}
            for i in range(size):
                folder = tmp_path / f"{trial}-{size}-{i}"
                folder.mkdir()
                ids = shown[i] if i < count else [1, 2]
                annotations = [
                    _annotation(_label(int(v)), i, n, None, None) for n, v in enumerate(ids, 1)
                ]
                split = splits[i] if i < count else "train"
                (folder / "chip.json").write_text(json.dumps({"split": split}))
                (folder / "annotations.json").write_text(
                    json.dumps(
                        {"images": [{"id": i, "file_name": "a"}], "annotations": annotations}
                    )
                )
                chips[f"{i:05d}"] = folder
            found = [
                (a["image_id"], a["scene_instance_id"], a["id"])
                for coco in split_annotations(chips).values()
                for a in coco["annotations"]
            ]
            assert len({i for *_, i in found}) == len(found)
            sets.append(set(found))
        assert sets[0] <= sets[1]


def test_wp211h_c3_a_built_set_keeps_its_ids_when_enlarged(
    tmp_path: Path, library: AssetLibrary
) -> None:
    ids = []
    for count in (4, 9):  # the second reuses the first's cache
        out = tmp_path / str(count)
        build_dataset(
            small(count), out, library=library, cache=tmp_path / "cache", render=fake_render
        )
        found = {
            (a["image_id"], a["instance_id"]): a["id"]
            for path in (out / "annotations").glob("*.json")
            for a in _json(path)["annotations"]
        }
        assert len(set(found.values())) == len(found)
        ids.append(found)
    assert ids[0]
    assert ids[0].items() <= ids[1].items()


# -- criterion 6: the scene outside the image ------------------------------------------


def test_wp211h_c6_objects_outside_the_image_cost_next_to_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # work is counted, not timed (wp217i): a busy computer cannot fail it
    flat = {"type": "plane", "size_m": [1.0, 1.0]}

    class Counted(dict[str, Any]):
        visits = 0

        def _walk(self, things: Iterable[Any]) -> Iterator[Any]:
            for thing in things:
                Counted.visits += 1
                yield thing

        def items(self) -> Any:
            return self._walk(super().items())

        def values(self) -> Any:
            return self._walk(super().values())

        def __iter__(self) -> Iterator[str]:
            return self._walk(super().__iter__())

    meshed: list[str] = []
    real = labels._mesh

    def mesh(scene: SceneSpec, name: str, *rest: Any) -> Any:
        meshed.append(name)
        return real(scene, name, *rest)

    monkeypatch.setattr(labels, "_mesh", mesh)
    mask = np.zeros((64, 64), np.int32)
    mask[:20, :20] = np.arange(400).reshape(20, 20) % 20 + 1
    camera = Camera(64, 64, 0.2, 100.0)
    for outside in (0, 4_900):
        base = hand._scene().model_dump(mode="json", by_alias=True, exclude_unset=True)
        base["objects"] = {
            f"o{i}": {
                "semantic_class": "vehicle",
                "instance_id": i,
                "material": "m",
                "geometry": flat,
                "transform": {"translation_m": [0.0 if i <= 20 else 500.0, 0.0, 0.001]},
            }
            for i in range(1, 21 + outside)
        }
        one = SceneSpec.model_validate(base)
        one = one.model_copy(update={"objects": Counted(one.objects)})
        meshed.clear()
        Counted.visits = 0
        assert len(labels.vehicle_labels(mask, one, tmp_path, camera)) == 20
        assert sorted(meshed) == sorted(f"o{i}" for i in range(1, 21))  # the seen ones only
        # one pass for the names and one in silhouettes, not one for each object seen
        assert 0 < Counted.visits <= 2 * len(one.objects)


def test_wp211h_c1_the_checks_accept_run_lengths_written_another_way(tmp_path: Path) -> None:
    out, _ = _export(tmp_path)
    coco = _json(out / "annotations.json")
    counts = coco["annotations"][0]["segmentation"]["counts"]
    coco["annotations"][0]["segmentation"]["counts"] = [*counts, 0]
    (out / "annotations.json").write_text(json.dumps(coco))
    assert chip_problems(out) == []


def test_wp211h_c2_scattered_copies_are_annotated_and_listed(tmp_path: Path) -> None:
    scene = hand._scene().model_dump(mode="json", by_alias=True, exclude_unset=True)
    scene["scatter"] = {
        "vans": {
            "count": 1,
            "region": {"type": "rectangle", "center_m": [20, 20], "size_m": [4, 4]},
            "choices": [
                {
                    "geometry": {"type": "box", "size_m": [1.0, 1.0, 1.0]},
                    "material": "m",
                    "semantic_class": "vehicle",
                }
            ],
        }
    }
    run = hand._run(
        tmp_path / "run",
        instance_value=2,  # the copy: numbered after the scene's own car
        labels={"instance_mask": {"0": "ground", "1": "car", "2": "vans-0001"}},
    )
    out = tmp_path / "out"
    export_chip(
        run, SceneSpec.model_validate(scene), hand.SENSOR, tmp_path, out, "00000",
        {"split": "val"}, input_hash=HASH,
    )  # fmt: skip
    (annotation,) = _json(out / "annotations.json")["annotations"]
    assert (annotation["name"], annotation["scene_instance_id"]) == ("vans-0001", 2)
    assert (out / "instances.csv").read_text().splitlines()[1].startswith("1,2,vans-0001,vehicle,")
    assert chip_problems(out) == []
