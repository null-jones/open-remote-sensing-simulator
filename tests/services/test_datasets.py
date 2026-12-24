"""WP-2.7 P4: building, resuming and checking a dataset, with a stand-in renderer."""

import json
import os
import shutil
import sys
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from PIL import Image
from tests.factory.fake_run import fake_render
from tests.factory.test_draws import dataset
from tests.scene.recipes.fake_library import make_library
from typer.testing import CliRunner

from orss import rust_core
from orss.cli import main as cli_main
from orss.cli.main import build_app
from orss.errors import OrssError
from orss.factory.assemble import CARD_NAME, _blur_line, _quality
from orss.factory.checks import noise_problems, read_png, set_report
from orss.factory.noise import REGIONS
from orss.factory.spec import ChipSensor, DatasetSpec
from orss.scene.recipes.assets import AssetLibrary
from orss.services import datasets
from orss.services.dataset_jobs import _samples_needed, _verdict
from orss.services.datasets import (
    build_dataset,
    check_dataset,
    dataset_chip,
    plan_dataset,
)

HELD = ("hatchback_supermini",)
_POSIX_SIGNALS = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signals")
# read before the fixture that hides the variables from every test
REAL_LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY")
REAL_SPECTRA = os.environ.get("ORSS_OPENSPECLIB_DIR")
REAL_PACK = os.environ.get("ORSS_MATERIAL_PACK")


def small(count: int = 20, **fields: Any) -> DatasetSpec:
    fields.setdefault("held_out_assets", HELD)
    return dataset(count=count, sensor={"chip_px": 32}, **fields)


def noise_chip(recipe: str, **regions: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    """A chip's record as far as the noise rule reads it."""
    none = next(iter(regions.values()))[1]
    noise = {name: {"pixels": 0, "bands": none} for name in REGIONS}
    for name, (pixels, bands) in regions.items():
        noise[name] = {"pixels": pixels, "bands": bands}
    return {"recipe": recipe, "noise": noise}


@pytest.fixture(autouse=True, scope="module")
def no_real_spectra() -> Iterator[None]:
    """A developer's spectra must not make these tests build the real material pack; the
    external test sets the folder itself."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
        patch.delenv("ORSS_MATERIAL_PACK", raising=False)
        yield


def refuses(*_: object, **__: object) -> Any:
    raise AssertionError("the renderer must not be called")


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> AssetLibrary:
    return AssetLibrary.open([make_library(tmp_path_factory.mktemp("lib") / "library")])


@pytest.fixture(scope="module")
def built(
    tmp_path_factory: pytest.TempPathFactory, library: AssetLibrary
) -> tuple[Path, Path, datasets.BuildReport, list[str]]:
    folder = tmp_path_factory.mktemp("built")
    said: list[str] = []
    report = build_dataset(
        small(),
        folder / "out",
        library=library,
        cache=folder / "cache",
        render=fake_render,
        progress=lambda _, message: said.append(message),
    )
    return folder / "out", folder / "cache", report, said


def test_wp27_p4_a_build_writes_a_complete_checked_dataset(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
) -> None:
    out, _, report, said = built
    assert (report.chips, report.reused, report.failed, report.complete) == (20, 0, 0, True)
    assert report.fails == ()
    assert report.ok
    assert report.release == ()
    assert sorted(p.name for p in out.iterdir()) == [
        "README.md",
        "annotations",
        "check.json",
        "chips",
        "contact_sheet.png",
        "dataset.json",
        "dataset.yaml",
        "failures.jsonl",
        "manifest.jsonl",
    ]
    assert len(list((out / "chips").iterdir())) == 20
    assert not (out / "failures.jsonl").read_text()
    assert any(m.startswith("from the first two chips: about") for m in said)
    assert check_dataset(out) == json.loads((out / "check.json").read_text())


def test_wp27_p4_the_annotations_load_with_a_plain_json_reader(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
) -> None:
    out, *_ = built
    manifest = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert [m["id"] for m in manifest] == [f"{i:05d}" for i in range(20)]
    images: list[int] = []
    annotations: list[int] = []
    for split in ("train", "val", "test", "test_assets"):
        coco = json.loads((out / "annotations" / f"{split}.json").read_text())
        names = ["vehicle", "container", "ship", "crane", "truck"]
        assert coco["categories"] == [{"id": i, "name": n} for i, n in enumerate(names, 1)]
        here = {i["id"] for i in coco["images"]}
        assert here == {int(m["id"]) for m in manifest if m["split"] == split}
        for image in coco["images"]:
            assert (out / image["file_name"]).is_file()
        assert all(a["image_id"] in here for a in coco["annotations"])
        images += sorted(here)
        annotations += [a["id"] for a in coco["annotations"]]
        models = {a["asset_id"] for a in coco["annotations"]}
        if split == "test_assets":
            assert models == set(HELD)
        else:
            assert not models & set(HELD)
    assert sorted(images) == list(range(20))
    assert len(set(annotations)) == len(annotations) > 0


def test_wp27_p4_the_card_credits_and_states_limits(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
) -> None:
    out, *_ = built
    text = (out / CARD_NAME).read_text()
    for words in (
        "The set is complete.",
        "A car by Someone, CC0-1.0, https://example.org/car",
        "A fake collection's notice.",
        "illustrative_asphalt",
        "not unseen layouts",
        "Nothing beyond the site",
        "Held-out vehicle models (test_assets only): hatchback_supermini.",
    ):
        assert words in text
    assert "**Not for release:** the renderer" not in text  # its inputs are the only limit
    assert "A notice nobody owes." not in text
    assert "* A made-up spectrum. Licence: CC0-1.0. Spectra: used:1, used:2." in text
    assert text.count("A made-up spectrum.") == 1
    assert "Samples per pixel: car_park " in text
    assert "| car park | sunlit ground |" in text
    assert "No spectrum was completed by estimate." in text
    assert "A detector trained on these chips is untested on real images." in text
    assert "Sun spectrum: " in text
    assert "Renderer: " in text
    assert "Material pack: none." in text
    assert "1 chips" not in text
    assert (out / "chips" / "00000" / "ATTRIBUTION.md").is_file()
    with Image.open(out / "contact_sheet.png") as sheet:
        assert sheet.size == (5 * 256, 4 * 256)  # 32 px chips, enlarged
    numbers = json.loads((out / "check.json").read_text())
    train = numbers["splits"]["train"]
    assert train["chips"] == 14
    assert sum(train["surface_share"].values()) == pytest.approx(1.0, abs=1e-3)
    # half the grass of the stand-in is grass_lush
    assert train["green_grass_share"] == pytest.approx(0.5, abs=1e-3)
    assert numbers["drawn"]["gsd_m"][0] >= 0.10


def test_wp27_p4_a_second_build_takes_every_chip_from_the_cache(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
    library: AssetLibrary,
    tmp_path: Path,
) -> None:
    out, cache, *_ = built
    again = build_dataset(small(), tmp_path / "again", library=library, cache=cache, render=refuses)
    assert (again.chips, again.reused) == (20, 20)
    assert (tmp_path / "again" / "manifest.jsonl").read_text() == (
        out / "manifest.jsonl"
    ).read_text()


def test_wp27_p4_more_chips_render_only_the_new_ones(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
    library: AssetLibrary,
    tmp_path: Path,
) -> None:
    _, cache, *_ = built
    rendered = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        rendered.append(args[0].run["seed"])
        return fake_render(*args, **kwargs)

    report = build_dataset(
        small(22), tmp_path / "more", library=library, cache=cache, render=counting
    )
    assert (report.chips, report.reused, len(rendered)) == (22, 20, 2)


def test_wp27_p4_another_document_does_not_reuse_chips(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
    library: AssetLibrary,
    tmp_path: Path,
) -> None:
    _, cache, *_ = built
    report = build_dataset(
        small(2, seed=4321), tmp_path / "other", library=library, cache=cache, render=fake_render
    )
    assert report.reused == 0


def test_wp27_p4_one_chip_alone_is_that_chip_of_a_build(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
    library: AssetLibrary,
    tmp_path: Path,
) -> None:
    out, *_ = built
    chip = dataset_chip(small(), 7, tmp_path / "seven", library=library, render=fake_render)
    facts = json.loads((chip / "chip.json").read_text())
    whole = json.loads((out / "chips" / "00007" / "chip.json").read_text())
    assert facts["sha256_of_values"] == whole["sha256_of_values"]
    with pytest.raises(OrssError, match="already exists"):
        dataset_chip(small(), 7, chip, library=library, render=refuses)


def failing(indices: set[int], spec: DatasetSpec) -> Callable[..., Any]:
    from orss.factory.draws import draw_scene

    seeds = {draw_scene(spec, i).render_seed for i in indices}

    def render(documents: Any, work: Path, **kwargs: Any) -> Any:
        if documents.run["seed"] in seeds:
            raise OrssError("the scene would not render")
        return fake_render(documents, work, **kwargs)

    return render


def test_wp27_p4_a_failed_chip_is_recorded_and_the_rest_are_made(tmp_path: Path) -> None:
    spec = small()
    report = build_dataset(
        spec, tmp_path / "out", cache=tmp_path / "cache", render=failing({1}, spec)
    )
    assert (report.chips, report.failed, report.complete, report.ok) == (19, 1, False, False)
    (line,) = (tmp_path / "out" / "failures.jsonl").read_text().splitlines()
    failure = json.loads(line)
    assert (failure["scene"], failure["dataset_seed"]) == (1, 1234)
    assert failure["error"] == "OrssError: the scene would not render"
    assert "**This set is not complete.**" in (tmp_path / "out" / CARD_NAME).read_text()
    assert not list((tmp_path / "cache").rglob(".work-*"))


def test_wp27_p4_more_than_a_tenth_failed_stops_the_build(tmp_path: Path) -> None:
    spec = small()
    report = build_dataset(
        spec, tmp_path / "out", cache=tmp_path / "cache", render=failing(set(range(20)), spec)
    )
    # 2 of 20 are a tenth; the third is more
    assert (report.chips, report.failed, report.complete) == (0, 3, False)


class StopError(Exception):
    pass


@pytest.mark.parametrize("inside", [False, True])
def test_wp27_p4_a_stopped_build_keeps_its_chips_and_resumes(tmp_path: Path, inside: bool) -> None:
    made: list[int] = []

    def cancel() -> None:
        if len(made) == 2:
            raise StopError

    def render(documents: Any, work: Path, **kwargs: Any) -> Any:
        if inside:
            kwargs["check_cancelled"]()  # as the run does between tiles
        made.append(1)
        return fake_render(documents, work, **kwargs)

    with pytest.raises(StopError):
        build_dataset(
            small(4),
            tmp_path / "out",
            cache=tmp_path / "cache",
            render=render,
            check_cancelled=cancel,
        )
    assert not (tmp_path / "out").exists()
    report = build_dataset(small(4), tmp_path / "out", cache=tmp_path / "cache", render=fake_render)
    assert (report.chips, report.reused) == (4, 2)


def test_wp27_p4_a_disk_too_small_is_refused_with_the_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = shutil.disk_usage(tmp_path)._replace(free=1_000_000)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage)
    with pytest.raises(
        OrssError, match=r"100 chips to render need about 1\.19 GB .* 0\.00 GB free"
    ):
        build_dataset(
            dataset(count=100), tmp_path / "out", cache=tmp_path / "cache", render=refuses
        )


def test_wp27_p4_a_folder_with_something_in_it_is_refused(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "mine.txt").write_text("keep me")
    with pytest.raises(OrssError, match="not empty"):
        build_dataset(small(), tmp_path / "out", cache=tmp_path / "cache", render=refuses)
    assert (tmp_path / "out" / "mine.txt").read_text() == "keep me"


def test_wp27_p4_an_empty_folder_will_do(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    report = build_dataset(small(2), tmp_path / "out", cache=tmp_path / "c", render=fake_render)
    assert report.chips == 2


def test_wp27_p4_noise_above_half_the_sensor_s_keeps_a_set_from_release(tmp_path: Path) -> None:
    report = build_dataset(
        small(2),
        tmp_path / "out",
        cache=tmp_path / "cache",
        render=partial(fake_render, noise=0.5),
    )
    assert report.ok  # the set is made; only its release is held back
    assert len(report.release) == 2 * 5 + len(
        [x for x in report.release if "shadowed" in x or "vehicles" in x]
    )
    text = (tmp_path / "out" / CARD_NAME).read_text()
    assert "Not for release:** the renderer's noise is above 0.85 of the sensor's in 2 of 2" in text
    checked = cli("check", str(tmp_path / "out"))
    assert (
        "not for release: the renderer's noise is above 0.85 of the sensor's in 2 of 2"
        in checked.output
    )


def _copy(out: Path, tmp_path: Path) -> dict[str, Path]:
    shutil.copytree(out / "chips", tmp_path / "chips")
    return {p.name: p for p in sorted((tmp_path / "chips").iterdir())}


def _edit(chip: Path, **changes: Any) -> None:
    facts = json.loads((chip / "chip.json").read_text())
    facts.update(changes)
    (chip / "chip.json").write_text(json.dumps(facts))


def test_wp27_p4_the_set_checks_find_what_is_wrong(
    built: tuple[Path, Path, datasets.BuildReport, list[str]], tmp_path: Path
) -> None:
    out, *_ = built
    chips = _copy(out, tmp_path)
    facts = {k: json.loads((v / "chip.json").read_text()) for k, v in chips.items()}
    assert set_report(small(), chips)["fails"] == []
    of = {s: [k for k, f in facts.items() if f["split"] == s] for s in ("train", "test_assets")}
    park = [k for k in of["train"] if facts[k]["recipe"] == "car_park"]
    # a train chip that says it is in val: its site is now in two splits
    _edit(chips[park[0]], split="val")
    fails = set_report(small(), chips)["fails"]
    assert any("is in the splits train, val" in f for f in fails)
    _edit(chips[park[0]], split="train")
    # a test_assets chip in train: a held-out model is trained on
    _edit(chips[of["test_assets"][0]], split="train")
    fails = set_report(small(), chips)["fails"]
    assert any("held-out model hatchback_supermini in train" in f for f in fails)
    _edit(chips[of["test_assets"][0]], split="test_assets")
    _edit(chips[park[0]], split="test_assets")
    fails = set_report(small(), chips)["fails"]
    assert any("of training in test_assets" in f for f in fails)
    _edit(chips[park[0]], split="train")
    # the same picture twice, one turned, in different splits
    picture = read_png(chips["00000"] / "rgb.png")
    Image.fromarray(np.rot90(picture)).save(chips["00001"] / "rgb.png")
    assert "00000 and 00001 are the same picture" in set_report(small(), chips)["fails"]


@pytest.mark.parametrize(
    ("spoil", "says"),
    [
        (lambda c: (c / "image.tif").unlink(), "cannot be read"),
        (lambda c: tifffile.imwrite(c / "image.tif", np.zeros((32, 32, 5), np.float32),
                                    photometric="minisblack", planarconfig="contig"),
         "constant"),
        (lambda c: tifffile.imwrite(c / "radiance.tif", np.full((32, 32, 5), np.nan, np.float32),
                                    photometric="minisblack", planarconfig="contig"),
         "radiance has values that are not finite"),
        (lambda c: np.save(c / "abundance.npy", np.zeros((8, 8, 8))), "abundance has size"),
        (lambda c: Image.fromarray(np.full((32, 32), 99, np.uint8)).save(c / "mask_class.png"),
         "mask_class has ids that name nothing"),
        (lambda c: Image.fromarray(np.zeros((32, 32), np.uint16)).save(c / "mask_instance.png"),
         "does not match mask_instance"),
    ],
)  # fmt: skip
def test_wp27_p4_the_chip_checks_find_what_is_wrong(
    built: tuple[Path, Path, datasets.BuildReport, list[str]],
    tmp_path: Path,
    spoil: Callable[[Path], object],
    says: str,
) -> None:
    out, *_ = built
    chips = _copy(out, tmp_path)
    facts = {k: json.loads((v / "chip.json").read_text()) for k, v in chips.items()}
    with_car = next(k for k, f in facts.items() if f["vehicles"])
    spoil(chips[with_car])
    fails = set_report(small(), chips)["fails"]
    assert any(f.startswith(f"{with_car}: ") and says in f for f in fails), fails


def test_wp27_p4_a_folder_that_is_no_dataset_is_refused(tmp_path: Path) -> None:
    with pytest.raises(OrssError, match="not a dataset"):
        check_dataset(tmp_path)


def test_wp27_p4_a_plan_says_what_a_build_would_make(library: AssetLibrary) -> None:
    plan = plan_dataset(dataset(held_out_assets=HELD), library)
    assert plan.count == 100
    assert plan.splits == {"test": 10, "test_assets": 10, "train": 70, "val": 10}
    assert sum(plan.recipes.values()) == 100
    assert plan.bytes == 100 * (256 * 256 * 90 + 30_000)
    assert plan.held_out_assets == HELD


def cli(*args: str) -> Any:
    return CliRunner().invoke(build_app(), ["dataset", *args])


def test_wp27_p4_the_command_plans_builds_checks_and_renders_one(
    tmp_path: Path, library: AssetLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(datasets, "render_scene", fake_render)
    monkeypatch.setenv("ORSS_DATASET_BUILD_PROCESS", "1")  # build in this process
    for name in ("ORSS_ASSET_LIBRARY", "ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR"):
        monkeypatch.delenv(name, raising=False)
    document = tmp_path / "dataset.yaml"
    document.write_text(
        "{kind: dataset, schema_version: 0, seed: 5, count: 3, sensor: {chip_px: 32}}"
    )
    planned = cli("plan", str(document))
    assert planned.exit_code == 0, planned.output
    assert "3 chips" in planned.output
    cache = str(tmp_path / "cache")
    made = cli("build", str(document), "--out", str(tmp_path / "out"), "--cache", cache)
    assert made.exit_code == 0, made.output
    assert "3 chips in" in made.output
    checked = cli("check", str(tmp_path / "out"))
    assert checked.exit_code == 0, checked.output
    assert "complete" in checked.output
    assert json.loads(cli("check", str(tmp_path / "out"), "--json").stdout)["chips"] == 3
    one = cli("chip", str(document), "--index", "1", "--out", str(tmp_path / "one"))
    assert one.exit_code == 0, one.output
    assert (tmp_path / "one" / "chip.json").is_file()
    again = cli("build", str(document), "--out", str(tmp_path / "out"), "--cache", cache)
    assert again.exit_code == 1
    assert "not empty" in again.output


def test_wp27_p4_the_command_exits_1_for_a_wrong_document(tmp_path: Path) -> None:
    document = tmp_path / "dataset.yaml"
    document.write_text("{kind: dataset, schema_version: 0, seed: 5, count: -1}")
    found = cli("plan", str(document))
    assert found.exit_code == 1
    assert "count" in found.output
    assert cli("plan", str(tmp_path / "missing.yaml")).exit_code == 2


@pytest.mark.parametrize("link", [False, True])
def test_wp27_p4_the_chips_are_copies_unless_links_are_asked(tmp_path: Path, link: bool) -> None:
    cache = tmp_path / "cache"
    build_dataset(small(2), tmp_path / "out", cache=cache, link=link, render=fake_render)
    (kept,) = cache.glob("*/00000/image.tif")
    ours = tmp_path / "out" / "chips" / "00000" / "image.tif"
    assert ours.samefile(kept) == link
    assert ours.read_bytes() == kept.read_bytes()


@pytest.mark.parametrize("name", ["image.tif", "mask_surface.png", "abundance.npy", "rgb.png"])
def test_wp27_p4_an_edited_chip_is_found_and_the_cache_keeps_its_own(
    tmp_path: Path, name: str
) -> None:
    cache = tmp_path / "cache"
    build_dataset(small(2), tmp_path / "out", cache=cache, render=fake_render)
    path = tmp_path / "out" / "chips" / "00000" / name
    original = path.read_bytes()
    if name.endswith(".tif"):
        data = tifffile.imread(path)
        data[0, 0, 0] += 0.01
        tifffile.imwrite(path, data, photometric="minisblack", planarconfig="contig")
    elif name.endswith(".npy"):
        data = np.load(path)
        data[0, 0, 0] = 0.5
        np.save(path, data)
    else:
        data = read_png(path)
        data[0, 0] += 1
        Image.fromarray(data).save(path)
    fails = check_dataset(tmp_path / "out")["fails"]
    assert f"00000: {name} is not what was written (hash)" in fails
    (kept,) = cache.glob(f"*/00000/{name}")
    assert kept.read_bytes() == original


def test_wp27_p4_an_edited_chip_json_is_found_by_the_manifest(tmp_path: Path) -> None:
    build_dataset(small(2), tmp_path / "out", cache=tmp_path / "cache", render=fake_render)
    chips = tmp_path / "out" / "chips"
    _edit(chips / "00000", sha256_of_values={})
    shutil.rmtree(chips / "00001")
    fails = check_dataset(tmp_path / "out")["fails"]
    assert "00000: differs from the manifest in chip.json, sha256_of_values" in fails
    assert "00001: in the manifest but not in chips" in fails


def test_wp27_p4_a_chip_changed_in_the_cache_is_rendered_again(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    build_dataset(small(2), tmp_path / "out", cache=cache, render=fake_render)
    (kept,) = cache.glob("*/00000/mask_class.png")
    original = kept.read_bytes()
    Image.fromarray(np.full((32, 32), 3, np.uint8)).save(kept)
    abandoned = kept.parent.parent / ".work-999999999-x"
    abandoned.mkdir()
    report = build_dataset(small(2), tmp_path / "again", cache=cache, render=fake_render)
    assert (report.chips, report.reused, report.ok) == (2, 1, True)
    assert kept.read_bytes() == original
    assert not abandoned.exists()


@pytest.mark.parametrize(
    ("child", "code", "says"),
    [
        pytest.param(
            "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)",
            2,
            "ended by SIGSEGV",
            marks=_POSIX_SIGNALS,
        ),
        pytest.param(
            "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
            2,
            "ended by SIGKILL",
            marks=_POSIX_SIGNALS,
        ),
        pytest.param(
            "import ctypes; ctypes.windll.kernel32.ExitProcess(0xC0000005)",
            2,
            "ended by exit code 0xC0000005",
            marks=pytest.mark.skipif(sys.platform != "win32", reason="a Windows exit code"),
        ),
        ("raise SystemExit(1)", 1, ""),
        ("pass", 0, ""),
    ],
)
def test_wp27_p4_a_crashed_build_says_how_to_go_on(
    capfd: pytest.CaptureFixture[str], child: str, code: int, says: str
) -> None:
    again = ["dataset", "build", "my set.yaml", "--out", "mini"]
    assert cli_main._supervise([sys.executable, "-c", child], again) == code
    said = capfd.readouterr().err
    assert says in said
    assert ("orss dataset build 'my set.yaml' --out mini" in said) == bool(says)


def test_wp27_p4_the_build_command_runs_in_a_process_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(cli_main, "_supervise", lambda command, again: started.append(again) or 0)
    monkeypatch.delenv("ORSS_DATASET_BUILD_PROCESS", raising=False)
    found = cli(
        "build", "d.yaml", "--out", "o", "--assets", "a", "--pack", "p", "--cache", "c",
        "--link", "-q",
    )  # fmt: skip
    assert found.exit_code == 0, found.output
    assert started == [
        ["dataset", "build", "d.yaml", "--out", "o", "--assets", "a", "--pack", "p",
         "--cache", "c", "--link", "--quiet"]
    ]  # fmt: skip


def test_wp27_p4_the_cache_is_where_the_variable_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_DATASET_CACHE", str(tmp_path / "mine"))
    assert datasets.default_cache() == tmp_path / "mine"
    monkeypatch.delenv("ORSS_DATASET_CACHE")
    parts = [p.lower() for p in datasets.default_cache().parts]
    assert "orss" in parts
    assert parts[-1] == "datasets"


def test_wp27_p4_a_new_gas_table_starts_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "gas.npz"
    table.write_bytes(b"one")
    monkeypatch.setenv("ORSS_GAS_TABLE", str(table))
    first = datasets._build_key(small(), None, None)
    table.write_bytes(b"two")
    assert datasets._build_key(small(), None, None) != first
    assert datasets._build_key(small(3), None, None) == datasets._build_key(small(4), None, None)


def test_wp27_p4_the_command_says_when_it_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stopped(*_: object, **__: object) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(datasets, "plan_dataset", stopped)
    document = tmp_path / "dataset.yaml"
    document.write_text("{kind: dataset, schema_version: 0, seed: 5}")
    found = cli("plan", str(document))
    assert found.exit_code == 130
    assert "finished are kept" in found.output


@pytest.mark.external
def test_wp27_p4_two_real_chips_are_built_and_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real renderer, library and spectra, at 64 x 64 pixels and 4 samples."""
    if not REAL_LIBRARY or not (REAL_SPECTRA or REAL_PACK):
        pytest.skip("ORSS_ASSET_LIBRARY and ORSS_OPENSPECLIB_DIR are not set")
    from orss.services.run import open_materials

    spec = dataset(
        count=2,
        sensor={"chip_px": 64},
        samples_per_pixel={"car_park": 4, "lawn": 4},
    )
    if REAL_SPECTRA:
        monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", REAL_SPECTRA)
    report = build_dataset(
        spec,
        tmp_path / "out",
        library=AssetLibrary.open([REAL_LIBRARY]),
        pack=open_materials(REAL_PACK),
        cache=tmp_path / "cache",
    )
    assert (report.chips, report.failed, report.complete) == (2, 0, True), (
        tmp_path / "out" / "failures.jsonl"
    ).read_text()
    assert report.fails == ()
    facts = json.loads((tmp_path / "out" / "chips" / "00000" / "chip.json").read_text())
    assert facts["view_and_sun_verified"]


@pytest.mark.parametrize(
    ("render", "says"),
    [
        ([0.001, None], []),  # a band without a figure is not judged
        ([0.02, None], ["sunlit ground, 475 nm: render 0.0200, sensor 0.0100"]),
        ([None, None], ["the noise is not known in any band"]),
    ],
)
def test_wp27_p4_only_bands_with_an_estimate_are_judged(
    render: list[float | None], says: list[str]
) -> None:
    bands = {
        name: {"render": value, "render_rms": value, "sensor": 0.01}
        for name, value in zip(("475", "560"), render, strict=True)
    }

    def chip(pixels: int) -> dict[str, Any]:
        return noise_chip("car_park", sunlit_ground=(pixels, bands))

    assert noise_problems(chip(5)) == says
    assert noise_problems(chip(0)) == ["the noise is not known: no sunlit ground"]


def test_wp27_p4_the_card_names_completed_spectra_and_their_error() -> None:
    fill = {"spectrum_id": "a:1", "quantity": "reflectance", "range_nm": [860.0, 880.0]}
    leaf = {"spectrum_id": "b:2", "quantity": "transmittance", "range_nm": [360.0, 400.0]}
    bands = {
        "560": {"render": 0.02, "render_rms": 0.02, "sensor": 0.02},
        "475": {"render": None, "render_rms": None, "sensor": 0.01},
    }
    chip = {
        **noise_chip("lawn", sunlit_ground=(400, bands), other_objects=(400, bands)),
        "samples_per_pixel": 16,
        "run": {
            "gap_fills": [
                {**fill, "typical_error_p95": 0.0123},
                {**leaf, "typical_error_p95": None},
            ]
        },
    }
    report = {
        "noise": {
            "judged_bands_nm": ["560"],
            "unjudged_bands_nm": ["475"],
            "regions": {
                "lawn": {
                    "other_objects": {
                        "chips": 2,
                        "above": 2,
                        "lowest": 1.5,
                        "highest": 2.5,
                        "highest_band_nm": "560",
                        "holds_back": False,
                    }
                }
            },
        }
    }
    text = "\n".join(_quality([chip, chip], report))
    assert text.count("a:1") == 1
    assert "* a:1, reflectance, 860 to 880 nm: error 0.012" in text
    assert "* b:2, transmittance, 360 to 400 nm: error not measured" in text
    assert "| lawn | other objects | 2 | 2 | 1.50 to 2.50 (560 nm) | no |" in text
    assert "and accepted:** lawn other objects (up to 2.5 times)." in text
    assert "bands 560 nm; not in 475 nm" in text
    assert "Samples per pixel: lawn 16." in text


@pytest.mark.parametrize(
    ("blur", "line"),
    [
        (
            {"type": "parts", "diffraction": True, "gaussian_px": 0.45},
            "Diffraction and a Gaussian of 0.45 pixels (standard deviation): the blur of "
            "image.tif and radiance.tif; the labels and surface_reflectance.tif are not blurred. "
            "It is our assumption for a small aerial camera, not a measurement of one. Blur also "
            "correlates the renderer's noise between neighbouring pixels (about 0.4): averaged "
            "over 4 x 4 pixels it is 1.7 times what independent pixels would give, while the "
            "sensor's noise is independent. No motion blur.",
        ),
        (
            {"type": "parts", "gaussian_px": 0.3, "smear_px": 1.0},
            "A Gaussian of 0.3 pixels (standard deviation) and smear of 1 pixels from motion "
            "along track: the blur of image.tif and radiance.tif; the labels and "
            "surface_reflectance.tif are not blurred.",
        ),
        (
            {"type": "mtf_at_nyquist", "across_track": 0.3, "along_track": 0.25},
            "A system MTF at Nyquist of 0.3 across track and 0.25 along track: the blur of "
            "image.tif and radiance.tif; the labels and surface_reflectance.tif are not blurred.",
        ),
        (None, "No optical blur or motion blur: images are sharper than a real camera's."),
        (
            {"type": "parts"},
            "No optical blur or motion blur: images are sharper than a real camera's.",
        ),
    ],
)
def test_wp27_the_card_says_the_blur_in_words(blur: dict | None, line: str) -> None:
    spec = small()
    sensor = ChipSensor.model_validate({"chip_px": 32, "blur": blur})
    spec = spec.model_copy(update={"sensor": sensor})
    assert _blur_line(spec) == line


@pytest.mark.parametrize(
    ("ratios", "samples", "needed"),
    [
        # the lawn's own samples, not those of the car park read after it
        ([("lawn", "sunlit_ground", 1.2), ("car_park", "vehicles", 0.5)], (32, 64), "lawn: 64"),
        # one that meets the rule is not listed
        ([("car_park", "vehicles", 0.84), ("lawn", "sunlit_ground", 1.2)], (64, 32), "lawn: 64"),
        # noise falls with the square root: twice the limit needs four times the samples
        ([("car_park", "vehicles", 1.7)], (64,), "car_park: 256"),
        ([("car_park", "vehicles", 0.5)], (64,), ""),
    ],
)
def test_wp27_the_report_says_the_samples_each_recipe_needs(
    tmp_path: Path, ratios: list[tuple[str, str, float]], samples: tuple[int, ...], needed: str
) -> None:
    ids = [f"{i:05d}" for i in range(len(ratios))]
    for key, (recipe, region, ratio), count in zip(ids, ratios, samples, strict=True):
        quiet = {"560": {"render": 0.001, "render_rms": 0.001, "sensor": 0.01}}
        noise = {name: {"pixels": 1000, "bands": quiet} for name in REGIONS}
        noise[region] = {
            "pixels": 1000,
            "bands": {"560": {"render": 0.01 * ratio, "render_rms": 0.01 * ratio, "sensor": 0.01}},
        }
        folder = tmp_path / "chips" / key
        folder.mkdir(parents=True)
        chip = {"recipe": recipe, "noise": noise, "samples_per_pixel": count}
        (folder / "chip.json").write_text(json.dumps(chip))
    assert _samples_needed(tmp_path, ids) == needed


def test_wp27_a_low_disk_stop_is_said_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = 0
    usage = shutil.disk_usage

    def counting(documents: Any, work: Path, **kw: Any) -> Any:
        nonlocal made
        made += 1
        return fake_render(documents, work, **kw)

    def filling(path: Any) -> Any:
        found = usage(path)
        return found if not made else found._replace(free=1)

    monkeypatch.setattr(datasets.shutil, "disk_usage", filling)
    report = build_dataset(small(3), tmp_path / "out", cache=tmp_path / "c", render=counting)
    assert (report.complete, report.chips, report.failed) == (False, 1, 0)
    assert "of disk was free" in report.stopped
    marker = json.loads((tmp_path / "out" / "dataset.json").read_text())
    assert marker["stopped_code"] == "disk_full"  # wp217i
    check = json.loads((tmp_path / "out" / "check.json").read_text())
    assert check["stopped"] == report.stopped
    assert f"The build stopped: {report.stopped}." in (tmp_path / "out" / CARD_NAME).read_text()
    assert report.stopped in cli("check", str(tmp_path / "out")).output
    why, step = _verdict(tmp_path / "out", check, 0, [])
    assert why == f"incomplete: 0 chips failed; {report.stopped}"
    assert step.startswith("free disk space")


def test_wp27_a_folder_with_a_dataset_says_what_to_do(tmp_path: Path) -> None:
    build_dataset(small(1), tmp_path / "out", cache=tmp_path / "c", render=fake_render)
    with pytest.raises(OrssError, match="holds a dataset already"):
        build_dataset(small(1), tmp_path / "out", cache=tmp_path / "c", render=fake_render)


def test_wp27_a_stray_file_in_a_cached_chip_is_not_copied_into_a_set(tmp_path: Path) -> None:
    build_dataset(small(1), tmp_path / "a", cache=tmp_path / "c", render=fake_render)
    [chip] = (tmp_path / "c").glob("*/00000")
    (chip / "notes.txt").write_text("mine")
    (chip / ".DS_Store").write_text("a browser's")
    report = build_dataset(small(1), tmp_path / "b", cache=tmp_path / "c", render=fake_render)
    assert (report.reused, report.fails) == (0, ())  # rendered again
    assert not (tmp_path / "b" / "chips" / "00000" / "notes.txt").exists()
    (tmp_path / "b" / "chips" / "00000" / "notes.txt").write_text("mine")
    assert any("notes.txt" in line for line in check_dataset(tmp_path / "b")["fails"])


def test_wp27_chips_carry_the_sun_the_gas_and_the_core_and_the_card_the_licences(
    tmp_path: Path,
) -> None:
    build_dataset(small(1), tmp_path / "out", cache=tmp_path / "c", render=fake_render)
    chip = tmp_path / "out" / "chips" / "00000"
    attribution = (chip / "ATTRIBUTION.md").read_text()
    assert "## Sun and gas" in attribution
    assert "* Sun spectrum: " in attribution
    assert "* Gas absorption table: " in attribution
    facts = json.loads((chip / "chip.json").read_text())
    assert facts["blur"] == {"type": "parts", "diffraction": True, "gaussian_px": 0.45}
    assert facts["run"]["core"] == rust_core.core_in_use()
    card_text = (tmp_path / "out" / CARD_NAME).read_text()
    licence = card_text.split("## Licence")[1].split("## ")[0]
    assert "has not been decided. Do not publish it" in licence
    assert "* CC-BY-4.0: credit" in licence or "* CC0-1.0: nothing" in licence


def test_wp27_the_code_fingerprint_reads_the_package_s_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "services").mkdir()
    monkeypatch.setattr(datasets, "__file__", str(tmp_path / "services" / "datasets.py"))
    found = []
    for text in ("a: 1", "a: 2"):
        (tmp_path / "errors.yaml").write_text(text)
        found.append(datasets._code_fingerprint.__wrapped__())
    assert found[0] != found[1]


@pytest.mark.parametrize("name", ["render/water_data/a.csv", "optical_data/soil/a.yml", "a.bin"])
def test_wp217i_a_corrected_data_file_of_the_package_changes_the_fingerprint(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "services").mkdir()
    monkeypatch.setattr(datasets, "__file__", str(tmp_path / "services" / "datasets.py"))
    data = tmp_path / name
    data.parent.mkdir(parents=True, exist_ok=True)
    found = []
    for text in ("1", "2"):
        data.write_text(text)
        found.append(datasets._code_fingerprint.__wrapped__())
    (tmp_path / "services" / "datasets.cpython-312.pyc").write_text("compiled")
    found.append(datasets._code_fingerprint.__wrapped__())
    assert found[0] != found[1] == found[2]


def test_wp27_noise_alone_keeps_a_built_set_from_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(datasets, "input_warnings", lambda: ())
    said = {}
    for name, noise in (("quiet", 1e-4), ("noisy", 0.5)):
        report = build_dataset(
            small(1),
            tmp_path / name,
            cache=tmp_path / f"{name}.cache",
            render=partial(fake_render, noise=noise),
        )
        assert (report.complete, report.fails, report.warnings) == (True, (), ())
        assert bool(report.release) == (name == "noisy")
        printed = cli("check", str(tmp_path / name), "--json").output
        said[name] = {
            report.for_release,
            json.loads((tmp_path / name / "check.json").read_text())["for_release"],
            check_dataset(tmp_path / name)["for_release"],
            json.loads(printed[printed.index("{") :])["for_release"],
        }
    assert said == {"quiet": {True}, "noisy": {False}}


def test_the_plan_says_what_is_measured_and_what_is_made() -> None:
    """WP-2.17e: a range; a guess is called one; images in the cache are left out."""
    from orss.services.dataset_jobs import describe_build_time
    from orss.services.dataset_timing import Estimate

    guess = describe_build_time(Estimate(600.0, 900.0, 7200.0, False), 0, 4)
    assert guess == "10 min to 2.0 h to make them (a guess: not measured on this computer)"
    rest = describe_build_time(Estimate(60.0, 90.0, 120.0, True), 3, 4)
    assert rest == (
        "1 min to 2 min to make the rest "
        "(from images this computer has made; 3 already made and left out)"
    )
    assert describe_build_time(Estimate(0.0, 0.0, 0.0, True), 4, 4).startswith("nothing left")
