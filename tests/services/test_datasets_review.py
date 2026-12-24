"""WP-2.7 P4: what the review of the dataset build asked for, with a stand-in renderer."""

import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from tests.factory.fake_run import fake_render
from tests.services.run.test_gas_hook import transparent_table
from tests.services.test_datasets import HELD, cli, refuses, small
from tests.services.test_solar import spectrum

from orss.atmosphere.gas import save_gas_table
from orss.cli import main as cli_main
from orss.errors import OrssError, SpecValidationError
from orss.factory import checks
from orss.factory.assemble import CARD_NAME, card, contact_sheet
from orss.factory.checks import noise_problems, set_report
from orss.factory.noise import REGIONS
from orss.services import datasets
from orss.services.datasets import build_dataset, check_dataset, load_dataset, noise_outlook
from orss.services.run.output import Terminated


def build(tmp_path: Path, count: int = 2, **kw: Any) -> datasets.BuildReport:
    kw.setdefault("cache", tmp_path / "cache")
    kw.setdefault("render", fake_render)
    return build_dataset(small(count), tmp_path / "out", **kw)


def edit(path: Path, change: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A built dataset of 20 chips; copy it before touching it."""
    folder = tmp_path_factory.mktemp("whole")
    build_dataset(small(), folder / "out", cache=folder / "cache", render=fake_render)
    return folder / "out"


@pytest.fixture
def copy(whole: Path, tmp_path: Path) -> Path:
    return shutil.copytree(whole, tmp_path / "copy")


def chips_in(folder: Path) -> dict[str, Path]:
    return {p.name: p for p in sorted((folder / "chips").iterdir())}


def facts(folder: Path) -> dict[str, Any]:
    return {k: json.loads((v / "chip.json").read_text()) for k, v in chips_in(folder).items()}


def with_car(folder: Path) -> str:
    return next(k for k, f in facts(folder).items() if f["vehicles"])


# B1: builds that run together


def test_wp27_p4_two_builds_on_one_cache_render_each_chip_once(tmp_path: Path) -> None:
    rendered: list[int] = []
    reports: dict[str, datasets.BuildReport] = {}

    def slow(documents: Any, work: Path, **kw: Any) -> Any:
        rendered.append(documents.run["seed"])
        time.sleep(0.3)
        return fake_render(documents, work, **kw)

    def run(name: str) -> None:
        reports[name] = build_dataset(
            small(4), tmp_path / name, cache=tmp_path / "cache", render=slow
        )

    threads = [threading.Thread(target=run, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(rendered) == len(set(rendered)) == 4
    for report in reports.values():
        assert (report.chips, report.failed, report.ok) == (4, 0, True)
    assert reports["a"].reused + reports["b"].reused == 4


def test_wp27_p4_a_second_build_into_one_folder_is_refused_and_names_the_first(
    tmp_path: Path,
) -> None:
    started, finish = threading.Event(), threading.Event()

    def waits(documents: Any, work: Path, **kw: Any) -> Any:
        started.set()
        assert finish.wait(30)
        return fake_render(documents, work, **kw)

    first = threading.Thread(target=lambda: build(tmp_path, render=waits))
    first.start()
    assert started.wait(30)
    with pytest.raises(OrssError, match=rf"another build \(process {os.getpid()}\) is writing"):
        build(tmp_path, render=refuses)
    finish.set()
    first.join(60)
    assert (tmp_path / "out" / CARD_NAME).is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "out"]


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot signal one process; Ctrl+C reaches both"
)
@pytest.mark.parametrize("name", ["SIGHUP", "SIGINT", "SIGTERM"])
def test_wp27_p4_a_signal_to_the_command_alone_reaches_the_build(name: str) -> None:
    number = getattr(signal, name)
    child = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
    parent = (
        "import signal, sys\n"
        "from orss.cli import main\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
        f"sys.exit(main._supervise([sys.executable, '-c', {child!r}], ['dataset', 'build']))\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", parent],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert process.stdout is not None
    pid = int(process.stdout.readline())
    process.send_signal(number)
    process.communicate(timeout=120)  # importing orss takes tens of seconds under load
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_wp27_p4_the_child_is_told_it_is_the_build() -> None:
    child = "import os, sys; sys.exit(0 if os.environ.get('ORSS_DATASET_BUILD_PROCESS') else 3)"
    assert cli_main._supervise([sys.executable, "-c", child], []) == 0


def test_wp27_p4_the_build_does_not_import_from_the_current_folder(tmp_path: Path) -> None:
    (tmp_path / "typer.py").write_text("raise SystemExit(7)\n")
    (tmp_path / "d.yaml").write_text("{kind: dataset, schema_version: 0, seed: 1, count: -1}")
    # as the installed command starts: without the current folder on the path
    found = subprocess.run(
        [sys.executable, "-P", "-c", cli_main._CHILD, "dataset", "build", "d.yaml", "--out", "o"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env={k: v for k, v in os.environ.items() if k != "ORSS_DATASET_BUILD_PROCESS"},
        check=False,
    )
    assert found.returncode == 1, found.stderr
    assert "count" in found.stderr


# S4: where a dataset may go


@pytest.mark.parametrize("where", ["link", "dangling", "here", "cache", "in cache", "around cache"])
def test_wp27_p4_a_folder_that_would_harm_is_refused_before_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    cache = tmp_path / "space" / "cache"
    cache.mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "empty")
    (tmp_path / "dangling").symlink_to(tmp_path / "nothing")
    monkeypatch.chdir(tmp_path / "empty")
    out, says = {
        "link": (tmp_path / "link", "is a link"),
        "dangling": (tmp_path / "dangling", "is a link"),
        "here": (Path(), "current folder"),
        "cache": (cache, "outside each other"),
        "in cache": (cache / "set", "outside each other"),
        "around cache": (tmp_path / "space", "outside each other"),
    }[where]
    with pytest.raises(OrssError, match=says):
        build_dataset(small(2), out, cache=cache, render=refuses)


def test_wp27_p4_a_folder_filled_meanwhile_is_left_and_the_set_written_beside_it(
    tmp_path: Path,
) -> None:
    def fills(documents: Any, work: Path, **kw: Any) -> Any:
        (tmp_path / "out").mkdir(exist_ok=True)
        (tmp_path / "out" / "mine").write_text("keep me")
        return fake_render(documents, work, **kw)

    said: list[str] = []
    report = build(tmp_path, render=fills, progress=lambda _, m: said.append(m))
    assert report.out == tmp_path / "out-2"
    assert (report.out / CARD_NAME).is_file()
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["mine"]
    assert any(f"written to {report.out}" in m for m in said)


# S6, S7: disk and memory


@pytest.mark.parametrize(("pixels", "bands"), [(64, 5), (256, 5), (128, 1)])
def test_wp27_p4_a_chip_s_size_has_a_part_per_pixel_and_one_per_band(
    pixels: int, bands: int
) -> None:
    spec = small()
    spec = spec.model_copy(
        update={
            "sensor": spec.sensor.model_copy(
                update={
                    "chip_px": pixels,
                    "bands": spec.sensor.bands.model_copy(
                        update={"items": spec.sensor.bands.items[:bands]}
                    ),
                }
            )
        }
    )
    assert datasets._chip_bytes(spec) == pixels**2 * (40 + 10 * bands) + 30_000


def test_wp27_p4_chips_already_made_ask_for_no_disk_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(tmp_path)
    usage = shutil.disk_usage(tmp_path)._replace(free=10)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage)
    report = build_dataset(small(2), tmp_path / "again", cache=tmp_path / "cache", render=refuses)
    assert (report.reused, report.ok) == (2, True)


def _wrapped() -> None:
    try:
        raise OSError(errno.EDQUOT, "quota")
    except OSError as exc:
        raise OrssError("the run failed") from exc


@pytest.mark.parametrize(
    ("fail", "raised"),
    [
        (lambda: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")), OSError),
        (lambda: (_ for _ in ()).throw(MemoryError()), MemoryError),
        (_wrapped, OrssError),
        (lambda: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")), PermissionError),
        (lambda: (_ for _ in ()).throw(OSError(errno.EROFS, "read only")), OSError),
    ],
    ids=["disk full", "memory", "quota, wrapped", "denied", "read only"],
)
def test_wp27_p4_a_full_disk_or_memory_ends_the_build(
    tmp_path: Path, fail: Callable[[], None], raised: type[Exception]
) -> None:
    def render(*_: object, **__: object) -> Any:
        fail()

    with pytest.raises(raised):
        build(tmp_path, 20, render=render)
    assert not (tmp_path / "out").exists()


def test_wp27_p4_a_stop_during_the_last_chip_stops_the_build(tmp_path: Path) -> None:
    asked = [False]

    class StopError(Exception):
        pass

    def check() -> None:
        if asked[0]:
            asked[0] = False  # it asks once
            raise StopError

    def render(documents: Any, work: Path, *, check_cancelled: Any, **kw: Any) -> Any:
        asked[0] = True
        check_cancelled()
        return fake_render(documents, work, **kw)

    with pytest.raises(StopError):
        build(tmp_path, 1, render=render, check_cancelled=check)
    assert not (tmp_path / "out").exists()


# B2 and S8: a damaged chip in the cache is rendered again


@pytest.mark.parametrize(
    "spoil",
    [
        lambda c: (c / "annotations.json").write_text('{"images": [], "annota'),
        lambda c: edit(c / "annotations.json", lambda v: v.update(annotations=[])),
        lambda c: (c / "attributions.json").unlink(),
        lambda c: (c / "ATTRIBUTION.md").unlink(),
        lambda c: (c / "chip.json").write_text("[]"),
        lambda c: c.with_name(c.name + ".files.json").unlink(),
    ],
    ids=["cut short", "edited", "no attributions", "no credits", "chip.json", "no record"],
)
def test_wp27_p4_a_damaged_chip_of_the_cache_is_rendered_again(
    tmp_path: Path, spoil: Callable[[Path], object]
) -> None:
    build(tmp_path)
    (kept,) = (tmp_path / "cache").glob("*/00000")
    before = (kept / "annotations.json").read_bytes()
    spoil(kept)
    report = build_dataset(small(2), tmp_path / "again", cache=tmp_path / "cache",
                           render=fake_render)  # fmt: skip
    assert (report.chips, report.reused, report.ok) == (2, 1, True)
    assert (kept / "annotations.json").read_bytes() == before


def _annotations(change: Callable[[list[Any]], None]) -> Callable[[Path, str], None]:
    return lambda out, key: edit(
        out / "chips" / key / "annotations.json", lambda v: change(v["annotations"])
    )


def _pickled(out: Path, key: str) -> None:
    np.save(out / "chips" / key / "abundance.npy", np.array([{}]), allow_pickle=True)


def _drop_line(out: Path, key: str) -> None:
    manifest = out / "manifest.jsonl"
    lines = [x for x in manifest.read_text().splitlines() if json.loads(x)["id"] != key]
    manifest.write_text("\n".join(lines) + "\n")
    shutil.copytree(out / "chips" / key, out / "chips" / "00099")


@pytest.mark.parametrize(
    ("spoil", "says"),
    [
        (_annotations(lambda a: a[0]["bbox"].__setitem__(0, 9)), "its box is not the mask's"),
        (_annotations(lambda a: a[0].update(area=7)), "its area is not the mask's"),
        (_annotations(lambda a: a[0].update(id=10**9)), "its ids are wrong"),
        (_annotations(lambda a: a.clear()), "has no annotation"),
        (_annotations(lambda a: a.append(a[0])), "annotated twice"),
        (lambda o, k: (o / "annotations" / "train.json").write_text("{}"), "train.json is not"),
        (lambda o, k: (o / "annotations" / "val.json").unlink(), "val.json is not"),
        (lambda o, k: edit(o / "chips" / k / "chip.json", lambda v: v.update(split="val")),
         "differs from the manifest in chip.json, split"),
        (lambda o, k: (o / "chips" / k / "chip.json").write_text('{"id'), "cannot be read"),
        (lambda o, k: (o / "chips" / k / "chip.json").unlink(), "cannot be read"),
        (lambda o, k: (o / "chips" / k / "annotations.json").unlink(), "cannot be read"),
        (lambda o, k: (o / "chips" / k / "annotations.json").write_text("{}"), "cannot be read"),
        (lambda o, k: (o / "chips" / k / "ATTRIBUTION.md").write_text("mine"), "ATTRIBUTION.md"),
        (_pickled, "cannot be read"),
        (lambda o, k: (o / "manifest.jsonl").write_text("[1]\n"), "manifest.jsonl cannot be read"),
        (_drop_line, "00099: in chips but not in the manifest"),
    ],
)  # fmt: skip
def test_wp27_p4_check_reports_an_altered_set_and_goes_on(
    copy: Path, spoil: Callable[[Path, str], object], says: str
) -> None:
    key = next(k for k, f in facts(copy).items() if f["vehicles"] and f["split"] != "val")
    spoil(copy, key)
    fails = check_dataset(copy)["fails"]
    assert any(says in f for f in fails), fails
    found = cli("check", str(copy))
    assert found.exit_code == 1
    assert "Traceback" not in found.output


def test_wp27_p4_an_untouched_set_passes_and_a_missing_chip_makes_it_incomplete(
    copy: Path,
) -> None:
    assert check_dataset(copy)["fails"] == []
    assert check_dataset(copy)["complete"]
    assert cli("check", str(copy)).exit_code == 0
    shutil.rmtree(copy / "chips" / "00003")
    report = check_dataset(copy)
    assert not report["complete"]
    assert "00003: in the manifest but not in chips" in report["fails"]


# S10 and splits


def test_wp27_p4_one_scene_twice_or_one_seed_in_two_splits_fails(copy: Path) -> None:
    all_facts = facts(copy)
    parks = [k for k, f in all_facts.items() if f["recipe"] == "car_park"]
    first = next(k for k in parks if all_facts[k]["split"] == "train")
    other = next(k for k in parks if all_facts[k]["split"] == "val")
    same = all_facts[first]["parameters"]
    edit(copy / "chips" / other / "chip.json", lambda v: v.update(parameters=same))
    fails = set_report(small(), chips_in(copy))["fails"]
    assert f"{', '.join(sorted([first, other]))} are the same scene" in fails
    assert any(f"seed {same['seed']} is in the splits train, val" in f for f in fails)


def test_wp27_p4_a_held_out_model_that_no_pixel_shows_is_found(copy: Path) -> None:
    key = next(k for k, f in facts(copy).items() if f["split"] == "train")
    hidden = [{"path": f"assets/vehicles/{HELD[0]}.0123456789"}]
    edit(copy / "chips" / key / "chip.json", lambda v: v["run"].update(assets=hidden))
    fails = set_report(small(), chips_in(copy))["fails"]
    assert f"{key}: held-out model {HELD[0]} in train" in fails


def _picture(seed: int) -> np.ndarray[Any, Any]:
    return np.random.default_rng(seed).integers(20, 200, (16, 16, 3)).astype(np.float64)


@pytest.mark.parametrize(
    ("change", "found"),
    [
        (lambda p: p + 1.0, True),
        (lambda p: p + 3.0, False),
        (lambda p: np.rot90(p, 1), True),
        (lambda p: np.rot90(p, 2), True),
        (lambda p: np.rot90(p, 3) + 1.5, True),
        (lambda p: p[:, ::-1], False),
    ],
)
def test_wp27_p4_the_same_picture_is_one_within_two_levels_also_turned(
    change: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]], found: bool
) -> None:
    first = _picture(1)
    pictures = {"a": first, "b": _picture(2), "c": change(first)}
    assert checks._same_pictures(pictures) == ([("a", "c")] if found else [])


# S3: the noise rule


def noise_record(recipe: str, pixels: int, ratio: float, region: str) -> dict[str, Any]:
    quiet = {"560": {"render": 0.001, "render_rms": 0.001, "sensor": 0.01}}
    noise = {name: {"pixels": 1000, "bands": quiet} for name in REGIONS}
    noise[region] = {
        "pixels": pixels,
        "bands": {"560": {"render": 0.01 * ratio, "render_rms": 0.01 * ratio, "sensor": 0.01}},
    }
    return {"recipe": recipe, "noise": noise}


@pytest.mark.parametrize(
    ("recipe", "region", "pixels", "ratio", "held"),
    [
        ("car_park", "sunlit_ground", 1, 0.80, False),
        ("car_park", "sunlit_ground", 1, 0.90, True),
        ("car_park", "shadowed_ground", 1000, 1.05, True),
        ("car_park", "vehicles", 1000, 1.05, True),
        ("car_park", "shadowed_ground", 99, 9.0, False),  # too few pixels to judge
        ("car_park", "other_objects", 1000, 9.0, False),
        ("lawn", "sunlit_ground", 1000, 1.05, True),
        ("lawn", "shadowed_ground", 1000, 9.0, False),
        ("lawn", "other_objects", 1000, 9.0, False),
        ("lawn", "trees_and_shrubs", 1000, 9.0, False),
    ],
)
def test_wp27_p4_a_region_above_the_sensor_s_noise_holds_a_set_back_by_recipe(
    recipe: str, region: str, pixels: int, ratio: float, held: bool
) -> None:
    assert bool(noise_problems(noise_record(recipe, pixels, ratio, region))) == held


def test_wp27_p4_unknown_noise_is_counted_apart_from_too_much(copy: Path) -> None:
    keys = sorted(facts(copy))

    def silent(v: dict[str, Any]) -> None:
        for band in v["noise"]["sunlit_ground"]["bands"].values():
            band["render"] = band["render_rms"] = None

    def loud(v: dict[str, Any]) -> None:
        bands = v["noise"]["sunlit_ground"]["bands"]
        bands["560"]["render"] = bands["560"]["render_rms"] = 0.5
        bands["475"]["render"] = bands["475"]["render_rms"] = None

    def without_475(v: dict[str, Any]) -> None:
        for region in v["noise"].values():
            band = region["bands"]["475"]
            band["render"] = band["render_rms"] = None

    edit(copy / "chips" / keys[0] / "chip.json", silent)
    edit(copy / "chips" / keys[1] / "chip.json", loud)
    noise = set_report(small(), chips_in(copy))["noise"]
    assert (noise["chips_above"], noise["chips_unknown"]) == (1, 1)
    assert "560" in noise["judged_bands_nm"]
    # one chip without a figure does not make the band unjudged: the others have one
    assert noise["unjudged_bands_nm"] == []
    for key in keys:
        edit(copy / "chips" / key / "chip.json", without_475)
    assert set_report(small(), chips_in(copy))["noise"]["unjudged_bands_nm"] == ["475"]
    found = cli("check", str(copy))
    assert "above 0.85 of the sensor's in 1 of 20 chips (" in found.output
    assert "); the noise is not known in 1 of 20" in found.output


@pytest.mark.parametrize(
    ("recipe", "samples", "says"),
    [
        ("lawn", 8, "noisier than the rule allows: sunlit ground (needs about 28)"),
        ("lawn", 32, "noisier than the rule allows: shadowed ground (needs about 1800, accepted)"),
        ("lawn", 4096, "no region noisier"),
        ("car_park", 160, "noisier than the rule allows: vehicles (needs about 370)"),
        ("car_park", 370, "no region noisier"),
    ],
)
def test_wp27_p4_plan_says_whether_the_noise_rule_is_likely_met(
    recipe: str, samples: int, says: str
) -> None:
    found = noise_outlook(recipe, samples)
    assert found.startswith(
        f"{recipe}: {samples} samples per pixel; in trial scenes without blur, "
    )
    assert says in found


def test_wp27_p4_the_plan_command_prints_the_outlook(tmp_path: Path) -> None:
    (tmp_path / "d.yaml").write_text("{kind: dataset, schema_version: 0, seed: 5, count: 20}")
    found = cli("plan", str(tmp_path / "d.yaml"))
    assert "lawn: 32 samples per pixel; in trial scenes without blur" in found.output
    assert "as much again is needed for the cache" in found.output


# statistics


def test_wp27_p4_the_numbers_of_a_set_are_those_of_its_chips(copy: Path) -> None:
    all_facts = facts(copy)
    for key in all_facts:
        edit(
            copy / "chips" / key / "chip.json",
            lambda v: v.update(vehicles=3, material_share={"grass_lush": 0.3, "grass_dry": 0.1}),
        )
    report = set_report(small(), chips_in(copy))
    train = [k for k, f in all_facts.items() if f["split"] == "train"]
    numbers = report["splits"]["train"]
    assert numbers["vehicles"] == 3 * len(train)
    assert numbers["green_grass_share"] == 0.75
    values = np.concatenate(
        [tifffile.imread(copy / "chips" / k / "image.tif")[::4, ::4].reshape(-1, 5) for k in train]
    )
    np.testing.assert_allclose(
        numbers["image_percentiles_1_50_99"],
        np.percentile(values, [1, 50, 99], axis=0),
        atol=1e-4,  # written to four decimals
    )
    sizes = [f["view"]["gsd_m"] for f in all_facts.values()]
    assert report["drawn"]["gsd_m"] == [min(sizes), float(np.median(sizes)), max(sizes)]


# the card


def test_wp27_p4_the_card_says_what_failed_and_credits_every_chip(copy: Path) -> None:
    chips = chips_in(copy)
    keys = sorted(chips)
    other = {"title": "Another car", "author": "B", "licence": "CC-BY-4.0",
             "licence_url": "https://x.test/by", "source_url": "https://x.test/b"}  # fmt: skip
    edit(chips[keys[7]] / "attributions.json", lambda v: v["assets"].append(other))
    edit(
        chips[keys[3]] / "chip.json",
        lambda v: v["material_share"].update(illustrative_roof=0.0, illustrative_paint=0.1),
    )
    spec = small(metadata={"name": "My set", "description": "About it."})
    report = set_report(spec, chips) | {"complete": True, "fails": ["x: y"]}
    text = card(spec, chips, report, {"Sun spectrum": "S"}, ["a synthetic sun"])
    assert text.startswith("# My set\n\n**Warning: a synthetic sun**\n\nAbout it.\n")
    assert "**It failed 1 checks**" in text
    assert "Another car by B, CC-BY-4.0 (https://x.test/by), https://x.test/b. Changed" in text
    assert "A car by Someone" in text
    assert "illustrative_paint" in text
    assert "illustrative_roof" not in text
    assert "* a synthetic sun" in text.split("## Known limits")[1]
    assert "test_assets: 98 %" in text.split("## Splits")[1].split("## ")[0]
    assert "## Reproducing it" in text
    assert "correlated between bands" in text


def test_wp27_p4_the_contact_sheet_is_spread_over_the_set(copy: Path) -> None:
    one = next(iter(chips_in(copy).values()))
    sheet = contact_sheet({f"{i:05d}": one for i in range(41)})
    height = sheet.width // 5  # square chips, five to a row
    assert sheet.height == 5 * height  # every second of 41, not the first 40


def test_wp27_p4_inputs_that_limit_every_chip_head_the_output_and_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", "synthetic")
    monkeypatch.delenv("ORSS_GAS_TABLE", raising=False)

    def warns(documents: Any, work: Path, **kw: Any) -> Any:
        return replace(fake_render(documents, work, **kw), warnings=("Something is rough.",))

    said: list[str] = []
    report = build(tmp_path, render=warns, progress=lambda _, m: said.append(m))
    assert said[0].startswith("warning: the sun is a synthetic black body")
    assert said[1].startswith("warning: no gas absorption")
    assert said.count("warning: Something is rough.") == 1
    assert len(report.warnings) == 2
    text = (report.out / CARD_NAME).read_text()
    assert text.index("**Warning: the sun is a synthetic") < text.index("## Splits")
    assert "* Something is rough. (2)" in text


def test_wp27_p4_the_card_cites_the_gas_lines_and_the_sun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "gas.npz"
    terms = "Derived from HITRAN lines (Gordon et al., doi:10.1016/j.jqsrt.2021.107949)."
    save_gas_table(replace(transparent_table(1e-27), source_terms=terms), table)
    monkeypatch.setenv("ORSS_GAS_TABLE", str(table))
    said = datasets._sources(None, None)
    assert terms.rstrip(".") in said["Gas absorption table"]  # its own words, not our notice
    assert "not from an ORSS data release" in said["Gas absorption table"]
    assert "109807" not in said["Gas absorption table"]
    assert said["Leaf pack"] == "none"
    monkeypatch.setenv("ORSS_SOLAR_SPECTRUM", str(spectrum(tmp_path / "TSIS.nc", 1.5)))
    sun = datasets._sources(None, None)["Sun spectrum"]
    assert "SHA-256 of the file " in sun
    assert "not a file of an ORSS data release" in sun


# S1: the key


class _Pack:
    def __init__(self, sha: str) -> None:
        self.content_sha256 = sha


@pytest.mark.parametrize(
    "what",
    ["core", "code", "packages", "sun", "gas", "pack", "leaves", "model", "credit", "samples"],
)
def test_wp27_p4_the_cache_key_holds_everything_a_chip_depends_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    from tests.scene.recipes.fake_library import make_library

    from orss.scene.recipes.assets import AssetLibrary
    from orss.services import solar

    library = AssetLibrary.open([make_library(tmp_path / "library")])
    spec, pack, leaves = small(), _Pack("a"), _Pack("b")

    def key() -> str:
        return datasets._build_key(spec, library, pack, leaves)  # type: ignore[arg-type]

    before = key()
    assert key() == before
    if what == "code":
        monkeypatch.setattr(datasets, "_code_fingerprint", lambda: "other")
    elif what == "packages":
        monkeypatch.setattr(datasets, "_package_versions", lambda: "numpy=0")
    elif what == "sun":
        opened = solar.open_solar().spectrum
        other = replace(opened, label="another sun")
        monkeypatch.setattr(solar, "open_solar", lambda: solar.OpenedSun(other))
    elif what == "gas":
        (tmp_path / "gas").write_bytes(b"1")
        monkeypatch.setenv("ORSS_GAS_TABLE", str(tmp_path / "gas"))
    elif what == "core":
        monkeypatch.setattr(datasets.rust_core, "core_in_use", lambda: {"name": "other"})
    elif what == "pack":
        pack = _Pack("c")
    elif what == "leaves":
        leaves = _Pack("c")
    elif what == "samples":
        spec = small(samples_per_pixel={"car_park": 128, "lawn": 64})
    else:
        name, asset = next(iter(library.assets.items()))
        field = {"model": "manifest", "credit": "attribution"}[what]
        changed = replace(asset, **{field: getattr(asset, field) + b" "})
        library = replace(library, assets={**library.assets, name: changed})
    assert key() != before


def test_wp27_p4_a_build_opens_the_packs_and_records_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orss.services.run import plan

    monkeypatch.setattr(plan, "open_materials", lambda _: _Pack("feed"))
    monkeypatch.setattr(plan, "open_leaves", lambda _: _Pack("beef"))
    report = build(tmp_path)
    text = (report.out / CARD_NAME).read_text()
    assert "Material pack: SHA-256 feed." in text
    assert "Leaf pack: SHA-256 beef." in text


# smaller things the review's altered code got past


def test_wp27_p4_a_build_keeps_live_work_and_removes_dead(tmp_path: Path) -> None:
    build(tmp_path)
    (folder,) = [p for p in (tmp_path / "cache").iterdir() if p.is_dir()]
    live, dead = folder / f".work-{os.getpid()}-x", folder / ".work-999999999-x"
    stale = tmp_path / ".again.orss-staging-999999999-x"
    for made in (live, dead, stale):
        made.mkdir()
    build_dataset(small(2), tmp_path / "again", cache=tmp_path / "cache", render=refuses)
    assert (live.exists(), dead.exists(), stale.exists()) == (True, False, False)


def test_wp27_p4_a_build_verifies_the_inputs_and_writes_the_whole_document(
    tmp_path: Path,
) -> None:
    report = build(tmp_path)
    assert all(f["view_and_sun_verified"] for f in facts(report.out).values())
    assert "max_zenith_deg" in (report.out / "dataset.yaml").read_text()


def test_wp27_p4_a_failed_assembly_leaves_nothing_beside_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object, **__: object) -> Any:
        raise OrssError("no card")

    monkeypatch.setattr(datasets, "assemble", broken)
    with pytest.raises(OrssError, match="no card"):
        build(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["cache"]


def test_wp27_p4_the_time_is_told_from_the_first_two_chips(tmp_path: Path) -> None:
    ticks = iter(range(0, 100_000, 60))
    said: list[str] = []
    build(tmp_path, 5, clock=lambda: next(ticks), progress=lambda _, m: said.append(m))
    assert "from the first two chips: about 3 min for the other 3" in said


def test_wp27_p4_the_command_exits_1_for_a_set_with_a_failed_chip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object, **__: object) -> Any:
        raise OrssError("no")

    monkeypatch.setattr(datasets, "render_scene", broken)
    monkeypatch.setenv("ORSS_DATASET_BUILD_PROCESS", "1")
    for name in ("ORSS_ASSET_LIBRARY", "ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "d.yaml").write_text("{kind: dataset, schema_version: 0, seed: 5, count: 1}")
    found = cli("build", str(tmp_path / "d.yaml"), "--out", str(tmp_path / "o"), "--cache",
                str(tmp_path / "c"))  # fmt: skip
    assert found.exit_code == 1, found.output


def test_wp27_p4_the_command_exits_143_when_terminated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stopped(*_: object, **__: object) -> Any:
        raise Terminated

    monkeypatch.setattr(datasets, "plan_dataset", stopped)
    (tmp_path / "d.yaml").write_text("{kind: dataset, schema_version: 0, seed: 5}")
    assert cli("plan", str(tmp_path / "d.yaml")).exit_code == 143


@pytest.mark.parametrize("name", ["../../etc/passwd", "x](http://e)", "a b"])
def test_wp27_p4_a_held_out_name_that_is_no_asset_id_is_refused(name: str) -> None:
    text = f"{{kind: dataset, schema_version: 0, seed: 1, held_out_assets: [{name!r}]}}"
    with pytest.raises(SpecValidationError, match="held_out_assets"):
        load_dataset(text)


def test_wp27_p4_a_run_credits_only_the_libraries_it_took_spectra_from() -> None:
    from orss.io import SpectrumSource
    from orss.services.run.credits import used_attributions

    notices = [{"collections": ["slum"]}, {"collections": ["ecostress", "other"]}]
    used = [SpectrumSource("ecostress:1", "CC0-1.0", "A spectrum.")]
    assert used_attributions(notices, used) == (notices[1],)
    assert used_attributions(notices, []) == ()
