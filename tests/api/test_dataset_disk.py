"""WP-2.18e: defaults of a new set, the lawn mix, disk figures and refusals, and the disk use
list; over HTTP, with the stand-in renderer in real worker processes."""

# ruff: noqa: F811 - the fixtures of the build tests are imported and taken as arguments

import collections
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.api.test_dataset_builds import (  # noqa: F401 - fixtures
    api,
    document,
    release,
    save,
    stand_in,
    submit,
    summary,
    until_listed,
    wait,
)

from orss.errors import InvalidJobParametersError, OrssError
from orss.services.dataset_jobs import BuildDatasetParameters, admit_build_dataset
from orss.services.dataset_kinds import dataset_document, dataset_kinds
from orss.services.dataset_timing import (
    CHIP_FIXED_S,
    CHIP_S_PER_PIXEL_SAMPLE,
    KIND_COST,
    Timing,
    estimate_time,
)
from orss.services.datasets import load_dataset, plan_dataset
from orss.services.disk_use import delete_disk_item, disk_use
from orss.services.jobs import JobRunner
from orss.services.jobs.models import CostEstimate
from orss.services.projects import Workspace


def huge(count: int) -> dict[str, Any]:
    """A document too large for any disk."""
    return {**document(count), "sensor": {"chip_px": 1024}}


def disk(api: httpx.Client) -> dict[str, Any]:
    found = api.get("/disk-use")
    assert found.status_code == 200, found.text
    return found.json()  # type: ignore[no-any-return]


def items(api: httpx.Client) -> dict[tuple[str, str], dict[str, Any]]:
    return {(i["kind"], i["name"]): i for i in disk(api)["items"]}


def remove(api: httpx.Client, kind: str, name: str) -> httpx.Response:
    return api.delete(f"/projects/p/disk-use/{kind}/{name}")


def test_wp218e_1_a_new_set_is_twenty_quick_images(api: httpx.Client) -> None:
    made = api.post("/projects/p/datasets", json={"kind": "car-parks"}).json()
    assert (made["count"], made["quality"]) == (20, "quick")
    assert made["name"] == "car-parks"
    kind = next(k for k in dataset_kinds() if k.id == "car-parks")
    # without the stand-in library, which lacks most of the default held-out vehicles
    plan = plan_dataset(dataset_document("car-parks", 1, quality="quick"))
    # one block of the splits: every split, unseen vehicles too, has images
    assert plan.splits == {"train": 14, "val": 2, "test": 2, "test_assets": 2}
    assert (kind.first.count, kind.first.bytes) == (20, 2 * plan.bytes)


def test_wp218e_3_the_mix_is_chosen_and_said(api: httpx.Client) -> None:
    kind = next(k for k in dataset_kinds() if k.id == "car-parks")
    control = next(c for c in kind.controls if c.id == "lawns")
    assert (control.path, control.min, kind.first.values["lawns"]) == ("/lawn/share", 0, 0.2)
    save(api, "cars", document(20, lawn={"share": 0.0}))
    none = api.get("/projects/p/datasets/cars/plan").json()
    assert none["recipes"] == {"car_park": 20}
    save(api, "half", document(20, lawn={"share": 0.5}))
    half = api.get("/projects/p/datasets/half/plan").json()
    assert set(half["recipes"]) == {"car_park", "lawn"}
    assert sum(half["recipes"].values()) == 20
    # the unseen-vehicle scenes are car parks whatever the share
    assert half["recipes"]["car_park"] >= half["splits"]["test_assets"]


def test_wp218e_2_the_plan_says_what_fits_and_a_build_that_does_not_is_refused(
    api: httpx.Client,
) -> None:
    save(api, "cars", huge(100_000))
    plan = api.get("/projects/p/datasets/cars/plan").json()
    assert plan["estimated_disk_bytes"] > plan["free_disk_bytes"]
    assert 0 < plan["fits_count"] < 100_000
    # where data is still to be fetched (as on GitHub), that is said first
    lacking = any(need["required"] for need in plan["needs"])
    said = ["missing data"] if lacking else ["disk", str(plan["fits_count"])]
    assert all(part in plan["next_step"] for part in said), plan["next_step"]
    refused = api.post(
        "/projects/p/jobs",
        json={
            "operation": "dataset.build",
            "parameters": {"dataset": "cars", "confirm_long": True},
        },
    )
    assert refused.status_code == 422 or refused.status_code == 400, refused.text
    assert "free" in refused.text
    assert "Disk use" in refused.text
    assert api.get("/jobs").json()["jobs"] == []
    # the number that fits does fit
    save(api, "cars", huge(plan["fits_count"]))
    fits = api.get("/projects/p/datasets/cars/plan").json()
    assert fits["estimated_disk_bytes"] <= fits["free_disk_bytes"]


@pytest.mark.parametrize("confirmed", [False, True])
def test_wp218e_2_no_room_is_refused_even_when_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed: bool
) -> None:
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage(10**9, 0, 10**8))
    estimate = CostEstimate(time_s=60.0, disk_bytes=2 * 10**8, confidence="low", basis="x")
    with pytest.raises(InvalidJobParametersError, match=r"0\.1 GB is free"):
        admit_build_dataset(
            BuildDatasetParameters(dataset="d", confirm_long=confirmed), estimate, str(tmp_path)
        )
    # a resumed build is not refused: what it has made is on disk already
    again = BuildDatasetParameters(dataset="d", confirm_long=True, resume_of="earlier")
    admit_build_dataset(again, estimate, str(tmp_path))


def test_wp218e_2_sets_show_what_removing_frees_and_removing_frees_it(
    api: httpx.Client, tmp_path: Path, release: Callable[..., Path]
) -> None:
    save(api, "cars", document(6))
    save(api, "stopped", document(6, seed=5))
    wait(api, submit(api))
    gate = release(2)
    job = submit(api, "stopped")
    until_listed(api, job, 2)
    building = items(api)[("dataset", "stopped")]
    assert building["busy"]
    assert building["bytes"] > 0
    assert remove(api, "dataset", "stopped").status_code == 409
    assert api.post(f"/jobs/{job}/cancel").status_code == 200
    wait(api, job)
    gate.touch()

    finished, stopped = summary(api), summary(api, "stopped")
    for found in (finished, stopped):
        assert found["disk_bytes"] >= found["bytes"] > 0
    assert finished["disk_bytes"] > finished["bytes"]  # the set and the cache behind it
    project = tmp_path / "workspace" / "p"
    before = sum(f.lstat().st_size for f in project.rglob("*") if f.is_file())
    freed = remove(api, "dataset", "cars").json()["freed_bytes"]
    assert freed == finished["disk_bytes"]
    after = sum(f.lstat().st_size for f in project.rglob("*") if f.is_file())
    assert before - after >= freed
    assert ("dataset", "cars") not in items(api)
    assert ("dataset", "stopped") in items(api)


def test_wp218e_13_runs_exports_and_leftovers_are_listed_largest_first_and_removed(
    api: httpx.Client, tmp_path: Path
) -> None:
    project = tmp_path / "workspace" / "p"
    for relative, size in (
        ("outputs/car-run/cube.bin", 3000),
        ("outputs/exports/pic-1/pic.png", 2000),
        ("cache/datasets/" + "0" * 32 + "/00000/chip.json", 1000),
    ):
        (project / relative).parent.mkdir(parents=True, exist_ok=True)
        (project / relative).write_bytes(b"x" * size)
    save(api, "cars", document(6))
    found = disk(api)
    assert [(i["kind"], i["name"], i["bytes"]) for i in found["items"]] == [
        ("run", "car-run", 3000),
        ("export", "pic-1", 2000),
        ("cache", "images", 1000),
    ]
    assert found["total_bytes"] == 6000
    assert found["free_bytes"] > 0
    for kind, name, size in (("run", "car-run", 3000), ("export", "pic-1", 2000)):
        assert remove(api, kind, name).json() == {"freed_bytes": size}
        assert remove(api, kind, name).status_code == 404
    assert remove(api, "cache", "images").json() == {"freed_bytes": 1000}
    assert disk(api)["items"] == []
    # documents stay
    assert api.get("/projects/p/documents/dataset/cars").status_code == 200


def test_wp218e_13_links_are_neither_listed_nor_followed(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("p", "P")
    runner = JobRunner.for_workspace(workspace)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("mine")
    outputs = workspace.path("p") / "outputs"
    (outputs / "linked").symlink_to(outside, target_is_directory=True)
    (outputs / "real").mkdir()
    (outputs / "real" / "inner").symlink_to(outside, target_is_directory=True)
    (outputs / "real" / "data").write_bytes(b"x" * 10)
    (outputs / "exports").symlink_to(outside, target_is_directory=True)
    listed = disk_use(workspace, runner).items
    assert [(i.kind, i.name) for i in listed] == [("run", "real")]
    assert listed[0].bytes < 1000
    for kind, name in (("run", "linked"), ("export", "keep.txt"), ("run", ".."), ("run", "a/b")):
        with pytest.raises(OrssError):
            delete_disk_item(workspace, runner, "p", kind, name)
    delete_disk_item(workspace, runner, "p", "run", "real")
    assert not (outputs / "real").exists()
    assert (outside / "keep.txt").read_text() == "mine"


def test_wp218e_13_a_running_jobs_files_are_refused(
    api: httpx.Client, tmp_path: Path, release: Callable[..., Path]
) -> None:
    save(api, "cars", document(6))
    release(1)
    job = submit(api)
    until_listed(api, job, 1)
    assert remove(api, "run", job).status_code in (400, 404, 422)
    assert remove(api, "cache", "images").status_code == 409
    assert (tmp_path / "workspace" / "p" / "outputs" / job).is_dir()
    assert api.post(f"/jobs/{job}/cancel").status_code == 200
    wait(api, job)


@pytest.mark.parametrize("kind", ["car-parks", "lawns", "terminals"])
def test_wp218e_4_one_kinds_images_stand_in_for_another_by_what_each_costs(kind: str) -> None:
    """A computer that is 0.8 times the reference one, timed on car parks and lawns only, is
    told 0.8 times the reference time for every kind, terminals included."""
    speed = 0.8
    timed = [
        Timing(recipe, 256, spp, speed * KIND_COST.get(recipe, 1.0) * _reference(256, spp))
        for recipe, spp in (("car_park", 32), ("lawn", 8), ("car_park", 32), ("lawn", 8))
    ]
    spec = dataset_document(kind, 3, 20, quality="quick")
    guess = estimate_time(spec, range(20), [])
    told = estimate_time(spec, range(20), timed)
    assert told.central_s == pytest.approx(speed * guess.central_s, rel=1e-9, abs=0)


def _reference(px: int, spp: int) -> float:
    return CHIP_FIXED_S + CHIP_S_PER_PIXEL_SAMPLE * px**2 * spp


def test_wp218e_4_a_named_sensors_figures_count_its_bands_and_say_what_is_not_measured() -> None:
    """Sentinel-2's 13 bands (merged work CR-2): more disk per image than the drone camera's
    bands alone would give, and the plan says that the time is not measured."""
    spec = load_dataset(
        "kind: dataset\nschema_version: 0\nseed: 3\ncount: 4\n"
        "sensor: {preset: sentinel2a_msi, chip_px: 64}\nlawn: {share: 0}\n"
        "terminal: {share: 1, surroundings_m: 600}\nheld_out_assets: []\n"
        "splits: {train: 4, val: 0, test: 0, test_assets: 0}\n"
    )
    plan = plan_dataset(spec)
    assert any("not measured" in w for w in plan.site_warnings)
    drone = plan_dataset(dataset_document("terminals", 3, 4, quality="quick"))
    assert not any("not measured" in w for w in drone.site_warnings)
    # per pixel: 64 px chips against the drone set's, of the same number of images
    assert (
        plan.bytes / 64**2 > drone.bytes / dataset_document("terminals", 3, 4).sensor.chip_px ** 2
    )
