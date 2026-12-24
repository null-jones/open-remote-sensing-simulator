"""WP-1.16h: what `orss check` and the start of a run say about memory on small and large
machines."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from tests.services.run.test_water_run import pool as water_pool

from orss.errors import RunResourceError
from orss.render import renderer
from orss.services.run import estimate as estimate_module
from orss.services.run import renderer as run_renderer
from orss.services.run.estimate import SKY_BASES, estimate_run
from orss.services.run.pipeline import check_resources
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle


def _pretend(monkeypatch: pytest.MonkeyPatch, gib: int) -> None:
    pages = gib * 2**30 // 4096
    monkeypatch.setattr(
        renderer.os, "sysconf", lambda name: {"SC_PHYS_PAGES": pages}.get(name, 4096)
    )


def test_the_estimate_counts_the_history_budget_of_the_machine(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The histories of the tiles in flight get a sixth of the machine's memory, 2 to 4 GiB:
    a run of many tiles is told more on a larger machine, a run of one tile is not."""
    large = load_run_bundle(
        write_run(plate_scene(), sensor_document(pixels=600), samples_per_pixel=256)
    )
    small = load_run_bundle(write_run(plate_scene(), sensor_document(pixels=16)))
    found, one = {}, {}
    for gib in (8, 12, 24):
        _pretend(monkeypatch, gib)
        found[gib] = estimate_run(large).memory_bytes
        one[gib] = estimate_run(small).memory_bytes
    if (os.cpu_count() or 1) > 1:  # one tile at a time needs no more than one tile's histories
        assert found[8] == found[12] < found[24]
    assert one[8] == one[12] == one[24] < 1.6e9  # no 2 GiB budget for a small run


def test_a_small_machine_is_told_of_one_tile_at_least(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a pretended 1 GiB machine the budgets are 256 MiB, less than one tile of 128 px:
    the figure before planning counts the tile and its histories, as the plan does."""
    bundle = load_run_bundle(write_run(plate_scene(), sensor_document(pixels=128)))
    _pretend(monkeypatch, 1)
    estimate = estimate_run(bundle)
    settings = renderer.RenderSettings(
        samples_per_pixel=bundle.run.samples_per_pixel, tile_size=128
    )
    one = renderer.tile_bytes(settings, 128, 128, SKY_BASES, 10)
    one += renderer.history_bytes(settings, 128 * 128, SKY_BASES, renderer.Rays())[0]
    assert one > 256 * 2**20
    # beside the process, what the run holds and the atmosphere's tables, the tile is there
    assert estimate.memory_bytes - estimate.beside_bytes - estimate_module.PROCESS_BYTES >= one


def test_the_plan_adds_what_a_run_holds_to_what_is_traced(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A streamed run, which holds much besides its tiles."""
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = write_run(plate_scene(), sensor_document(pixels=600), outputs=["radiance", "dn"])
    bundle = load_run_bundle(path)
    traced: list[int] = []
    inner = run_renderer.estimate_render

    def spy(*args: object, **kw: object) -> object:
        found = inner(*args, **kw)  # type: ignore[arg-type]
        traced.append(found.peak_bytes)
        return found

    monkeypatch.setattr(run_renderer, "estimate_render", spy)
    plan = plan_run(bundle, path.parent)
    beside = estimate_run(bundle).beside_bytes
    assert beside > 2**20
    assert plan.estimate.beside_bytes == beside
    assert plan.estimate.memory_bytes == traced[0] + beside


def test_c3_planning_builds_no_renderer(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The figure of a tile needs nothing traced."""

    def refuse(*args: object, **kw: object) -> None:
        raise AssertionError("planning made a renderer")

    monkeypatch.setattr(renderer.Renderer, "__init__", refuse)
    path = write_run(plate_scene(), sensor_document(pixels=64), samples_per_pixel=16)
    plan_run(load_run_bundle(path), path.parent)


def test_a_run_of_which_one_tile_does_not_fit_is_refused(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan counts at least one tile; on a pretended 1 GiB machine the process and that tile
    are more than 80 % of it, and the start says what is needed and what to lower."""
    path = write_run(plate_scene(), sensor_document(pixels=64), samples_per_pixel=64)
    monkeypatch.delenv("ORSS_MEMORY_BUDGET_GB", raising=False)
    plan = plan_run(load_run_bundle(path), path.parent)
    _pretend(monkeypatch, 1)
    with pytest.raises(RunResourceError, match=r"GB of memory and the limit is 0\.9 GB"):
        check_resources(plan.estimate, tmp_path / "out")


@pytest.mark.parametrize("wet", [True, False])
def test_c1_check_states_the_memory_that_the_start_of_the_run_states(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, wet: bool
) -> None:
    """A dry plate and a pool, on a pretended 8 GB, within 2 %: `orss check` compiles nothing,
    so what it takes the scene to be made of is compared with what the plan finds."""
    _pretend(monkeypatch, 8)
    scene = water_pool() if wet else plate_scene()
    path = write_run(scene, sensor_document(pixels=256, gsd_m=0.02), samples_per_pixel=8)
    bundle = load_run_bundle(path)
    check = estimate_run(bundle).memory_bytes
    run = plan_run(bundle, path.parent).estimate.memory_bytes
    assert check == pytest.approx(run, rel=0.02, abs=0)
