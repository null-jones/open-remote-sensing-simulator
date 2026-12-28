"""WP-1.16h: what `orss check` and the start of a run say about memory on small and large
machines."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
from typing import Any

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from tests.services.run.test_live import layered_scene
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
    # counts what the Python tracer holds
    monkeypatch.setenv("ORSS_CORE", "python")
    bundle = load_run_bundle(write_run(plate_scene(), sensor_document(pixels=128)))
    _pretend(monkeypatch, 1)
    estimate = estimate_run(bundle)
    settings = renderer.RenderSettings(
        samples_per_pixel=bundle.run.samples_per_pixel, tile_size=128
    )
    one = renderer.tile_bytes(settings, 128, 128, SKY_BASES, 10)
    one += renderer.history_bytes(settings, 128 * 128, SKY_BASES, renderer.Rays())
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


def _keeping(monkeypatch: pytest.MonkeyPatch, budget_gb: float, may: bool = True) -> None:
    """A process on macOS whose allocator keeps freed blocks."""
    monkeypatch.setattr(estimate_module._os, "large_blocks_are_kept", lambda: True)
    monkeypatch.setattr(estimate_module._os, "can_be_thrifty", lambda: may)
    monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", str(budget_gb))


def test_c1_the_mode_is_chosen_by_need(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the kept blocks while the run fits so; else without; and refused with that smaller
    figure where it fits neither way. Library use has only the first."""
    bundle = load_run_bundle(write_run(plate_scene(), sensor_document(pixels=64)))
    lean = estimate_run(bundle)  # the test process keeps none
    _keeping(monkeypatch, 1000)
    full = estimate_run(bundle, restarts=True)
    assert full.memory_bytes > lean.memory_bytes
    assert not full.thrifty
    assert "slower" not in full.describe()
    between = (lean.memory_bytes + full.memory_bytes) / 2e9
    _keeping(monkeypatch, between)
    second = estimate_run(bundle, restarts=True)
    assert (second.memory_bytes, second.thrifty) == (lean.memory_bytes, True)
    assert "; less memory, up to a third slower" in second.describe()
    check_resources(second, tmp_path / "out")
    _keeping(monkeypatch, between, may=False)
    assert estimate_run(bundle, restarts=True).memory_bytes == full.memory_bytes
    # a caller that will not restart, and the plan of a run in this process: kept blocks
    assert estimate_run(bundle).memory_bytes == full.memory_bytes
    _keeping(monkeypatch, 0.5)
    none = estimate_run(bundle, restarts=True)
    assert none.memory_bytes == lean.memory_bytes
    with pytest.raises(RunResourceError, match=f"about {lean.memory_bytes / 1e9:.1f} GB"):
        check_resources(none, tmp_path / "out")


@pytest.mark.parametrize("mode", ["full speed", "thrifty"])
@pytest.mark.parametrize("wet", [True, False])
def test_c1_check_states_the_memory_that_the_start_of_the_run_states(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, wet: bool, mode: str
) -> None:
    """A dry plate and a pool, on a pretended 8 GB, within 2 %: `orss check` compiles nothing,
    so what it takes the scene to be made of is compared with what the plan finds."""
    _pretend(monkeypatch, 8)
    scene = water_pool() if wet else plate_scene()
    path = write_run(scene, sensor_document(pixels=256, gsd_m=0.02), samples_per_pixel=8)
    bundle = load_run_bundle(path)
    _keeping(monkeypatch, budget_gb=1000 if mode == "full speed" else 0.001)
    check = estimate_run(bundle, restarts=True)
    if mode == "thrifty":  # the program that was started again, where the run is planned
        monkeypatch.setattr(estimate_module._os, "large_blocks_are_kept", lambda: False)
        monkeypatch.setattr(estimate_module._os, "is_thrifty", lambda: True)
    run = plan_run(bundle, path.parent).estimate
    assert check.thrifty is run.thrifty is (mode == "thrifty")
    assert check.memory_bytes == pytest.approx(run.memory_bytes, rel=0.02, abs=0)


def _rays_taken(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, scene: dict[str, Any]
) -> tuple[renderer.Rays, renderer.Rays]:
    """What `orss check` and the start of the run take one way of a sample to leave."""
    taken: list[renderer.Rays] = []
    figures = renderer.tile_figures

    def spy(*args: Any, **kw: Any) -> Any:
        rays = inspect.signature(figures).bind(*args, **kw).arguments.get("rays")
        if rays is not None:
            taken.append(rays)
        return figures(*args, **kw)

    monkeypatch.setattr(renderer, "tile_figures", spy)
    monkeypatch.setattr(estimate_module, "tile_figures", spy)
    path = write_run(scene, sensor_document(pixels=64), samples_per_pixel=8)
    bundle = load_run_bundle(path)
    estimate_run(bundle)
    check = taken[-1]
    plan_run(bundle, path.parent)
    return check, taken[-1]


def test_c1_check_takes_a_pool_for_what_it_is(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    check, run = _rays_taken(write_run, monkeypatch, water_pool())
    assert check == run
    assert check.per_pixel > 0


def test_c1_check_counts_the_spectra_of_a_split_camera_hit(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without compiling the run's scene it counts a spectrum for each material of the
    surface that has most (WP-1.16k), no fewer than the plan."""
    scene = layered_scene()
    check, run = _rays_taken(write_run, monkeypatch, scene)
    # the ground's two bases and two layers; five materials of the scene are in use
    assert check.spectra_per_hit == 4
    assert check.spectra_per_hit >= run.spectra_per_hit > 0


#: who plans for a process that starts itself again where that is needed: `orss run` (by
#: ``run_file``), the ``render.run`` job, its estimate, and whether such a job would start
_RESTARTS = {
    "services/geometry/run.py:quality",  # inside run_qualities
    "services/geometry/run.py:run_qualities",
    "services/run/api.py:run_file",
    "services/run/job.py:estimate_render_run",
    "services/run/job.py:needs_thrift",
    "services/run/job.py:render_run",
}


def test_c1_only_callers_that_restart_plan_without_kept_blocks() -> None:
    """A new caller that asks for it must start its process again (``_os.restart_thrifty``) and
    be listed here; every other one is planned with kept blocks."""
    root = Path(estimate_module.__file__).parents[2]
    found = set()
    for path in root.rglob("*.py"):
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(function, ast.FunctionDef):
                continue
            for node in ast.walk(function):
                if isinstance(node, ast.Call) and any(k.arg == "restarts" for k in node.keywords):
                    found.add(f"{path.relative_to(root).as_posix()}:{function.name}")
    found.discard("services/run/estimate.py:estimate_run")  # it passes its own on
    assert found == _RESTARTS


def test_a_gas_table_s_two_sky_shapes_are_counted(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a gas table the atmosphere has two sky shapes more, which the renderer traces."""
    bundle = load_run_bundle(
        write_run(plate_scene(), sensor_document(pixels=128), atmosphere="midlatitude_summer_clear")
    )
    monkeypatch.setenv("ORSS_GAS_TABLE", "")
    without = estimate_run(bundle)
    monkeypatch.setenv("ORSS_GAS_TABLE", "gas_table.npz")  # counted by name, not read
    with_gas = estimate_run(bundle)
    assert with_gas.scratch_bytes > without.scratch_bytes  # the transfer of two bases more
    assert estimate_module.sky_bases(True) == estimate_module.sky_bases(False) + 2
