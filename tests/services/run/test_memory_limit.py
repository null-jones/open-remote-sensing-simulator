"""WP-1.16j: a memory limit given in ``ORSS_MEMORY_BUDGET_GB`` is planned for: fewer tiles at
once and a smaller budget for their histories, never other samples, tiles or results."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from tests.services.run.test_live import layered_scene
from tests.services.run.test_streamed import _layers

from orss import rust_core
from orss.errors import RunResourceError
from orss.render import renderer, rust_loop
from orss.services.run import estimate as estimate_module
from orss.services.run import plan as planning
from orss.services.run.estimate import RunEstimate, estimate_run
from orss.services.run.execute import execute_run
from orss.services.run.pipeline import check_resources
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

LIMIT = "ORSS_MEMORY_BUDGET_GB"


@pytest.fixture(autouse=True)
def machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine of 8 processors and 24 GiB with no limit given, wherever the test runs."""
    pages = 24 * 2**30 // 4096
    monkeypatch.setattr(
        renderer.os, "sysconf", lambda name: {"SC_PHYS_PAGES": pages}.get(name, 4096)
    )
    monkeypatch.setattr(renderer.os, "cpu_count", lambda: 8)
    monkeypatch.delenv(LIMIT, raising=False)


def _limit(monkeypatch: pytest.MonkeyPatch, bytes_: float) -> None:
    monkeypatch.setenv(LIMIT, repr(bytes_ / 1e9))


def _many_tiles(write_run: RunWriter) -> Path:
    """Nine tiles of 128 px, several of which the machine traces at once."""
    return write_run(layered_scene(), sensor_document(pixels=384, gsd_m=0.05), samples_per_pixel=8)


def _smallest(path: Path, monkeypatch: pytest.MonkeyPatch) -> RunEstimate:
    """The plan under a limit nothing fits."""
    _limit(monkeypatch, 1e6)
    return estimate_run(load_run_bundle(path))


def test_wp116j_without_a_limit_or_within_it_the_plan_is_as_before(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16j AC4: nothing is chosen for the renderer, which decides as it always did."""
    path = _many_tiles(write_run)
    free = estimate_run(load_run_bundle(path))
    assert (free.tiles_in_flight, free.history_budget_bytes) == (0, 0)
    _limit(monkeypatch, 1e12)
    assert estimate_run(load_run_bundle(path)) == free
    assert plan_run(load_run_bundle(path), path.parent).estimate.tiles_in_flight == 0


def test_wp116j_a_plan_that_fits_is_not_held_to_the_documents_smaller_one(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16j AC4: where the documents alone exceed the limit and the whole plan fits it,
    nothing of the documents' smaller plan is kept."""
    path = _many_tiles(write_run)
    real = planning.estimate_run

    def documents(*args: Any, **kw: Any) -> Any:
        return replace(real(*args, **kw), tiles_in_flight=3, history_budget_bytes=5, thrifty=True)

    monkeypatch.setattr(planning, "estimate_run", documents)
    estimate = plan_run(load_run_bundle(path), path.parent).estimate
    assert (estimate.tiles_in_flight, estimate.history_budget_bytes, estimate.thrifty) == (
        0,
        0,
        False,
    )


@pytest.mark.parametrize("given", ["12GB", "4,5", "nan", "inf", "0", "-3"])
def test_wp116j_an_unreadable_limit_is_refused_saying_what_is_valid(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    """WP-1.16j: it is not ignored."""
    monkeypatch.setenv(LIMIT, given)
    with pytest.raises(RunResourceError, match=r"such as 12 or 4\.5"):
        estimate_run(load_run_bundle(_many_tiles(write_run)))


def test_wp116j_a_limit_is_met_with_fewer_tiles_then_refused_with_what_would_do(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """WP-1.16j AC1, AC6: every limit from the machine's plan down to one tile is met by a
    plan within it, with no fewer tiles for a larger one; below that the refusal names the
    smallest limit that would do, in words, and that limit does."""
    path = _many_tiles(write_run)
    bundle = load_run_bundle(path)
    free = estimate_run(bundle)
    least = _smallest(path, monkeypatch)
    assert least.tiles_in_flight == 1
    assert least.memory_bytes < 0.8 * free.memory_bytes
    found = []
    for share in (0.0, 0.25, 0.5, 0.75):
        budget = least.memory_bytes + share * (free.memory_bytes - least.memory_bytes)
        _limit(monkeypatch, budget + 1)
        estimate = estimate_run(bundle)
        assert estimate.memory_bytes <= budget + 1
        assert estimate.samples_per_pixel == free.samples_per_pixel
        assert "to keep to the memory limit, so slower" in estimate.describe()
        check_resources(estimate, tmp_path / "out")
        found.append((estimate.tiles_in_flight, estimate.history_budget_bytes))
    assert [t for t, _ in found] == sorted(t for t, _ in found)
    assert found[0][0] == 1 < found[-1][0]

    _limit(monkeypatch, 0.6 * least.memory_bytes)
    with pytest.raises(RunResourceError) as refused:
        check_resources(estimate_run(bundle), tmp_path / "out")
    would_do = math.ceil(least.memory_bytes / 1e8) / 10
    assert f"one tile at a time: a limit of {would_do:.1f} GB would do" in str(refused.value)
    monkeypatch.setenv(LIMIT, f"{would_do:.1f}")
    check_resources(estimate_run(bundle), tmp_path / "out")
    check_resources(plan_run(bundle, path.parent).estimate, tmp_path / "out")


def test_wp116j_a_tight_limit_is_met_by_a_program_that_keeps_no_blocks(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16j AC1: where it can be started again, the smallest plan is that of the program
    that keeps no freed blocks, so what it adds after the check finds the same room there."""
    path = _many_tiles(write_run)
    bundle = load_run_bundle(path)
    monkeypatch.setattr(estimate_module._os, "large_blocks_are_kept", lambda: True)
    monkeypatch.setattr(estimate_module._os, "can_be_thrifty", lambda: True)
    _limit(monkeypatch, 1e6)
    again, library = estimate_run(bundle, restarts=True), estimate_run(bundle)
    assert again.thrifty
    assert not library.thrifty
    assert again.memory_bytes < library.memory_bytes


@pytest.mark.parametrize("tiles", [1, 3])
def test_wp116j_a_limit_changes_no_value(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tiles: int
) -> None:
    """WP-1.16j AC3: every layer and the picture, bit for bit; the renderer is given the plan's
    tiles and history budget, not other samples or tiles."""
    path = _many_tiles(write_run)
    bundle = load_run_bundle(path)
    plan = plan_run(bundle, path.parent)
    execute_run(plan, tmp_path / "free")
    least = _smallest(path, monkeypatch)
    one = plan_run(bundle, path.parent).estimate
    most = plan.estimate.memory_bytes
    budget = one.memory_bytes + (tiles - 1) / 4 * (most - one.memory_bytes) + 1
    _limit(monkeypatch, budget)
    limited = plan_run(bundle, path.parent)
    assert least.tiles_in_flight == 1
    assert 1 <= limited.estimate.tiles_in_flight < 8
    assert (limited.estimate.tiles_in_flight > 1) == (tiles > 1)
    used: list[renderer.RenderSettings] = []
    inner = renderer.Renderer.trace_tile

    def spy(self: renderer.Renderer, *args: object, **kw: object) -> object:
        used.append(self.settings)
        return inner(self, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(renderer.Renderer, "trace_tile", spy)
    execute_run(limited, tmp_path / "limited")
    assert {(s.workers, s.history_budget_bytes) for s in used} == {
        (limited.estimate.tiles_in_flight, limited.estimate.history_budget_bytes)
    }
    free, held = _layers(tmp_path / "free"), _layers(tmp_path / "limited")
    assert free.keys() == held.keys()
    for name, expected in free.items():
        assert expected.tobytes() == held[name].tobytes(), name
    picture = "quicklook.png"
    assert (tmp_path / "free" / picture).read_bytes() == (
        tmp_path / "limited" / picture
    ).read_bytes()


_MEASURED = """
import resource, sys
from pathlib import Path
from orss.services.run.execute import execute_run
from orss.services.run.pipeline import check_resources
from orss.services.run import plan as planning
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

path, out = Path(sys.argv[1]), Path(sys.argv[2])
plan = plan_run(load_run_bundle(path), path.parent)
check_resources(plan.estimate, out)
execute_run(plan, out)
scale = 1 if sys.platform == "darwin" else 1024
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale, plan.estimate.tiles_in_flight)
"""


def _large_picture(write_run: RunWriter) -> Path:
    """One band and one sample: the picture and the layers outweigh the tiles."""
    sensor = sensor_document(pixels=3072)
    sensor["bands"]["items"] = sensor["bands"]["items"][:1]
    return write_run(plate_scene(), sensor, samples_per_pixel=1, name="large")


def _many_materials(write_run: RunWriter, count: int = 1000) -> Path:
    """Truth layers of ``count`` materials at 512 px, a box of each."""
    scene = plate_scene()
    scene["objects"] = {}
    for i in range(1, count):
        scene["materials"][f"m{i}"] = {"reflectance": 0.2 + 0.5 * i / count}
        scene["objects"][f"o{i}"] = {
            "geometry": {"type": "box", "size_m": [0.3, 0.3, 0.3]},
            "transform": {"translation_m": [(i % 40) * 3.0 - 60, (i // 40) * 3.0 - 40, 0.15]},
            "material": f"m{i}",
            "semantic_class": "building",
            "instance_id": i,
        }
    return write_run(scene, sensor_document(pixels=512), samples_per_pixel=1, name="many")


def test_wp116k_a_large_picture_is_counted_however_few_the_tiles(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What puts the picture together is never taken off for tiles that are then not traced."""
    path = write_run(plate_scene(), sensor_document(pixels=3072), samples_per_pixel=1)
    checked = _smallest(path, monkeypatch)
    assert not checked.streamed
    # the scratch files it maps, and beside them what puts the picture together
    least = renderer.PROCESS_BYTES + checked.scratch_bytes
    least += estimate_module.memory_beside_renderer(3072**2)
    assert checked.memory_bytes >= least
    assert plan_run(load_run_bundle(path), path.parent).estimate.memory_bytes >= least


def test_wp116k_the_truth_layers_of_each_tile_are_counted(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """28 bytes per pixel and material: at least one 128 px tile's worth for 998 more, in the
    check and in the plan."""
    found = {}
    for count in (2, 1000):
        path = _many_materials(write_run, count)
        checked = _smallest(path, monkeypatch).memory_bytes
        planned = plan_run(load_run_bundle(path), path.parent).estimate.memory_bytes
        found[count] = (checked, planned)
    for few, many in zip(found[2], found[1000], strict=True):
        assert many - few >= 28 * 128 * 128 * 998


@pytest.mark.parametrize("core", ["python", "rust"])
def test_wp116k_the_check_of_layered_ground_takes_the_loop_of_the_plan(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, core: str
) -> None:
    """The check before loading is no more than a twentieth from the plan, so it refuses no
    run that the plan would fit."""
    if core == "rust" and rust_core.module() is None:
        pytest.skip("the Rust core is not built")
    monkeypatch.setenv("ORSS_CORE", core)
    path = _many_tiles(write_run)
    checked = _smallest(path, monkeypatch).memory_bytes
    planned = plan_run(load_run_bundle(path), path.parent).estimate.memory_bytes
    assert checked == pytest.approx(planned, rel=0.05, abs=0)


def test_wp116k_the_check_counts_the_rust_copy_of_the_meshes(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """3 million triangles: 197 bytes each more where the Rust loop traces."""
    scene = plate_scene()
    scene["objects"] = {
        "tree": {
            "geometry": {"type": "mesh", "path": "tree.glb"},
            "material": "grey",
            "semantic_class": "tree",
            "instance_id": 1,
        }
    }
    path = write_run(scene, sensor_document(pixels=64), name="mesh")
    monkeypatch.setattr(estimate_module, "count_mesh_triangles", lambda _: 3_000_000)
    found = {}
    for traces in (False, True):
        monkeypatch.setattr(rust_loop, "chosen", lambda traces=traces: traces)
        monkeypatch.setattr(renderer, "history_bytes", lambda *a, **k: 0)
        found[traces] = estimate_run(load_run_bundle(path), scene_dir=path.parent).memory_bytes
    assert found[True] - found[False] >= 197 * 3_000_000


@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
@pytest.mark.parametrize("core", ["python", "rust"])
@pytest.mark.parametrize("case", ["layered", "large picture", "many materials"])
def test_wp116j_the_measured_peak_keeps_to_the_limit(
    write_run: RunWriter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
    core: str,
) -> None:
    """WP-1.16j AC2: a run in a process of its own under the smallest limit that is accepted
    stays below that limit and a tenth; so does one whose picture (WP-1.16k) or truth layers
    are large beside its tiles."""
    if core == "rust" and rust_core.module() is None:
        pytest.skip("the Rust core is not built")
    monkeypatch.setenv("ORSS_CORE", core)
    path = {
        "layered": _many_tiles,
        "large picture": _large_picture,
        "many materials": _many_materials,
    }[case](write_run)
    least = _smallest(path, monkeypatch)
    _limit(monkeypatch, 1e6)
    needed = plan_run(load_run_bundle(path), path.parent).estimate.memory_bytes
    limit = max(needed, least.memory_bytes) + 10**7
    environment = {**os.environ, LIMIT: repr(limit / 1e9), "MallocLargeCache": "0"}
    found = subprocess.run(
        [sys.executable, "-c", _MEASURED, str(path), str(tmp_path / "out")],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    peak, tiles = int(found[0]), int(found[1])
    assert tiles >= 1
    assert peak < 1.1 * limit, (peak, limit)


def test_wp116k_without_a_limit_mapped_scratch_never_refuses_a_run(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system writes mapped files out where memory is short, so without a given limit they
    count only where the budget has room; under a limit all of them count."""
    sensor = sensor_document(pixels=512)
    sensor["bands"] = {
        "type": "regular",
        "start_nm": 400.0,
        "stop_nm": 2500.0,
        "step_nm": 5.0,
        "fwhm_nm": 6.0,
    }
    path = write_run(plate_scene(), sensor, atmosphere="midlatitude_summer_clear", name="cube")
    free = estimate_run(load_run_bundle(path))
    budget = estimate_module.memory_budget_bytes()
    assert not free.streamed
    assert free.mapped_bytes > 1e9
    assert (free.tiles_in_flight, free.history_budget_bytes) == (0, 0)
    assert free.memory_bytes <= budget
    held = _smallest(path, monkeypatch)
    assert held.memory_bytes > renderer.PROCESS_BYTES + held.mapped_bytes
