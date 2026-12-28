"""WP-1.16k: what a camera hit of layered ground can be split into is counted from the
surfaces the documents compose, not from every material of the scene."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document
from tests.services.run.test_live import layered_scene

from orss.render.split import spectra_per_hit
from orss.services.run import estimate as estimate_module
from orss.services.run.materials import used_materials
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle


def test_wp116k_the_split_counted_from_the_documents_covers_the_compiled_one(
    write_run: RunWriter,
) -> None:
    """WP-1.16k: no fewer spectra than the compiled scene can split a hit into, and no more
    than twice every material, which was counted before."""
    path = write_run(layered_scene(), sensor_document(pixels=32))
    bundle = load_run_bundle(path)
    scene = plan_run(bundle, path.parent).scene
    assert scene.layered is not None
    compiled = spectra_per_hit(scene.materials, scene.layered)
    unknown = 2 * len(used_materials(bundle.expanded_scene))
    found = estimate_module.surface_spectra(bundle.expanded_scene, unknown)
    assert 1 < compiled <= found < unknown


def test_wp116k_without_surfaces_that_can_be_composed_the_bound_is_kept(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16k: where composing needs the terrain's heights, every material is counted."""

    def refuse(*args: object, **kw: object) -> None:
        raise estimate_module.OrssError("needs heights")

    bundle = load_run_bundle(write_run(plate_scene(), sensor_document(pixels=32)))
    monkeypatch.setattr(estimate_module, "compile_surfaces", refuse)
    assert estimate_module.surface_spectra(bundle.expanded_scene, 17) == 17


#: read before the tests' own setting empties it
_LIBRARY = os.environ.get("ORSS_ASSET_LIBRARY", "")

#: the Studio's car park example at Quick on a pretended 8 GiB machine, in a process of its own
_ON_EIGHT_GIB = """
import os, resource, sys
from pathlib import Path
from orss.render import renderer
pages = 8 * 2**30 // 4096
renderer.os.sysconf = lambda name: {"SC_PHYS_PAGES": pages}.get(name, 4096)
from orss.services.car_park_example import save_car_park_example
from orss.services.projects import create_project
from orss.services.run.estimate import estimate_run, memory_budget_bytes
from orss.services.run.execute import execute_run
from orss.services.run.pipeline import check_resources
from orss.services.run.plan import load_run, plan_run

if __name__ == "__main__":
    root = Path(sys.argv[1])
    create_project(root, name="cp")
    save_car_park_example(root, author="test")
    documents = root / "documents"
    path = documents / "car_park.run.yaml"
    path.write_text((documents / "runs" / "car_park.yaml").read_text())
    bundle, pack = load_run(str(path))
    checked = estimate_run(bundle, preview=True, scene_dir=documents / "scenes")
    check_resources(checked, root / "out")
    plan = plan_run(bundle, documents, preview=True, pack=pack)
    check_resources(plan.estimate, root / "out")
    execute_run(plan, root / "out")
    scale = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    print(peak, plan.estimate.memory_bytes, checked.memory_bytes, memory_budget_bytes())
"""


@pytest.mark.slow
@pytest.mark.external
@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
@pytest.mark.parametrize("loop", ["python", "rust"])
def test_wp116k_the_car_park_example_runs_on_an_8_gib_machine(tmp_path: Path, loop: str) -> None:
    """WP-1.16k AC2, AC4: the Studio's example at Quick is accepted within 80 % of 8 GiB, by
    both loops, and measures below its plan."""
    if not _LIBRARY:
        pytest.skip("needs the asset library (ORSS_ASSET_LIBRARY)")
    script = tmp_path / "on_eight_gib.py"
    script.write_text(_ON_EIGHT_GIB)
    environment = {
        **os.environ,
        "MallocLargeCache": "0",
        "ORSS_CORE": loop,
        "ORSS_ASSET_LIBRARY": _LIBRARY,
    }
    environment.pop("ORSS_MEMORY_BUDGET_GB", None)
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "cp")],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    peak, planned, checked, budget = (int(v) for v in done.stdout.split()[-4:])
    assert peak < planned <= budget, (peak, planned, budget)
    assert peak < checked <= budget
