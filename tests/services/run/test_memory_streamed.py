"""WP-1.16g with WP-1.17: a run whose tiles are split and that is written as its tiles come,
and one pilot of the scene a run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.render import renderer as renderer_module
from orss.services.run import estimate as estimate_module
from orss.services.run.execute import execute_run
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, plate_scene, sensor_document
from .test_streamed import _case, _files, _layers

#: the streamed, split run in a process of its own: its peak resident memory and its estimate
_MEASURED = """
import resource, sys
from pathlib import Path
from orss.render import renderer
from orss.services.run import estimate
from orss.services.run.execute import execute_run
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

renderer.TILE_LIMIT_BYTES = 1
estimate.STREAM_ABOVE_BYTES = 0
path, out = Path(sys.argv[1]), Path(sys.argv[2])
plan = plan_run(load_run_bundle(path), path.parent)
assert plan.estimate.streamed
execute_run(plan, out)
scale = 1 if sys.platform == "darwin" else 1024
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale, plan.estimate.memory_bytes)
"""


def test_a_split_streamed_run_is_the_split_run_held_in_scratch_files(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every tile above the limit, so tiles of 16 px: the streamed run writes the store and the
    picture of the run that holds the whole image, byte for byte, and its plan counts the
    unfinished chunks with blocks of 16 rows, not of a whole tile."""
    monkeypatch.setattr(renderer_module, "TILE_LIMIT_BYTES", 1)
    path = _case(write_run, name="split")
    execute_run(plan_run(load_run_bundle(path), path.parent), tmp_path / "whole")
    heights: list[int | None] = []
    counted = estimate_module._unfinished_chunk_bytes

    def spy(arrays: Any, rows: int, columns: int, block_rows: int | None) -> int:
        heights.append(block_rows)
        return counted(arrays, rows, columns, block_rows)

    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    monkeypatch.setattr(estimate_module, "_unfinished_chunk_bytes", spy)
    plan = plan_run(load_run_bundle(path), path.parent)
    assert plan.estimate.streamed
    assert heights[-1] == 16
    execute_run(plan, tmp_path / "blocks")
    whole, blocks = _layers(tmp_path / "whole"), _layers(tmp_path / "blocks")
    for name, expected in whole.items():
        assert np.array_equal(blocks[name], expected, equal_nan=expected.dtype.kind == "f"), name
    a, b = _files(tmp_path / "whole"), _files(tmp_path / "blocks")
    assert a["quicklook.png"] == b["quicklook.png"]


def test_a_split_streamed_run_stays_below_its_estimate(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """The peak resident memory of the process (``ru_maxrss``) against the plan's figure."""
    path = _case(write_run, name="measured")
    done = subprocess.run(
        [sys.executable, "-c", _MEASURED, str(path), str(tmp_path / "out")],
        capture_output=True,
        text=True,
        check=True,
    )
    peak, estimate = (float(x) for x in done.stdout.split()[-2:])
    assert peak < estimate, f"peak {peak / 2**20:.0f} MiB, estimate {estimate / 2**20:.0f} MiB"


@pytest.mark.parametrize("atmosphere", ["none", "midlatitude_summer_clear"])
def test_planning_and_rendering_pilot_the_scene_once(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, atmosphere: str
) -> None:
    """A 64 px frame is above the size that is piloted."""
    made = []
    history_load = renderer_module.history_load
    monkeypatch.setattr(
        renderer_module, "history_load", lambda found: made.append(1) or history_load(found)
    )
    path = write_run(
        plate_scene(), sensor_document(pixels=64), atmosphere=atmosphere, samples_per_pixel=16
    )
    plan = plan_run(load_run_bundle(path), path.parent)
    assert len(made) == 1
    execute_run(plan, tmp_path / "out")
    assert len(made) == 1
