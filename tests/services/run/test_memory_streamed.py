"""WP-1.16h with WP-1.17: a run whose tiles are split and that is written as its tiles come,
and cancelling and progress while they are."""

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

from .conftest import RunWriter
from .test_streamed import _case, _files, _layers

#: the streamed, split run in a process of its own: its peak resident memory and its estimate
_MEASURED = """
import resource, sys
from pathlib import Path
from orss.services.run import estimate
from orss.services.run.execute import execute_run
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

estimate.STREAM_ABOVE_BYTES = 0
path, out = Path(sys.argv[1]), Path(sys.argv[2])
plan = plan_run(load_run_bundle(path), path.parent)
assert plan.estimate.streamed
execute_run(plan, out)
scale = 1 if sys.platform == "darwin" else 1024
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale, plan.estimate.memory_bytes)
"""


def test_c2_a_split_streamed_run_is_the_split_run_held_in_scratch_files(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every tile above the limit, so traced in parts: the streamed run writes the store and
    the picture of the run that holds the whole image, byte for byte."""
    monkeypatch.setattr(renderer_module, "HISTORY_LIMIT_BYTES", 100_000)
    path = _case(write_run, name="split")
    execute_run(plan_run(load_run_bundle(path), path.parent), tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    plan = plan_run(load_run_bundle(path), path.parent)
    assert plan.estimate.streamed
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


@pytest.mark.parametrize("streamed", [False, True])
def test_c4_progress_never_goes_back_and_a_split_run_can_be_cancelled(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """A stopped block reports nothing, so what is told only grows; cancelling while quarters
    are traced leaves nothing behind."""
    monkeypatch.setattr(renderer_module, "HISTORY_LIMIT_BYTES", 100_000)
    if streamed:
        monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    splits: list[int] = []
    inner = renderer_module.Renderer._leaves

    def spy(self: Any, block: Any, noise: Any) -> Any:
        splits.append(block[2] * block[3])
        yield from inner(self, block, noise)

    monkeypatch.setattr(renderer_module.Renderer, "_leaves", spy)
    path = _case(write_run, name="cancel")
    plan = plan_run(load_run_bundle(path), path.parent)
    told: list[float] = []
    execute_run(plan, tmp_path / "out", progress=lambda share, text: told.append(share))
    assert len(set(splits)) > 1  # quarters were traced
    assert told == sorted(told)

    class StopError(Exception):
        pass

    def stop() -> None:
        if splits and splits[-1] < max(splits):
            raise StopError

    splits.clear()
    with pytest.raises(StopError):
        execute_run(plan, tmp_path / "stopped", check_cancelled=stop)
    assert not (tmp_path / "stopped").exists()
