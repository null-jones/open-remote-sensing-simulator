"""Untrusted mesh files: refused with a RenderError, and never a crash of the process."""

import subprocess
import sys
from pathlib import Path

import pytest
from tests.render.hostile_meshes import glb, patched

from orss.render.meshio import load_mesh

ROOT = Path(__file__).resolve().parents[2]


def run(fuzz_cases: int) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "tests.render.hostile_meshes", str(fuzz_cases)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    last = done.stderr.strip().splitlines()[-1:]
    assert done.returncode == 0, f"status {done.returncode} at {last}: {done.stdout[-3000:]}"


def test_hostile_offsets_strides_and_damaged_files_are_refused():
    run(300)


@pytest.mark.slow
def test_longer_fuzz_of_the_three_readers():
    run(20_000)


def test_the_patching_itself_leaves_a_readable_file():
    assert len(load_mesh(patched("accessors", 0, "byteOffset", 0), "a.glb").faces) == 2
    assert len(load_mesh(glb(), "a.glb").faces) == 2
