"""WP-1.3g finding 1: loading a pack of the size of the default pack built from the full
OpenSpecLib release is fast and light.

Measured on the development machine (Apple silicon, macOS, pyarrow 26.0.1) for the real default
pack (24,652 spectra, grid 400 to 2500 nm at 5 nm): before this package 5.9 s and 1,148 MB peak
(baseline 96 MB); after 0.81 s and 259 MB peak (baseline 86 MB). This test uses a synthetic pack
of 25,000 spectra of 421 points whose values are random (they do not compress, as real values
barely do), in a subprocess so that ``ru_maxrss`` is that of the load alone.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from packkit import GRID, direct_pack

from orss.core import SpectralGrid

PROBE = Path(__file__).parent / "loadprobe.py"


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
@pytest.mark.slow
def test_a_default_sized_pack_loads_in_seconds_and_a_fraction_of_the_old_memory(
    tmp_path: Path,
) -> None:
    """Finding 1: 25,000 spectra at 5 nm load in under 20 s (measured about 0.6 s; margin more
    than 30) and add under 700 MB of peak memory (measured about 85 MB for this synthetic pack,
    whose strings are short; the old loader added over 1,000 MB for the real pack, so the bound is
    below the old figure and eight times the new one)."""
    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    warmup = direct_pack(4, GRID).save(tmp_path / "warm.parquet")
    path = direct_pack(25_000, grid).save(tmp_path / "big.parquet")
    run = subprocess.run(
        [sys.executable, str(PROBE), str(warmup), str(path), "{}"],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report["outcome"] == "loaded 25000 spectra"
    assert report["seconds"] < 20
    assert report["delta_mb"] < 700
