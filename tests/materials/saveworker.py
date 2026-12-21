"""Run in a subprocess by ``test_pack_save.py``: save a pack to a shared name in many rounds.

Usage: ``python saveworker.py DIRECTORY WORKER ROUNDS START_EPOCH OVERWRITE``. Round ``r`` starts
at ``START_EPOCH + 0.5 * r`` (wall clock, so every worker calls ``save`` at the same moment) and
saves a pack whose content depends on ``WORKER`` to ``DIRECTORY/race<r>.parquet``. Prints one JSON
line per round: ``{"round", "worker", "outcome"}``, outcome ``ok``, ``exists`` or an error name.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def main() -> None:
    from packkit import direct_pack

    from orss.core import SpectralGrid
    from orss.errors import PackExistsError

    directory, worker, rounds, start, overwrite = sys.argv[1:6]
    grid = SpectralGrid(np.arange(400.0, 700.0, 10.0))
    pack = direct_pack(4, grid, name=f"worker {worker}")
    for index in range(int(rounds)):
        while time.time() < float(start) + 0.5 * index:
            time.sleep(0.0005)
        try:
            pack.save(Path(directory) / f"race{index}.parquet", overwrite=overwrite == "1")
            outcome = "ok"
        except PackExistsError:
            outcome = "exists"
        except Exception as exc:
            outcome = f"{type(exc).__name__}: {exc}"
        sys.stdout.write(
            json.dumps({"round": index, "worker": int(worker), "outcome": outcome}) + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
