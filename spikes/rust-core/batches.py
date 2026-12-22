"""How many points at a time the layered surfaces are asked for in a small run, and their cost.

    python spikes/rust-core/batches.py WORK [ROWS SPP]

Runs the worn car park once with an empty store of shapes and once with a filled one. Prints
JSON: calls, points and CPU seconds by the size of the batch.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import scenes

import orss.services.run.pipeline as pipeline
import orss.services.run.plan as plan
from orss.scene.layered import CompiledSurface

EDGES = (16, 64, 256, 1024, 4096, 1 << 30)


def main(work: Path, rows: int, spp: int) -> dict:
    path = scenes.run_file("worn_car_park", work, rows, rows, spp)
    bundle, pack = plan.load_run(path)
    made = plan.plan_run(bundle, path.parent, pack=pack, leaves=plan.open_leaves(None))
    table: dict = {}
    original = CompiledSurface.weights

    def weights(self, points):
        start = time.thread_time()
        out = original(self, points)
        size = next(e for e in EDGES if len(points) <= e)
        row = table.setdefault(size, [0, 0, 0.0])
        row[0] += 1
        row[1] += len(points)
        row[2] += time.thread_time() - start
        return out

    CompiledSurface.weights = weights
    out = {}
    for name in ("first", "again"):
        table.clear()
        start = time.process_time()
        pipeline.execute_run(made, work / "out_batches")
        total = time.process_time() - start
        shutil.rmtree(work / "out_batches")
        out[name] = {
            "run_cpu_s": round(total, 2),
            "layered_cpu_s": round(sum(r[2] for r in table.values()), 2),
            "up_to_points": {k: {"calls": r[0], "points": r[1], "cpu_s": round(r[2], 2)}
                             for k, r in sorted(table.items())},
        }  # fmt: skip
    return out


if __name__ == "__main__":
    sizes = [int(v) for v in sys.argv[2:]] or [64, 16]
    print(json.dumps(main(Path(sys.argv[1]).resolve(), *sizes), indent=1))  # noqa: T201
