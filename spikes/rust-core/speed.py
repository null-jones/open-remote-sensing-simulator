"""CPU time a point of the noise in Python and in the Rust core, crossing included (WP-1.16b).

    mise exec -- uv run --no-sync python spikes/rust-core/speed.py

Needs orss-core installed. Each figure is the least CPU time of five repeats, each of at least
0.2 s. The distribution table is built before timing.
"""

import os
import sys
import time

import numpy as np

from orss.scene.surface.noise import Warp, uniform_noise

SCALES_M = (5.0, 1.6, 0.4)


def microseconds_a_point(call, points: np.ndarray) -> float:
    call(points)
    loops = 1
    while True:
        start = time.process_time()
        for _ in range(loops):
            call(points)
        if time.process_time() - start >= 0.2:
            break
        loops *= 4
    least = np.inf
    for _ in range(5):
        start = time.process_time()
        for _ in range(loops):
            call(points)
        least = min(least, time.process_time() - start)
    return least / loops / len(points) * 1e6


def main() -> None:
    calls = {
        "uniform_noise, 3 octaves": lambda p: uniform_noise(p, 1, SCALES_M),
        "one warp": lambda p: Warp(0.4, 2.0).apply(p, 1),
    }
    sys.stdout.write(
        "| Function | Points | Python | Rust | Times faster |\n|---|---|---|---|---|\n"
    )
    for name, call in calls.items():
        for n in (256, 4096, 262_144):
            points = np.random.default_rng(3).uniform(-100.0, 100.0, (n, 2))
            seconds = {}
            for core in ("python", "rust"):
                os.environ["ORSS_CORE"] = core
                seconds[core] = microseconds_a_point(call, points)
            ratio = seconds["python"] / seconds["rust"]
            sys.stdout.write(
                f"| {name} | {n:,} | {seconds['python']:.3f} | {seconds['rust']:.3f} "
                f"| {ratio:.1f} |\n"
            )


if __name__ == "__main__":
    main()
