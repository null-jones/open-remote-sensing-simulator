"""The lawn's layered ground in Python and in Rust: the same weights, and the time of each.

    cargo build --release --offline --manifest-path spikes/rust-core/ground/Cargo.toml
    python spikes/rust-core/ground_compare.py WORK

Python's field parameters, tables, segments and random spots are written to a text file, which
the Rust program reads; every value at a point is then worked out by each side on its own.
Prints JSON.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from growth import compiled_ground, cpu

from orss.scene.surface import noise, weights
from orss.scene.surface._scatter import TILE_M

PROGRAM = Path(__file__).parent / "ground/target/release/ground"
SEED = 20261222
HALF_M = 12.0


def words(*values: object) -> str:
    return " ".join(repr(float(v)) if isinstance(v, float) else str(v) for v in values)


def listed(rows: object) -> str:
    rows = np.asarray(rows, dtype=np.float64)
    return words(len(rows), *(float(v) for v in rows.ravel()))


def fractal(seed: int, scales: tuple[float, ...], amounts: tuple[float, ...] | None) -> str:
    amplitudes = noise._amplitudes(scales, amounts)
    return f"{seed} {listed(np.stack([scales, amplitudes], axis=1))}"


def uniform(seed: int, scales: tuple[float, ...], amounts: tuple[float, ...] | None = None) -> str:
    ratios = tuple(round(float(s / max(scales)), 6) for s in scales)
    amplitudes = tuple(round(float(a), 6) for a in noise._amplitudes(scales, amounts))
    low, step, levels = noise._distribution_table(ratios, amplitudes)
    return f"{fractal(seed, scales, amounts)} {words(float(low), float(step))} {listed(levels)}"


def warps(seed: int, items: tuple[noise.Warp, ...]) -> str:
    out = [str(len(items))]
    for number, warp in enumerate(items):
        stream = noise.derive_seed(noise.derive_seed(seed, 300 + number), 200)
        scales = (warp.scale_m, warp.scale_m / 3.1)
        out.append(f"{float(warp.amplitude_m)!r} {fractal(stream, scales, None)}")
    return " ".join(out)


def lines(distance: object) -> str:
    a, b, _ = distance._index
    return f"{float(distance.max_m)!r} {listed(np.concatenate([a, b], axis=1))}"


def amount(product: object) -> str:
    if product is None:
        return "everywhere"
    (mask,) = product.fields
    fade = float(mask.distance_m if mask.fade_m is None else mask.fade_m)
    if type(mask).__name__ == "NearFootprints":
        rows, _ = mask._shapes
        return f"footprints {words(float(mask.distance_m), fade)} {listed(rows)}"
    return f"lines {fade!r} {lines(mask._distance)}"


def spots(field: object) -> str:
    """Every random spot that can reach the square, from the tiles Python keeps."""
    found = {}
    last = int(HALF_M // TILE_M)
    for ix in range(-last - 1, last + 1):
        for iy in range(-last - 1, last + 1):
            _, ((_, value),) = field._tiles._tile(ix, iy)
            held = dict(zip(value.__code__.co_freevars, value.__closure__, strict=True))
            centres, radius, strength, shape = (
                held[k].cell_contents for k in ("centres", "radius", "strength", "shape")
            )
            for n, centre in enumerate(centres):
                found[tuple(centre)] = [
                    *centre, radius[n], strength[n], *shape.amplitudes[n], *shape.phases[n]
                ]  # fmt: skip
    head = words(float(field.softness), float(field.core), float(field._reach_m + field._margin_m))
    return f"spots {head} {warps(field.seed, field._warps)} {listed(list(found.values()))}"


def field_words(field: object) -> str:
    kind = type(field).__name__
    if kind == "NoiseCover":
        plain = (field.cluster, field.modulation, field.grain_m, field.spread, field.strength)
        assert plain == (None, None, 0.0, 0.0, 1.0)  # noqa: S101
        return (
            f"noise {words(float(field.coverage), float(field.softness))} "
            f"{uniform(field.seed, field.scales_m, field.weights)} "
            f"{warps(field.seed, field.warps)} {amount(field.amount)}"
        )
    if kind == "Paths":
        assert (field.gauge_m, field.fade_m, field.vary) == (0.0, 0.0, 0.0)  # noqa: S101
        sizes = (field.width_m, field.softness_m, field.strength, field.patchiness)
        return (
            f"paths {words(*map(float, sizes))} {lines(field._distance)} "
            f"{warps(field.seed, field._warps)} "
            f"{uniform(noise.derive_seed(field.seed, 31), (4.0, 1.2, 0.3))}"
        )
    if kind == "Spots":
        assert (field.droplets, field.edge_m, field.cluster) == (0, 0.0, None)  # noqa: S101
        return spots(field)
    assert kind == "Markings"  # noqa: S101
    assert field.wear == 0.0  # noqa: S101
    assert field.extra_wear is None  # noqa: S101
    shape = field._geometry
    assert not len(shape.discs_xyr) + len(shape.arc_rows) + len(shape.triangle_xy)  # noqa: S101
    return "bars " + listed(np.column_stack([shape.bar_a, shape.bar_b, shape.bar_half]))


def paint_words(paint: object) -> str:
    out = [words(len(paint.rows), *paint.rows)]
    if len(paint.split) > 1:
        out.append(words(1, len(paint.split)))
        for n in range(len(paint.split)):
            out.append(uniform(noise.derive_seed(paint.seed, 500 + n), paint.scales_m))
        out.append(listed(weights._offsets(tuple(paint.shares), float(paint.sharpness))))
        out.append(repr(float(paint.sharpness)))
    else:
        out.append("0")
    out.append(str(len(paint.split)))
    for split in paint.split:
        out.append("0" if split is None else f"1 {uniform(split.seed, split.scales_m)}")
    return " ".join(out)


def write_spec(surface: object, path: Path) -> None:
    gradient = np.stack([noise._GRAD_X, noise._GRAD_Y], axis=1).ravel()
    parts = [words(*map(float, gradient)), str(len(surface._fields))]
    parts += [field_words(f) for f in surface._fields]
    parts.append(str(len(surface._paints)))
    parts += [paint_words(p) for p in surface._paints]
    path.write_text("\n".join(parts))


def child_cpu() -> float:
    use = resource.getrusage(resource.RUSAGE_CHILDREN)
    return use.ru_utime + use.ru_stime


def rust(work: Path, threads: int, repeats: int) -> tuple[float, float]:
    """``(CPU seconds of the whole process, least wall nanoseconds a point)``."""
    before = child_cpu()
    args = [PROGRAM, work / "ground.txt", work / "points.bin", work / "weights.bin"]
    done = subprocess.run(  # noqa: S603
        [*map(str, args), str(threads), str(repeats)], check=True, capture_output=True, text=True
    )
    return child_cpu() - before, float(done.stdout)


def python_threads(surface: object, points: np.ndarray, threads: int) -> tuple[float, float]:
    """``(CPU, wall)`` microseconds a point, each thread doing all the points."""
    wall, start = time.perf_counter(), time.process_time()
    pool = [threading.Thread(target=surface.weights, args=(points,)) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    count = threads * len(points) / 1e6
    return (time.process_time() - start) / count, (time.perf_counter() - wall) / count


def main(work: Path) -> dict:
    surface = compiled_ground(work, "lawn")
    n = 1 << 18
    points = np.random.default_rng(SEED).uniform(-HALF_M, HALF_M, (n, 2))
    expected = surface.weights(points).T
    write_spec(surface, work / "ground.txt")
    points.astype("<f8").tofile(work / "points.bin")

    out: dict = {"load": round(os.getloadavg()[0], 1), "points": n, "python": {}, "rust": {}}
    for size in (256, 4096, n):
        some = points[:size]
        repeat = max(1, (1 << 15) // size)
        least = min(cpu(lambda s=some, r=repeat: [surface.weights(s) for _ in range(r)])
                    for _ in range(3))  # fmt: skip
        out["python"][f"cpu_us_batch_{size}"] = round(1e6 * least / (repeat * size), 3)
    for threads in (1, 2):
        runs = [python_threads(surface, points, threads) for _ in range(3)]
        out["python"][f"{threads}_threads"] = {
            "cpu_us": round(min(r[0] for r in runs), 3),
            "wall_us": round(min(r[1] for r in runs), 3),
        }
    first = None
    for threads in (1, 4):
        # the difference of two runs leaves out starting, reading and writing
        costs, walls = [], []
        for _ in range(3):
            few, _ = rust(work, threads, 1)
            many, wall = rust(work, threads, 11)
            costs.append((many - few) / (10 * n))
            walls.append(wall)
        result = np.fromfile(work / "weights.bin", "<f8").reshape(n, -1)
        first = result if first is None else first
        out["rust"][f"{threads}_threads"] = {
            "cpu_us": round(1e6 * min(costs), 4), "wall_us": round(min(walls) / 1e3, 4),
            "same_bytes_as_1_thread": bool(np.array_equal(first, result)),
        }  # fmt: skip
    off = np.abs(result - expected)
    out["largest_difference"] = float(off.max())
    out["share_of_points_with_equal_bits"] = float(np.mean(np.all(result == expected, axis=1)))
    out["points_off_by_more_than_1e-12"] = int(np.sum(off.max(axis=1) > 1e-12))
    out["largest_difference_by_material"] = [float(f"{v:.1e}") for v in off.max(axis=0)]
    out["mean_weights"] = [round(float(v), 4) for v in expected.mean(axis=0)]
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]).resolve()), indent=1))  # noqa: T201
