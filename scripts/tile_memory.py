"""Measured peak memory of tracing and shading one tile, against the renderer's estimate.

Each case runs in a process of its own, so that the high-water mark of one does not hide the next:

    uv run python scripts/tile_memory.py              # every case
    uv run python scripts/tile_memory.py leaves64     # one case
    uv run python scripts/tile_memory.py --list
    uv run python scripts/tile_memory.py --workers 8 uneven   # the whole image, 8 tiles at once

The figure is the process's peak resident size (``ru_maxrss``) after a tile has been traced and
turned into its transfer block, less the peak before it (libraries, scene and intersector built),
beside the figure a run is planned with. With ``--workers`` it is every tile of the image, that many
at a time, sharing a budget for their path histories of 512 MiB and one tile.
Cases marked (example) use the scenes in ``examples/`` and need the spectra: set
``ORSS_OPENSPECLIB_DIR``. ``ORSS_CORE=rust`` measures the Rust loop where it is installed.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import TabulatedSky
from orss.render.camera import Camera
from orss.render.geometry import Instance, TriangleMesh, plane_mesh, transform_matrix
from orss.render.ledger import LEDGER
from orss.render.materials import (
    BiLambertian,
    Curve,
    Lambertian,
    Material,
    Specular,
    constant_curve,
)
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import RenderScene, build_scene

ROOT = Path(__file__).resolve().parents[1]
_WL = np.array([450.0, 550.0, 850.0])


@dataclass(frozen=True)
class Case:
    leaves: bool = False
    colours: int = 4
    samples: int = 64
    splits: int = 4
    bases: int = 3
    noise: int = 0
    depth: int = 24
    side: int = 128
    cards: int = 1200
    wavelengths: int = 200
    example: str = ""
    #: a hostile scene of :func:`_hostile`, instead of cards
    hostile: str = ""
    surface: bool = False


CASES: dict[str, Case] = {
    "colours4": Case(),
    # small ones for the fast tests
    "small_colours": Case(side=64),
    "small_leaves": Case(leaves=True, colours=8, samples=32, side=64),
    "small_splits": Case(splits=16, samples=16, side=64),
    "splits1": Case(splits=1),
    # four tiles that split, for the sum over tiles in flight at many samples
    "dense160": Case(leaves=True, colours=40, samples=160, bases=9, noise=3, depth=60),
    "splits16": Case(splits=16, noise=3),
    "colours400": Case(colours=400),
    "bases9_noise3": Case(colours=40, bases=9, noise=3),
    "leaves16": Case(leaves=True, colours=40, samples=16, bases=9, noise=3, depth=60),
    "leaves64": Case(leaves=True, colours=40, samples=64, bases=9, noise=3, depth=60),
    # a smaller tile: at 128 px it takes several GB
    "leaves256": Case(leaves=True, colours=40, samples=256, bases=9, noise=3, depth=60, side=64),
    "sparse_leaves": Case(leaves=True, colours=8, cards=80, bases=9, noise=3),
    "grove": Case(bases=9, noise=3, example="orchard.run.yaml"),
    "worn_car_park": Case(bases=9, noise=3, example="car_park.run.yaml:car_park_worn.yaml"),
    # tiles that estimates get wrong: many samples, or a dense part in an empty image
    "glass": Case(hostile="glass", bases=9, noise=3, side=32),
    "stacks70": Case(hostile="stacks70", bases=9, noise=3, side=64),
    "materials500": Case(
        hostile="materials500", bases=9, noise=3, side=64, wavelengths=421, surface=True
    ),
    "layers30": Case(hostile="layers30", bases=9, noise=3, side=64),
    "metal_leaves": Case(hostile="metal_leaves", bases=9, noise=3, side=64),
    "plain421": Case(hostile="plain421", bases=9, noise=3, side=64, wavelengths=421, surface=True),
    "uneven": Case(hostile="uneven", colours=40, bases=9, noise=3),
    "uneven256": Case(hostile="uneven", colours=40, samples=256, bases=9, noise=3),
    "samples1024": Case(hostile="samples1024", colours=40, samples=1024, bases=9, noise=3, side=32),
}


def _curve(name: str, values: np.ndarray) -> Curve:
    return Curve(name, _WL, values)


def _cards_scene(case: Case) -> RenderScene:
    """``case.cards`` tilted squares above a ground: leaves (both sides) or opaque chips."""
    rng = np.random.default_rng(1)
    materials: list[Material] = []
    for i in range(case.colours):
        a, b = rng.uniform(0.3, 0.48, 3), rng.uniform(0.3, 0.48, 3)
        materials.append(
            BiLambertian(_curve(f"r{i}", a), _curve(f"t{i}", b))
            if case.leaves
            else Lambertian(_curve(f"c{i}", a * 1.8))
        )
    mesh: TriangleMesh = plane_mesh()
    instances = [
        Instance(
            0,
            transform_matrix(
                tuple(rng.uniform([-16, -16, 0.2], [16, 16, 5])),
                tuple(rng.uniform(0, 180, 3)),
                (2.5, 2.5, 1),
            ),
            (i % case.colours,),
            i + 1,
            0,
        )
        for i in range(case.cards)
    ]
    materials.append(Lambertian(_curve("ground", np.full(3, 0.8))))
    return build_scene([mesh], instances, materials, ground_material=len(materials) - 1)


def _placed(
    count: int,
    low: tuple[float, ...],
    high: tuple[float, ...],
    kinds: int,
    rng: np.random.Generator,
    size: float = 2.5,
    start: int = 0,
) -> list[Instance]:
    """``count`` tilted squares of ``size`` m in the box from ``low`` to ``high``."""
    return [
        Instance(
            0,
            transform_matrix(
                tuple(rng.uniform(low, high)), tuple(rng.uniform(0, 180, 3)), (size, size, 1)
            ),
            (i % kinds,),
            start + i + 1,
            0,
        )
        for i in range(count)
    ]


def _leaf_materials(count: int, rng: np.random.Generator) -> list[Material]:
    return [
        BiLambertian(
            _curve(f"r{i}", rng.uniform(0.3, 0.48, 3)), _curve(f"t{i}", rng.uniform(0.3, 0.48, 3))
        )
        for i in range(count)
    ]


def _layered_scene(rng: np.random.Generator) -> RenderScene:
    """A ground of 24 noise layers among walls."""
    from orss.render.scene import compile_scene
    from orss.scene.spec import SceneSpec

    materials: dict[str, object] = {
        f"m{i}": {"reflectance": float(rng.uniform(0.3, 0.9))} for i in range(30)
    }
    materials["worn"] = {
        "type": "layered",
        "base": {
            "blend": [{"material": "m0", "share": 0.5}, {"material": "m1", "share": 0.5}],
            "sharpness": 0,
        },
        "layers": [
            {"type": "noise", "material": f"m{i}", "coverage": 0.25, "scales_m": [1.5, 0.2]}
            for i in range(2, 26)
        ],
    }
    walls = {
        f"w{i}": {
            "geometry": {"type": "box", "size_m": [30, 0.2, 6]},
            "transform": {"translation_m": [0, -12 + 5 * i, 3]},
            "material": f"m{26 + i % 4}",
            "semantic_class": "building",
            "instance_id": i + 1,
        }
        for i in range(6)
    }
    document = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 120.0},
        "ground": {"material": "worn"},
        "materials": materials,
        "objects": walls,
    }
    return compile_scene(SceneSpec.model_validate(document), seed=3)


def _hostile(case: Case) -> tuple[RenderScene, Camera]:
    """The scenes of the review of WP-1.16g."""
    rng = np.random.default_rng(1)
    camera = Camera(128, 128, 0.25, view_zenith_deg=10.0)
    low, high = (-16.0, -16.0, 0.2), (16.0, 16.0, 5.0)
    wl = np.linspace(400.0, 900.0, 3)
    materials: list[Material]
    if case.hostile == "layers30":
        return _layered_scene(rng), camera
    if case.hostile == "glass":
        r, t = np.full((24, 3), 0.15), np.full((24, 3), 0.8)
        materials = [
            Specular(
                f"pane{i}", wl, r, (0.0, 0.05, 0.2, 0.4)[i % 4], t, constant_curve(0.1 + 0.02 * i)
            )
            for i in range(30)
        ]
        placed = _placed(1200, low, (16, 16, 6), 30, rng)
    elif case.hostile == "metal_leaves":
        metal = np.full((24, 3), 0.95)
        materials = [Specular(f"m{i}", wl, metal, (0.01, 0.1, 0.3)[i % 3]) for i in range(20)]
        materials += _leaf_materials(20, rng)
        placed = _placed(1500, low, (16, 16, 8), 40, rng)
    elif case.hostile == "stacks70":
        materials, placed = _leaf_materials(40, rng), []
        for x in np.arange(-60, 40, 6.0):
            for y in np.arange(-12, 13, 6.0):
                placed += _placed(
                    40, (x - 1.5, y - 1.5, 0.5), (x + 1.5, y + 1.5, 25), 40, rng, 1.5, len(placed)
                )
        camera = Camera(128, 128, 0.25, view_zenith_deg=70.0)
    elif case.hostile == "materials500":
        materials = _leaf_materials(500, rng)
        placed = _placed(3000, low, high, 500, rng, 1.6)
    elif case.hostile == "plain421":
        materials = [Lambertian(_curve("a", np.full(3, 0.5)))]
        placed = _placed(3, low, high, 1, rng)
    elif case.hostile == "uneven":  # leaves in one block of a large bare image
        materials = _leaf_materials(case.colours, rng)
        placed = _placed(1200, (-80, 48, 0.2), (-48, 80, 5), case.colours, rng)
        camera = Camera(1024, 1024, 0.25)
    elif case.hostile == "samples1024":
        materials = _leaf_materials(case.colours, rng)
        placed = _placed(1200, low, high, case.colours, rng)
        camera = Camera(32, 32, 1.0, view_zenith_deg=10.0)
    else:
        raise ValueError(f"unknown scene {case.hostile!r}")
    materials.append(Lambertian(_curve("ground", np.full(3, 0.8))))
    scene = build_scene([plane_mesh()], placed, materials, ground_material=len(materials) - 1)
    return scene, camera


def _sky(bases: int) -> list[SkyBasis]:
    rng = np.random.default_rng(5)
    zenith = np.linspace(0, 1, 13)[:, None]
    azimuth = np.arange(36)[None, :]
    out: list[SkyBasis] = [IsotropicSky()]
    for _ in range(bases - 1):
        glow = 8.0 * np.exp(
            -((np.minimum(azimuth, 36 - azimuth) / 3.0) ** 2) - ((zenith - 0.6) / 0.2) ** 2
        )
        table = 0.2 + zenith**2 + glow + 0.1 * rng.random((13, 36))
        out.append(TabulatedSky(120.0, tuple(map(tuple, table.tolist()))))
    return out


def _example_scene(spec: str) -> tuple[RenderScene, Camera]:
    from orss.services.run import load_run
    from orss.services.run.plan import plan_run
    from orss.services.run.renderer import render_camera

    run, _, scene = spec.partition(":")
    with tempfile.TemporaryDirectory() as work:
        examples = shutil.copytree(ROOT / "examples", Path(work) / "examples")
        path = examples / run
        if scene:
            swapped = f"scenes/{scene}"
            path.write_text(path.read_text().replace("scenes/car_park.yaml", swapped))
        bundle, pack = load_run(path, None)
        plan = plan_run(bundle, path.parent, pack=pack)
    return plan.scene, render_camera(plan.camera)


def build(case: Case, settings: RenderSettings) -> Renderer:
    """The case's renderer."""
    if case.hostile:
        scene, camera = _hostile(case)
    elif case.example:
        scene, camera = _example_scene(case.example)
    else:
        scene, camera = (
            _cards_scene(case),
            Camera(case.side, case.side, 0.25 * 128 / case.side, view_zenith_deg=10.0),
        )
    return Renderer(scene, camera, 40.0, 120.0, _sky(case.bases), settings)


def settings_of(case: Case) -> RenderSettings:
    return RenderSettings(
        samples_per_pixel=case.samples,
        shadow_splits=case.splits,
        max_depth=case.depth,
        seed=1,
        workers=1,
        tile_size=case.side,
        noise_wavelength_nm=(450.0, 550.0, 850.0)[: case.noise],
        surface_reflectance=case.surface,
    )


def _peak_rss() -> int:
    """The high-water mark of this process's resident memory, bytes. Linux's ``ru_maxrss``
    survives ``exec`` and would start at the parent's, so ``VmHWM`` is read there."""
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _centre_block(renderer: Renderer, side: int) -> tuple[int, int, int, int]:
    rows, cols = renderer.image_shape
    if rows == 1024:  # the uneven scenes: the block with the leaves
        return 128, 128, side, side
    height, width = min(side, rows), min(side, cols)
    return (rows - height) // 2, (cols - width) // 2, height, width


def measure(case: Case) -> dict[str, float]:
    """Run the case here; only a fresh process gives a true peak."""
    settings = settings_of(case)
    renderer = build(case, settings)
    block = _centre_block(renderer, case.side)
    wavelengths = np.linspace(450.0, 850.0, case.wavelengths)
    # load what the first tile loads (BLAS, SciPy, the threads of the intersector)
    warm = Renderer(
        renderer.scene,
        renderer.camera,
        40.0,
        120.0,
        renderer.sky_bases,
        settings_of(Case(samples=4, depth=4, side=8, noise=case.noise)),
    )
    warm.trace_tile((0, 0, 8, 8)).transfer(wavelengths)
    before = _peak_rss()
    tile = renderer.trace_tile(block, wavelengths)
    transfer = tile.transfer(wavelengths)
    if case.surface:
        tile.surface_reflectance(wavelengths)
    peak = _peak_rss() - before
    del transfer
    return {"peak": peak, "planned": renderer.tile_memory(block, wavelengths.size)}


def measure_image(case: Case, workers: int, tile: int) -> dict[str, float]:
    """Every tile of the case's image, ``workers`` at a time; run it in a fresh process."""
    renderer = build(case, replace(settings_of(case), workers=workers, tile_size=tile))
    wavelengths = np.linspace(450.0, 850.0, case.wavelengths)
    one = renderer.tile_figures(wavelengths.size)
    renderer.settings = replace(renderer.settings, history_budget_bytes=2**29 + one.most_bytes)
    figures = renderer.tile_figures(wavelengths.size)
    renderer.trace_tile((0, 0, 1, 1), wavelengths)  # loads what the first tile loads
    LEDGER.peak_bytes, LEDGER.waited = 0, 0
    traces: list[object] = []  # one for each block or part of a block that is traced
    inner = renderer._traced

    def counted(*args: Any) -> Any:
        traces.append(args[0])
        return inner(*args)

    renderer._traced = counted  # type: ignore[method-assign]
    before = _peak_rss()

    def traced(block: tuple[int, int, int, int]) -> None:
        renderer.trace_tile(block, wavelengths).transfer(wavelengths)

    with ThreadPoolExecutor(renderer.tiles_in_flight(wavelengths.size)) as pool:
        list(pool.map(traced, renderer.blocks()))
    return {
        "peak": _peak_rss() - before,
        "planned": figures.total_bytes,
        "counted": LEDGER.peak_bytes,
        "budget": figures.history_bytes,
        "in_flight": figures.in_flight,
        "waited": LEDGER.waited,
        "split": len(traces) - len(renderer.blocks()),
    }


def measured(name: str, workers: int = 0, tile: int = 0) -> dict[str, float]:
    """:func:`measure` of the named case, or with ``workers`` :func:`measure_image` of it in
    tiles of ``tile`` pixels (0: the case's), in a process of its own."""
    more = ["--workers", str(workers), "--tile", str(tile)]
    code = subprocess.run(  # noqa: S603 - this script, with a name of CASES
        [sys.executable, str(Path(__file__).resolve()), "--child", name, *more],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env={**os.environ, "MallocLargeCache": "0"},  # as the processes ORSS starts
    )
    if code.returncode:
        raise RuntimeError(f"case {name} failed:\n{code.stderr[-2000:]}")
    return dict(json.loads(code.stdout.splitlines()[-1]))


def main(report: Callable[[str], None] = print) -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("cases", nargs="*", help="names of cases; default all")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--tile", type=int, default=0)
    args = parser.parse_args()
    if args.child:
        case = CASES[args.child]
        if args.workers:
            found = measure_image(case, args.workers, args.tile or case.side)
        else:
            found = measure(case)
        report(json.dumps(found))
        return
    if args.list:
        report("\n".join(f"{name:14s} {case}" for name, case in CASES.items()))
        return
    report(f"{'case':14s} {'peak MB':>8s} {'planned':>8s} {'planned/peak':>12s}")
    for name in args.cases or CASES:
        try:
            r = measured(name, args.workers, args.tile)
        except RuntimeError as exc:
            report(f"{name:14s} {str(exc).strip().splitlines()[-1][:100]}")
            continue
        report(
            f"{name:14s} {r['peak'] / 2**20:8.0f} {r['planned'] / 2**20:8.0f} "
            f"{r['planned'] / max(r['peak'], 1):12.2f}"
        )


if __name__ == "__main__":
    main()
