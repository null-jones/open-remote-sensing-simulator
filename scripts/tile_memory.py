"""Measured peak memory of tracing and shading one tile, against the renderer's estimate.

Each case runs in a process of its own, so that the high-water mark of one does not hide the next:

    uv run python scripts/tile_memory.py              # every case
    uv run python scripts/tile_memory.py leaves64     # one case
    uv run python scripts/tile_memory.py --list

The figure is the process's peak resident size (``ru_maxrss``) after a tile has been traced and
turned into its transfer block, less the peak before it (libraries, scene and intersector built).
Cases marked (example) use the scenes in ``examples/`` and need the spectra: set
``ORSS_OPENSPECLIB_DIR``. ``ORSS_CORE=rust`` measures the Rust loop where it is installed.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import TabulatedSky
from orss.render.camera import Camera
from orss.render.geometry import Instance, TriangleMesh, plane_mesh, transform_matrix
from orss.render.materials import BiLambertian, Curve, Lambertian, Material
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


CASES: dict[str, Case] = {
    "colours4": Case(),
    # small ones for the fast tests
    "small_colours": Case(side=64),
    "small_leaves": Case(leaves=True, colours=8, samples=32, side=64),
    "small_splits": Case(splits=16, samples=16, side=64),
    "splits1": Case(splits=1),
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
    path = ROOT / "examples" / run
    swapped = None
    if scene:
        text = path.read_text().replace("scenes/car_park.yaml", f"scenes/{scene}")
        swapped = path.with_name(f"_tile_memory_{Path(scene).stem}.yaml")
        swapped.write_text(text)
        path = swapped
    try:
        bundle, pack = load_run(path, None)
        plan = plan_run(bundle, path.parent, pack=pack)
    finally:
        if swapped is not None:
            swapped.unlink()
    return plan.scene, render_camera(plan.camera)


def build(case: Case, settings: RenderSettings) -> Renderer:
    """The case's renderer."""
    if case.example:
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
    tile = renderer.trace_tile(block)
    transfer = tile.transfer(wavelengths)
    peak = _peak_rss() - before
    estimate = renderer.tile_memory(block, wavelengths.size)
    del transfer
    return {
        "peak": peak,
        "estimate": estimate,
        "pairs": tile.histories.n_pairs / (block[2] * block[3]),
        "histories": tile.histories.n_histories,
    }


def measured(name: str) -> dict[str, float]:
    """:func:`measure` of the named case in a process of its own."""
    code = subprocess.run(  # noqa: S603 - this script, with a name of CASES
        [sys.executable, str(Path(__file__).resolve()), "--child", name],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    if code.returncode:
        raise RuntimeError(f"case {name} failed:\n{code.stderr[-2000:]}")
    return dict(json.loads(code.stdout.splitlines()[-1]))


def main(report: Callable[[str], None] = print) -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("cases", nargs="*", help="names of cases; default all")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        report(json.dumps(measure(CASES[args.child])))
        return
    if args.list:
        report("\n".join(f"{name:14s} {case}" for name, case in CASES.items()))
        return
    report(f"{'case':14s} {'peak MB':>8s} {'estimate':>8s} {'est/peak':>8s} {'pairs/px':>8s}")
    for name in args.cases or CASES:
        try:
            r = measured(name)
        except RuntimeError as exc:
            report(f"{name:14s} {str(exc).strip().splitlines()[-1][:100]}")
            continue
        report(
            f"{name:14s} {r['peak'] / 2**20:8.0f} {r['estimate'] / 2**20:8.0f} "
            f"{r['estimate'] / max(r['peak'], 1):8.2f} {r['pairs']:8.1f}"
        )


if __name__ == "__main__":
    main()
