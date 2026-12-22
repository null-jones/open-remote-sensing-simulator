"""Where the time and memory of a run go, by stage. See RESULT.md.

    uv run python spikes/rust-core/measure.py WORK worn_car_park [--rows 128 --spp 32]
    ... --memory           tracemalloc instead of times
    ... --spectrometer     299 bands instead of 5

Needs ORSS_OPENSPECLIB_DIR and ORSS_ASSET_LIBRARY. Prints one JSON object.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import scenes
from probe import Probe, install


def peak_rss() -> int:
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return used if sys.platform == "darwin" else used * 1024


def run_documents(args: argparse.Namespace, probe: Probe) -> dict[str, float]:
    import orss.services.run.pipeline as pipeline
    import orss.services.run.plan as plan

    path = scenes.run_file(
        args.scene, args.work, args.rows, args.cols, args.spp,
        step_nm=args.step, spectrometer=args.spectrometer,
    )  # fmt: skip
    bundle, pack = plan.load_run(path)
    leaves = plan.open_leaves(None)
    out = args.work / f"out_{os.getpid()}"
    start = time.process_time()
    probe.seconds.clear()
    made = plan.plan_run(bundle, path.parent, pack=pack, leaves=leaves)
    pipeline.execute_run(made, out)
    total = time.process_time() - start
    scratch = made.estimate.scratch_bytes
    shutil.rmtree(out)
    scene = made.scene
    return {
        "total_s": total,
        "bands": made.band_set.n_bands,
        "wavelengths": int(made.transfer_nm.size),
        "scratch_bytes": scratch,
        **describe(scene),
    }


def describe(scene) -> dict[str, float]:
    layers = (
        max((len(e.surface.layer_names) for e in scene.layered.entries), default=0)
        if (scene.layered)
        else 0
    )
    return {
        "triangles_unique": sum(len(m.faces) for m in scene.meshes),
        "triangles_flat": sum(len(scene.meshes[i.mesh].faces) for i in scene.instances),
        "instances": len(scene.instances),
        "table_rows": len(scene.materials.materials),
        "spectra": scene.materials.n_symbols,
        "layers": layers,
        "surfaces": 0 if scene.layered is None else len(scene.layered.entries),
    }


def run_terrain(args: argparse.Namespace, probe: Probe) -> dict[str, float]:
    import numpy as np

    from orss.render.assembly import EnvironmentAccumulator
    from orss.render.camera import Camera
    from orss.render.materials import Curve, Lambertian
    from orss.render.renderer import Renderer, RenderSettings
    from orss.render.scene import build_scene

    terrain = scenes.hilly_terrain(post_m=args.post)
    soil = Lambertian(Curve("soil", np.array([300.0, 2600.0]), np.array([0.1, 0.4])))
    scene = build_scene([], [], [soil], ground_material=0)
    camera = Camera(args.rows, args.cols, 1500.0 / args.cols, 3000.0, 10.0, 90.0)
    wavelengths = np.arange(400.0, 2501.0 if args.spectrometer else 901.0, args.step)
    probe.seconds.clear()
    start = time.process_time()
    renderer = Renderer(
        scene, camera.on_terrain(terrain), 40.0, 150.0, sky(),
        RenderSettings(samples_per_pixel=args.spp, workers=1, noise_wavelength_nm=(560.0, 840.0),
                       surface_reflectance=True),
        terrain=terrain,
    )  # fmt: skip
    environment = EnvironmentAccumulator((args.rows, args.cols))
    for tile in renderer.tiles():
        environment.add(tile.transfer(wavelengths))
        tile.surface_reflectance(wavelengths)
    total = time.process_time() - start
    return {
        "total_s": total,
        "wavelengths": int(wavelengths.size),
        "triangles_terrain": terrain.triangle_count,
        **describe(scene),
    }


def sky():
    """Nine sky bases like the multiple-scattering atmosphere's: isotropic and eight tables."""
    import numpy as np

    from orss.atmosphere.model import IsotropicSky
    from orss.atmosphere.sky import SKY_ZENITH_EDGES_DEG, TabulatedSky

    rng = np.random.default_rng(1)
    shape = (len(SKY_ZENITH_EDGES_DEG) - 1, 36)
    return (IsotropicSky(), *(TabulatedSky(150.0, rng.uniform(0.5, 2.0, shape).tolist())
                              for _ in range(8)))  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("scene", choices=[*scenes.WIDTH_M, "terrain"])
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--cols", type=int, default=128)
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--step", type=float, default=5.0)
    parser.add_argument("--post", type=float, default=4.0)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--spectrometer", action="store_true")
    args = parser.parse_args()
    args.work = args.work.resolve()
    probe = Probe(args.memory)
    install(probe)
    run = run_terrain if args.scene == "terrain" else run_documents
    found = run(args, probe)
    rays = probe.count["ray hits (Embree)"]
    print(json.dumps({  # noqa: T201
        "scene": args.scene, "rows": args.rows, "cols": args.cols, "spp": args.spp,
        "load": round(os.getloadavg()[0]), "memory_run": args.memory, **found,
        "rays": rays, "layered_points": probe.count["layered surfaces"],
        "peak_rss_mb": round(peak_rss() / 2**20),
        "seconds": {k: round(v, 3) for k, v in sorted(probe.seconds.items(), key=lambda x: -x[1])},
        "peak_mb": {k: round(v / 2**20, 1) for k, v in sorted(probe.peak.items(),
                    key=lambda x: -x[1])},
    }))  # fmt: skip


if __name__ == "__main__":
    main()
