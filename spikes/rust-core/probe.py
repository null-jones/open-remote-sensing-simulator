"""CPU time and memory by stage: wraps the renderer's functions, changes none of their results.

Time is ``time.process_time`` (CPU of the whole process, user and system), so a busy machine
does not add to it; it is exclusive (a stage does not contain the stages it calls) and only
right while one tile is traced at a time, which :func:`install` enforces.

Memory is a separate run under ``tracemalloc``, which sees NumPy's arrays but not Embree's: for
each stage the most that was allocated above what was held when it was entered.
"""

from __future__ import annotations

import functools
import sys
import time
import tracemalloc
from collections import defaultdict
from typing import Any


class Probe:
    def __init__(self, memory: bool = False) -> None:
        self.seconds: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.count: dict[str, float] = defaultdict(float)
        self.peak: dict[str, int] = defaultdict(int)
        self.memory = memory
        self._stack: list[list[Any]] = []  # [stage, mark, peak seen inside, held at entry]
        if memory:
            tracemalloc.start(1)

    def wrap(self, stage: str, function: Any, count: Any = None) -> Any:
        @functools.wraps(function)
        def inner(*args: Any, **kwargs: Any) -> Any:
            now = time.process_time()
            if self._stack:
                top = self._stack[-1]
                self.seconds[top[0]] += now - top[1]
            held = 0
            if self.memory:
                held, peak = tracemalloc.get_traced_memory()
                if self._stack:
                    self._stack[-1][2] = max(self._stack[-1][2], peak)
                tracemalloc.reset_peak()
            self._stack.append([stage, time.process_time(), held, held])
            self.calls[stage] += 1
            if count is not None:
                self.count[stage] += count(*args)
            try:
                return function(*args, **kwargs)
            finally:
                now = time.process_time()
                own = self._stack.pop()
                self.seconds[stage] += now - own[1]
                if self.memory:
                    peak = max(own[2], tracemalloc.get_traced_memory()[1])
                    self.peak[stage] = max(self.peak[stage], peak - own[3])
                    tracemalloc.reset_peak()
                    if self._stack:
                        self._stack[-1][2] = max(self._stack[-1][2], peak)
                if self._stack:
                    self._stack[-1][1] = time.process_time()

        return inner

    def patch(self, owner: Any, name: str, stage: str, count: Any = None) -> None:
        original = getattr(owner, name)
        wrapped = self.wrap(stage, original, count)
        setattr(owner, name, wrapped)
        if isinstance(owner, type(sys)):  # a module: also where others imported it from
            for module in list(sys.modules.values()):
                if getattr(module, "__name__", "").startswith("orss.") and (
                    getattr(module, name, None) is original
                ):
                    setattr(module, name, wrapped)


def _built(initialise: Any) -> Any:
    @functools.wraps(initialise)
    def inner(self: Any, *args: Any) -> None:
        import numpy as np

        initialise(self, *args)
        ray = np.array([[0, 0, 1e6]], np.float32), np.array([[0, 0, 1]], np.float32)
        self._scene.run(*ray)

    return inner


def install(probe: Probe) -> None:
    import orss.render.assembly as assembly
    import orss.render.geometry as geometry
    import orss.render.histories as histories
    import orss.render.intersect as intersect
    import orss.render.layered as layered
    import orss.render.renderer as renderer
    import orss.render.sampling as sampling
    import orss.render.scene as scene
    import orss.render.split as split
    import orss.render.terrain as terrain
    import orss.render.tracer as tracer
    import orss.services.run.execute as execute
    import orss.services.run.pipeline as pipeline
    import orss.services.run.plan as plan

    renderer.Renderer.tiles_in_flight = lambda self, n=0: 1
    # embreex builds its tree at the first ray: send one, so that the build counts as a build
    for backend in (intersect.EmbreeIntersector, intersect._EmbreeMesh):
        backend.__init__ = _built(backend.__init__)
    p = probe.patch
    p(plan, "plan_run", "documents and spectra")
    p(scene, "compile_scene", "geometry build")
    p(geometry.Geometry, "__post_init__", "geometry build")
    p(intersect, "make_intersector", "geometry build")
    p(terrain.TerrainGround, "__init__", "geometry build")
    p(intersect.EmbreeIntersector, "intersect", "ray hits (Embree)", lambda s, o, d: len(o))
    p(intersect.EmbreeIntersector, "occluded", "ray hits (Embree)", lambda s, o, d: len(o))
    p(intersect.MaskedIntersector, "intersect", "leaf cut-outs")
    p(tracer._Tracer, "hits", "hit points and normals")
    p(tracer._Tracer, "spawn", "hit points and normals")
    p(tracer._Tracer, "count_edge", "hit points and normals")
    p(layered.LayeredSurfaces, "fractions", "layered surfaces", lambda s, m, xy: len(m))
    p(layered.LayeredSurfaces, "pick", "layered surfaces")
    p(split, "split_first_hits", "split of the camera hit")
    p(split.FirstHitSplit, "spread", "split of the camera hit")
    p(sampling.ScrambledNet, "__init__", "sampling")
    p(sampling.ScrambledNet, "points", "sampling")
    p(sampling.SkyImportance, "sample", "sampling")
    p(sampling.SkyImportance, "density", "sampling")
    p(tracer._Tracer, "sky_values", "sampling")
    for name in ("_sample", "_bsdf_density", "_camera_paths", "noise_groups"):
        p(tracer, name, "sampling")
    p(tracer, "_append", "path histories")
    p(tracer, "_record", "path histories")
    p(histories.Histories, "add", "path histories")
    p(histories.Histories, "compact", "path histories")
    p(tracer._Recorder, "add", "noise estimate")
    for name in ("__init__", "first_hit", "result"):
        p(tracer._TruthSums, name, "truth layers")
    p(tracer, "trace_block", "tracer, the rest")
    p(tracer, "_scatter", "tracer, the rest")
    p(histories.Histories, "expand", "spectra on histories")
    p(renderer.Tile, "transfer", "spectra on histories")
    p(renderer.Tile, "surface_reflectance", "spectra on histories")
    p(assembly.EnvironmentAccumulator, "add", "assembly and instrument")
    p(pipeline, "_assemble", "assembly and instrument")
    p(pipeline, "_noise", "assembly and instrument")
    p(pipeline, "_environment", "assembly and instrument")
    p(pipeline, "_render", "files")
    p(pipeline, "_write", "files")
    p(pipeline, "_simulate", "atmosphere")
    p(execute, "execute_run", "files")
