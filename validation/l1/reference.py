"""The brute-force tracer wrapped as a :class:`~validation.l1.checks.RenderFunction`.

It shows how a renderer plugs in, and lets every check run without one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from validation.l1.cases import Case
from validation.l1.checks import Transfer
from validation.l1.oracles import sun_direction
from validation.l1.tracer import World, trace


@dataclass(frozen=True)
class TracerRenderer:
    """Renders a case with ``samples`` paths per pixel.

    A case without a path limit is followed for ``vertices`` reflections, which must be enough
    for the rest to be negligible.
    """

    samples: int = 100
    vertices: int = 24

    def __call__(self, case: Case, seed: np.random.SeedSequence) -> Transfer:
        world = World.from_scene(case.scene, case.wavelength_nm, dict(case.spheres))
        estimate = trace(
            world,
            case.view,
            sun_direction(case.scene),
            np.random.default_rng(seed),
            self.samples,
            vertices=self.vertices if case.vertices is None else case.vertices,
            shapes=case.sky,
        )
        return Transfer(estimate.k_dir_per_sr, estimate.k_sky, self.samples)
