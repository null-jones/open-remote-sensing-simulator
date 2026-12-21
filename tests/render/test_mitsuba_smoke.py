"""Smoke test that the optional Mitsuba renderer runs on the LLVM backend.

Needs the ``render`` extra and an LLVM shared library (``DRJIT_LIBLLVM_PATH`` if Dr.Jit cannot
find it). Run with ``mise run test-render``, which also sets ``ORSS_REQUIRE_RENDER=1`` so that a
missing renderer fails instead of skipping.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.external

REFLECTANCE = 0.4
IRRADIANCE = 2.0  # irradiance on a surface normal to the beam
INCIDENCE_DEG = 35.0

# Run in a child process: a Mitsuba variant is process-global, and a broken LLVM can abort.
RENDER = """
import math, sys
import mitsuba as mi
import numpy as np

mi.set_variant("llvm_ad_mono")
rho, e, theta = map(float, sys.argv[1:4])
scene = mi.load_dict({
    "type": "scene",
    "integrator": {"type": "path", "max_depth": 2},
    "sun": {
        "type": "directional",
        "direction": [math.sin(math.radians(theta)), 0.0, -math.cos(math.radians(theta))],
        "irradiance": {"type": "uniform", "value": e},
    },
    "plate": {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": rho}},
    },
    "sensor": {
        "type": "orthographic",
        "to_world": mi.ScalarTransform4f().look_at(
            origin=[0.0, 0.0, 5.0], target=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0]
        ),
        "film": {
            "type": "hdrfilm",
            "width": 8,
            "height": 8,
            "pixel_format": "luminance",
            "rfilter": {"type": "box"},
        },
        "sampler": {"type": "independent", "sample_count": 16},
    },
})
image = np.array(mi.render(scene, seed=0))
print(image.size, float(image.min()), float(image.max()))
"""


def test_llvm_ad_mono_renders_a_lambertian_plate() -> None:
    """WP-0.5 item 4: a sunlit Lambertian plate has radiance rho E cos(theta) / pi.

    The directional light is sampled deterministically and every pixel sees the same flat
    plate, so there is no Monte Carlo noise (no z-score applies); the tolerance, 1e-5
    relative, covers single-precision rounding in the renderer.
    """
    if not os.environ.get("ORSS_REQUIRE_RENDER"):
        pytest.importorskip("mitsuba", reason="the 'render' extra is not installed")
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            RENDER,
            str(REFLECTANCE),
            str(IRRADIANCE),
            str(INCIDENCE_DEG),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    size, lowest, highest = run.stdout.split()[-3:]
    expected = REFLECTANCE * IRRADIANCE * math.cos(math.radians(INCIDENCE_DEG)) / math.pi
    assert int(size) == 64
    assert float(lowest) == pytest.approx(expected, rel=1e-5, abs=0)
    assert float(highest) == pytest.approx(expected, rel=1e-5, abs=0)
