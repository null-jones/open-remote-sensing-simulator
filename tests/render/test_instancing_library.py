"""WP-1.18 on real models of the asset library (``ORSS_ASSET_LIBRARY``)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from tests.render.instancing_checks import compare, spawned_rays

from orss.render import intersect
from orss.render.geometry import Geometry, Instance, TriangleMesh, transform_matrix
from orss.render.meshio import load_mesh

pytestmark = pytest.mark.external
pytest.importorskip("embreex", reason="the 'render' extra is not installed")

ROOT = Path(__file__).resolve().parents[2]
#: read at import: the tests' own environment hides it
_DIRECTORY = os.environ.get("ORSS_ASSET_LIBRARY")
_MODELS = (
    "vegetation/broadleaf_tree_small",
    "vegetation/conifer_fir_young",
    "vegetation/shrub_searsia",
    "vehicles/hatchback_city",
    "vehicles/bus_city",
)


def _library() -> Path:
    if not _DIRECTORY:
        pytest.skip("ORSS_ASSET_LIBRARY is not set")
    return Path(_DIRECTORY)


def _model(name: str, level: str) -> TriangleMesh:
    path = _library() / name / "third_party" / f"{level}.glb"
    return load_mesh(path.read_bytes(), path.name, lambda n: (path.parent / n).read_bytes())


def test_both_routes_agree_on_library_models(monkeypatch):
    """25 placements (some mirrored and unevenly scaled) of five models, over a million rays."""
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 0)
    meshes = [_model(name, "l0") for name in _MODELS]
    rng = np.random.default_rng(1)
    instances = []
    for k in range(25):
        scale = rng.uniform(0.7, 1.4, 3)
        if k % 7 == 3:
            scale[0] *= -1
        at = (*rng.uniform(-14, 14, 2), 0.0)
        matrix = transform_matrix(at, (0, 0, rng.uniform(0, 360)), scale)
        instances.append(Instance(k % 5, matrix, tuple(range(len(meshes[k % 5].slots)))))
    geometry = Geometry(meshes, instances)
    rays = differing = 0
    for kind in ("camera", "among the leaves"):
        n = 450_000
        if kind == "camera":
            origin = np.column_stack([rng.uniform(-18, 18, (n, 2)), np.full(n, 60.0)])
            direction = np.column_stack([rng.normal(0, 0.1, (n, 2)), -np.ones(n)])
        else:
            origin = np.column_stack([rng.uniform(-18, 18, (n, 2)), rng.uniform(0, 6, n)])
            direction = rng.normal(size=(n, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        origin, direction = origin.astype(np.float32), direction.astype(np.float32)
        first = compare(geometry, origin, direction)
        bounced = compare(geometry, *spawned_rays(geometry, origin, direction, rng))
        for found in (first, bounced):
            rays += found.rays
            differing += found.differing
            assert found.worst_point_m < 5e-3
        assert first.both_hit > 50_000
    assert rays > 1_000_000
    assert differing < 1e-3 * rays


_GROVE = """
import resource, sys
import numpy as np
from orss.render.camera import Camera
from orss.render.geometry import Instance, transform_matrix
from orss.render.materials import Lambertian, constant_curve
from orss.render.renderer import Renderer, RenderSettings, estimate_render
from orss.render.scene import build_scene
from tests.render.test_instancing_library import _model

meshes = [_model(n, "l1") for n in ("vegetation/broadleaf_tree_small",
          "vegetation/broadleaf_tree_island", "vegetation/conifer_fir_young")]
rng = np.random.default_rng(2)
placed = [Instance(k % 3, transform_matrix((*rng.uniform(-45, 45, 2), 0),
          (0, 0, rng.uniform(0, 360))), tuple([0] * len(meshes[k % 3].slots)), k + 1)
          for k in range(300)]
assert sum(len(meshes[i.mesh].faces) for i in placed) > 150_000_000
scene = build_scene(meshes, placed, [Lambertian(constant_curve(0.2))], ground_material=0)
camera = Camera(360, 360, 0.25, 500.0)
settings = RenderSettings(samples_per_pixel=8, workers=2)
estimate = estimate_render(scene, camera, settings, 1, 4)
renderer = Renderer(scene, camera, 35.0, 150.0, settings=settings)
assert renderer.intersector.name == "embree-instanced"
lit = sum(int((t.truth.instance_id > 0).sum()) for t in renderer.tiles())
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak *= 1 if sys.platform == "darwin" else 1024
print(lit, peak, estimate.peak_bytes)
"""


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="resource")
def test_300_library_trees_render_within_4_gb():
    _library()
    out = subprocess.run(
        [sys.executable, "-c", _GROVE],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT), "ORSS_ASSET_LIBRARY": str(_library())},
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    lit, peak, estimated = (int(x) for x in out.stdout.split()[-3:])
    assert lit > 30_000  # the trees are there
    assert peak < 4 * 2**30
    assert peak < 1.2 * estimated
