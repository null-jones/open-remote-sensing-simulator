"""Repeated meshes are stored once (WP-1.18): the instanced Embree route."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tests.render.instancing_checks import compare, spawned_rays

from orss.errors import RenderError
from orss.render import embree_c, intersect
from orss.render.geometry import (
    Geometry,
    Instance,
    TriangleMesh,
    box_mesh,
    plane_mesh,
    sphere_mesh,
    transform_matrix,
)
from orss.render.intersect import (
    InstancedEmbreeIntersector,
    make_intersector,
    plan_storage,
)

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def instance_everything(monkeypatch):
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 0)


def _slivers() -> TriangleMesh:
    """Long, very thin triangles fanned about a point, and one far from the mesh's origin."""
    angle = np.linspace(0, 2 * np.pi, 41)
    ring = np.stack([np.cos(angle), np.sin(angle), 0.3 * np.sin(3 * angle)], axis=1)
    vertices = np.concatenate([[(0.0, 0, 0)], ring])
    faces = np.array([(0, i + 1, i + 2) for i in range(40)])
    return TriangleMesh(vertices, faces)


def _far_from_its_origin() -> TriangleMesh:
    ball = sphere_mesh(2)
    return TriangleMesh(np.add(ball.vertices, (4000.0, -3000.0, 0.0)), ball.faces)


def _hostile(offset_m: float = 0.0, flat_last: bool = True) -> Geometry:
    """Mirrored, rotated, unevenly scaled and very thin placements, nested boxes, two-sided
    leaves and things standing exactly on z = 0, overlapping one another."""
    rng = np.random.default_rng(1)
    meshes = [box_mesh(), sphere_mesh(3), plane_mesh(), _slivers(), _far_from_its_origin()]
    placed: list[tuple[int, np.ndarray]] = []
    shift = np.array([offset_m, -offset_m, 0.0])
    for k in range(120):
        at = np.array([*rng.uniform(-6, 6, 2), rng.uniform(0, 3)]) + shift
        scale = rng.uniform(0.2, 2.0, 3)
        if k % 3 == 1:
            scale[k % 2] *= -1  # mirrored
        if k % 11 == 5:
            scale[2] = 1e-4  # very thin
        mesh = k % 4
        placed.append((mesh, transform_matrix(at, rng.uniform(0, 360, 3), scale)))
    for size in (8.0, 6.0, 4.0):  # nested: a ray starts inside all of them
        placed.append(
            (0, transform_matrix(np.add(shift, (0, 0, size / 2)), (0, 0, size), (size,) * 3))
        )
    for x in (-3.0, 0.0, 3.0):  # exactly on the ground
        placed.append((0, transform_matrix(np.add(shift, (x, 7.0, 0.5)))))
        placed.append((2, transform_matrix(np.add(shift, (x, -7.0, 0.0)), scale=(2, 2, 1))))
    ball = transform_matrix(np.add(shift, (-4000.0 + 2, 3000.0 + 2, 1.5)))
    placed += [(4, ball), (4, transform_matrix(np.add(shift, (-4000.0 - 2, 3000.0, 1.0))))]
    if flat_last:
        meshes.append(sphere_mesh(1))  # placed once: written out beside the instances
        placed.append((5, transform_matrix(np.add(shift, (5.0, 5.0, 1.0)))))
    return Geometry(meshes, [Instance(m, matrix, (0,)) for m, matrix in placed])


def _rays(n: int, seed: int, offset_m: float = 0.0):
    rng = np.random.default_rng(seed)
    origin = rng.uniform((-8, -8, -1), (8, 8, 7), (n, 3))
    origin[: n // 3, 2] = 30.0  # as from a camera
    direction = rng.normal(size=(n, 3))
    direction[: n // 3] = (0, 0, -1) + 0.2 * direction[: n // 3]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    origin += (offset_m, -offset_m, 0.0)
    return origin.astype(np.float32), direction.astype(np.float32)


# -- which route --------------------------------------------------------------------------


def test_the_route_depends_on_the_triangles_and_their_repetition():
    linear = np.tile(np.eye(3), (10, 1, 1))
    tree = 600_000
    few = plan_storage([tree], [0] * 8, linear[:8])  # 4.8 million: written out, as before
    assert (few.placements, few.stored, few.placed_triangles) == (0, 8 * tree, 8 * tree)
    many = plan_storage([tree], [0] * 10, linear)
    assert (many.placements, many.stored, many.placed_triangles) == (10, tree + 10, 10 * tree)
    # nothing repeats, or too little is saved: written out
    assert plan_storage([3_000_000, 3_000_000], [0, 1], linear[:2]).placements == 0
    mixed = plan_storage([tree, 12], [0] * 9 + [1] * 1000, np.tile(np.eye(3), (1009, 1, 1)))
    assert mixed.instanced[:9].all()
    assert not mixed.instanced[9:].any()
    assert mixed.stored == tree + 9 + 12 * 1000


def test_a_placement_without_an_inverse_is_written_out():
    linear = np.tile(np.eye(3), (12, 1, 1))
    linear[0, 2, 2] = 0.0  # flat
    linear[1, :, 1] = linear[1, :, 0]  # sheared into a plane
    linear[2] *= -1.0  # mirrored: has an inverse
    linear[3, 2, 2] = 1e-4  # very thin: has one
    linear[4] *= 1e-7  # too small for float32 to invert
    linear[5] = _sheared(0.09)
    linear[6] = _sheared(0.11)
    plan = plan_storage([600_000], [0] * 12, linear)
    written = [i for i in range(12) if not plan.instanced[i]]
    assert written == [0, 1, 4, 5]
    assert plan.flat_triangles == 4 * 600_000


def _sheared(volume: float) -> np.ndarray:
    """Axes of length 1 that span ``volume`` (the sine of the angle between x and y)."""
    return np.array([(1.0, np.sqrt(1 - volume**2), 0.0), (0, volume, 0), (0, 0, 1)])


def _nearest_in_float64(triangles, origin, direction) -> np.ndarray:
    """Distance to the nearest of ``(n, 3, 3)`` triangles for each ray; inf where none."""
    a, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2]
    e2 = e2 - a
    nearest = np.full(len(origin), np.inf)
    for start in range(0, len(origin), 500):
        o, d = origin[start : start + 500, None], direction[start : start + 500, None]
        p = np.cross(d, e2)
        det = np.sum(e1 * p, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = o - a
            u = np.sum(s * p, axis=-1) / det
            q = np.cross(s, e1)
            v = np.sum(d * q, axis=-1) / det
            t = np.sum(e2 * q, axis=-1) / det
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        nearest[start : start + 500] = np.where(hit, t, np.inf).min(axis=1)
    return nearest


@pytest.mark.parametrize("volume", [0.11, 0.09, 1e-3])
def test_sheared_placements_agree_with_float64(instance_everything, volume):
    """Instanced down to the limit, written out below it, and right either way."""
    ball = sphere_mesh(3)
    matrices = []
    for k in range(3):
        turned = transform_matrix((3.0 * k - 3, 0, 1), (20 * k, 30, 40 * k))
        matrices.append(np.column_stack([turned[:, :3] @ _sheared(volume), turned[:, 3]]))
    geometry = Geometry([ball], [Instance(0, m, (0,)) for m in matrices])
    assert intersect._plan(geometry).placements == (3 if volume >= 0.1 else 0)
    rng = np.random.default_rng(9)
    origin = rng.uniform((-6, -3, -2), (6, 3, 5), (4000, 3))
    aim = rng.uniform((-4, -1, 0), (4, 1, 2), (4000, 3))
    direction = aim - origin
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    o, d = origin.astype(np.float32), direction.astype(np.float32)
    triangles = np.concatenate(
        [(ball.vertices @ m[:, :3].T + m[:, 3])[ball.faces] for m in matrices]
    )
    expected = _nearest_in_float64(triangles, o.astype(float), d.astype(float))
    hits = make_intersector(geometry).intersect(o, d)
    found = np.full(len(o), np.inf)
    found[hits.index] = hits.t
    assert np.isfinite(expected).sum() > 500
    np.testing.assert_array_equal(np.isfinite(found), np.isfinite(expected))
    both = np.isfinite(expected)
    # float32 rays and vertices a few metres from the origin
    np.testing.assert_allclose(found[both], expected[both], rtol=0, atol=2e-3)


def test_both_routes_agree_with_many_copies_written_out_beside_instanced_ones(monkeypatch):
    """The owners of the written-out triangles, for more than one of them."""
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 2000)
    geometry = _hostile()
    plan = intersect._plan(geometry)
    assert plan.placements > 20
    assert len(geometry.instances) - plan.placements > 50
    found = compare(geometry, *_rays(30_000, 3))
    assert found.differing < 6e-3 * found.rays


def test_every_scene_is_built_in_robust_mode(monkeypatch, instance_everything):
    """Watertightness at shared edges rests on the flag, on both levels."""
    made: list[embree_c.Scene] = []
    build = embree_c.Scene.commit

    def commit(scene):
        made.append(scene)
        build(scene)

    monkeypatch.setattr(embree_c.Scene, "commit", commit)
    InstancedEmbreeIntersector(_hostile())
    ask = embree_c._library.rtcGetSceneFlags
    ask.restype, ask.argtypes = ctypes.c_int, [ctypes.c_void_p]
    assert len(made) > 3
    assert all(ask(scene._handle) & 4 for scene in made)  # RTC_SCENE_FLAG_ROBUST


def test_embree_has_no_kernel_that_traces_packets_together():
    """With one (AVX-512), a ray's last bits depend on the other rays of its packet."""
    assert embree_c.problem() is None
    ask = embree_c._library.rtcGetDeviceProperty
    assert ask(embree_c._device, 34) == 0  # RTC_DEVICE_PROPERTY_NATIVE_RAY16_SUPPORTED


def test_a_write_past_a_packet_is_noticed():
    scene = embree_c.Scene()
    scene.commit()

    def overrun(valid, handle, packet, arguments):
        ctypes.c_uint.from_address(packet + 4 * embree_c._HIT_STRIDE - 4).value = 0

    packets = embree_c._aligned((2, embree_c._HIT_STRIDE))
    packets[:] = 0
    packets[:, -embree_c._SPARE :] = embree_c._GUARD
    with pytest.raises(RenderError, match="past the end"):
        scene._trace(overrun, packets, 17)


def test_an_error_while_tracing_is_raised(monkeypatch):
    scene = embree_c.Scene()
    scene.commit()
    real = embree_c._library
    broken = SimpleNamespace(rtcIntersect16=real.rtcIntersect16, rtcGetDeviceError=lambda _: 2)
    monkeypatch.setattr(embree_c, "_library", broken)
    with pytest.raises(RenderError, match="Embree failed"):
        scene.intersect(np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32))
    monkeypatch.setattr(embree_c, "_library", real)


def test_the_note_of_a_scene_written_out_reaches_the_renderer(monkeypatch, instance_everything):
    from tests.render.render_helpers import settings, small_camera

    from orss.render.materials import Lambertian, constant_curve
    from orss.render.renderer import Renderer
    from orss.render.scene import build_scene

    monkeypatch.setattr(embree_c, "_problem", ["not here"])
    grey = Lambertian(constant_curve(0.5))
    placed = [Instance(0, transform_matrix((x, 0, 0.5)), (0,)) for x in (-1.0, 1.0)]
    renderer = Renderer(
        build_scene([box_mesh()], placed, [grey], ground_material=0),
        small_camera(),
        40.0,
        120.0,
        settings=settings(samples_per_pixel=1),
    )
    assert any("could not be stored once (not here)" in note for note in renderer.issues)
    assert renderer.provenance()["intersector"] == "embree"


def test_the_estimate_without_instancing_counts_every_copy(monkeypatch):
    from orss.render.camera import Camera
    from orss.render.materials import Lambertian, constant_curve
    from orss.render.renderer import RenderSettings, estimate_render
    from orss.render.scene import build_scene

    ball = sphere_mesh(6)
    placed = [Instance(0, transform_matrix((x, 0, 1)), (0,)) for x in range(70)]
    scene = build_scene([ball], placed, [Lambertian(constant_curve(0.5))], ground_material=0)

    def peak() -> int:
        return estimate_render(scene, Camera(8, 8, 1.0, 100.0), RenderSettings(), 1, 3).peak_bytes

    shared = peak()
    monkeypatch.setattr(embree_c, "_problem", ["not here"])
    # written out, the mesh as read (350 a triangle) is held beside its 70 copies
    assert peak() - shared == 70 * 81920 * 200 + 81920 * 350 - (81920 * 700 + 70 * 2000)


def test_the_limit_counts_stored_triangles_and_placements(monkeypatch, instance_everything):
    geometry = _hostile()
    stored = intersect._plan(geometry).stored
    assert stored < geometry.n_triangles / 10
    monkeypatch.setattr(intersect, "MAX_STORED_TRIANGLES", stored)
    InstancedEmbreeIntersector(geometry)
    monkeypatch.setattr(intersect, "MAX_STORED_TRIANGLES", stored - 1)
    with pytest.raises(RenderError, match="fewer"):
        make_intersector(geometry)


def test_make_intersector_uses_the_planned_route(monkeypatch):
    geometry = _hostile()
    assert make_intersector(geometry).name == "embree"
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 100)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 100)
    assert make_intersector(geometry).name == "embree-instanced"


# -- the two routes agree -----------------------------------------------------------------


@pytest.mark.parametrize("offset_m", [0.0, 2500.0])
def test_both_routes_agree_on_hostile_meshes(instance_everything, offset_m):
    """Over a million rays between the two offsets; see ``instancing_checks``."""
    geometry = _hostile(offset_m)
    rng = np.random.default_rng(7)
    total = 0
    differing = 0
    for seed in (2, 3):
        origin, direction = _rays(200_000, seed, offset_m)
        found = compare(geometry, origin, direction)
        assert found.both_hit > 70_000
        bounced = compare(geometry, *spawned_rays(geometry, origin, direction, rng))
        total += found.rays + bounced.rays
        differing += found.differing + bounced.differing
    assert total > 500_000
    # nested boxes and faces on the same plane make ties: 0.35 to 0.46 % here
    assert differing < 6e-3 * total


def test_normals_of_mirrored_and_unevenly_scaled_instances_are_in_the_scene_frame(
    instance_everything,
):
    matrix = transform_matrix((1.0, 2.0, 3.0), (0, 0, 30), (-2.0, 0.5, 1.0))
    geometry = Geometry([box_mesh()], [Instance(0, matrix, (0,))] * 2)
    found = InstancedEmbreeIntersector(geometry)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    for axis in (np.array([c, s, 0]), np.array([-s, c, 0]), np.array([0.0, 0, 1])):
        for sign in (1.0, -1.0):
            out = sign * axis
            origin = (np.array([1.0, 2.0, 3.0]) + 10 * out).astype(np.float32)[None]
            hits = found.intersect(origin, (-out).astype(np.float32)[None])
            surface = geometry.surface(hits.instance, hits.face, hits.u, hits.v)
            # a mirrored box is wound inside out, as on the flattened route
            np.testing.assert_allclose(surface.geometric[0], -out, atol=1e-6)


def test_a_result_does_not_depend_on_the_other_rays_of_its_packet(instance_everything):
    geometry = _hostile()
    origin, direction = _rays(20_001, 4)
    found = InstancedEmbreeIntersector(geometry)
    whole = found.intersect(origin, direction)
    order = np.random.default_rng(5).permutation(len(origin))
    mixed = found.intersect(origin[order], direction[order])
    for name in ("t", "instance", "face", "u", "v"):
        a, b = np.full(len(origin), -1.0), np.full(len(origin), -1.0)
        a[whole.index] = getattr(whole, name)
        b[order[mixed.index]] = getattr(mixed, name)
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(
        found.occluded(origin[order], direction[order]),
        found.occluded(origin, direction)[order],
    )
    for n in (0, 1, 15, 16, 17):
        part = found.intersect(origin[:n], direction[:n])
        np.testing.assert_array_equal(part.t, whole.t[whole.index < n])


# -- determinism --------------------------------------------------------------------------


def _digest(found, origin, direction) -> str:
    hits = found.intersect(origin, direction)
    out = hashlib.sha256()
    for part in (hits.index, hits.t, hits.instance, hits.face, hits.u, hits.v):
        out.update(np.ascontiguousarray(part).tobytes())
    out.update(found.occluded(origin, direction).tobytes())
    return out.hexdigest()


_CHILD = """
from tests.render import test_instancing as t
from orss.render import intersect
intersect.FLAT_TRIANGLES = intersect.MIN_SAVED_TRIANGLES = 0
found = intersect.InstancedEmbreeIntersector(t._hostile())
print(t._digest(found, *t._rays(100_000, 6)))
"""


def test_threads_and_processes_get_the_same_bytes(instance_everything):
    found = InstancedEmbreeIntersector(_hostile())
    rays = _rays(100_000, 6)
    expected = _digest(found, *rays)
    with ThreadPoolExecutor(4) as pool:
        assert set(pool.map(lambda _: _digest(found, *rays), range(8))) == {expected}
    paths = [os.environ.get("PYTHONPATH"), str(ROOT)]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)}
    children = [
        subprocess.Popen(
            [sys.executable, "-c", _CHILD],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    assert [c.communicate(timeout=300)[0].strip() for c in children] == [expected] * 2


# -- the binding --------------------------------------------------------------------------


def test_instancing_is_available_with_the_installed_embreex():
    """Fails where the Embree library of the wheel is not found or does not answer as the
    binding expects (the renderer would only write every copy out)."""
    assert embree_c.problem() is None


def test_the_library_is_looked_for_in_embreex_only(monkeypatch, tmp_path):
    monkeypatch.setenv("DYLD_LIBRARY_PATH", str(tmp_path))
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path))
    path = embree_c._find_library()
    assert path.is_absolute()
    assert path.parent.parent.name in ("embreex", "site-packages", "dist-packages")


@pytest.mark.parametrize("failure", ["_find_library", "_open", "_self_test"])
def test_without_instancing_every_copy_is_written_out_and_said(
    monkeypatch, instance_everything, failure
):
    def broken(*_):
        raise RenderError("not here")

    monkeypatch.setattr(embree_c, "_problem", [])
    monkeypatch.setattr(embree_c, "_library", embree_c._library)
    monkeypatch.setattr(embree_c, "_device", embree_c._device)
    monkeypatch.setattr(embree_c, failure, broken)
    assert "not here" in embree_c.problem()
    geometry = _hostile()
    found = make_intersector(geometry)
    assert found.name == "embree"
    assert "every copy was written out" in found.note
    with pytest.raises(RenderError, match="not available"):
        embree_c.Scene()
    monkeypatch.setattr(intersect, "MAX_STORED_TRIANGLES", geometry.n_triangles - 1)
    with pytest.raises(RenderError, match="cannot be stored once"):
        make_intersector(geometry)


def test_a_wrong_version_is_refused(monkeypatch):
    monkeypatch.setattr(embree_c, "_problem", [])
    monkeypatch.setattr(embree_c, "_TESTED", ((3, 0),))
    monkeypatch.setattr(embree_c, "_library", embree_c._library)
    monkeypatch.setattr(embree_c, "_device", embree_c._device)
    assert "tested with 3.0" in embree_c.problem()


def test_bad_meshes_are_refused_and_nothing_is_left_behind():
    scene = embree_c.Scene()
    with pytest.raises(RenderError, match="vertex"):
        scene.add_triangles(0, np.zeros((3, 3), np.float32), np.array([(0, 1, 3)]))
    with pytest.raises(RenderError, match="arrays"):
        scene.add_triangles(0, np.zeros((3, 2), np.float32), np.array([(0, 1, 2)]))
    with pytest.raises(RenderError, match="Embree failed"):
        scene.add_instance(0, _NotAScene(), np.eye(3, 4))
    scene.commit()
    origin = np.zeros((2, 3), np.float32)
    assert not scene.occluded(origin, origin + np.float32((0, 0, 1))).any()


class _NotAScene:
    _handle = None


def _resident_bytes() -> int:
    kib = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(kib) * 1024


@pytest.mark.skipif(sys.platform == "win32", reason="ps")
def test_memory_is_steady_over_50_builds_and_the_scene_survives_garbage_collection(
    instance_everything,
):
    ball = sphere_mesh(6)  # 82 thousand triangles: a leak of one tree shows as ~600 MB
    origin, direction = _rays(2000, 8)

    def cycle() -> np.ndarray:
        geometry = Geometry(
            [TriangleMesh(ball.vertices, ball.faces)],
            [Instance(0, transform_matrix((x, 0, 1)), (0,)) for x in range(-3, 4)],
        )
        found = InstancedEmbreeIntersector(geometry)
        del geometry
        gc.collect()  # the arrays the trees were built from are gone
        return found.intersect(origin, direction).t

    first = cycle()
    for _ in range(9):
        cycle()
    before = _resident_bytes()
    for _ in range(40):
        np.testing.assert_array_equal(cycle(), first)
    assert _resident_bytes() - before < 200 * 2**20


# counts what the Python tracer holds
@pytest.mark.usefixtures("python_tracer")
def test_the_estimate_counts_a_repeated_mesh_once():
    from orss.render.camera import Camera
    from orss.render.materials import Lambertian, constant_curve
    from orss.render.renderer import RenderSettings, estimate_render
    from orss.render.scene import build_scene

    ball = sphere_mesh(6)  # 81920 triangles
    grey = [Lambertian(constant_curve(0.5))]

    def peak(copies: int) -> int:
        placed = [Instance(0, transform_matrix((x, 0, 1)), (0,)) for x in range(copies)]
        scene = build_scene([ball], placed, grey, ground_material=0)
        camera = Camera(8, 8, 1.0, 100.0)
        return estimate_render(scene, camera, RenderSettings(), 1, 3).peak_bytes

    # written out: 60 copies are 4.9 million triangles at 200 bytes; shared: one mesh
    assert peak(60) - peak(1) == 59 * 81920 * 200
    assert peak(70) - peak(1) == 81920 * (700 - 200 - 350) + 70 * 2000


def test_large_mesh_files_count_towards_the_memory_before_a_run(tmp_path):
    from orss.scene.spec.models import Mesh
    from orss.services.run.estimate import mesh_memory_bytes

    (tmp_path / "tree.glb").write_bytes(bytes(10_000_000))
    (tmp_path / "pebble.glb").write_bytes(bytes(1000))

    def bundle(*paths: str) -> SimpleNamespace:
        objects = {
            f"o{i}": SimpleNamespace(geometry=Mesh(type="mesh", path=p))
            for i, p in enumerate(paths)
        }
        return SimpleNamespace(expanded_scene=SimpleNamespace(objects=objects))

    assert mesh_memory_bytes(bundle("tree.glb", "tree.glb"), tmp_path) == 200_000_000
    assert mesh_memory_bytes(bundle("pebble.glb", "absent.glb"), tmp_path) == 0


@pytest.mark.skipif(sys.platform == "win32", reason="guard pages are made with mprotect")
def test_embree_touches_nothing_past_the_arrays_it_is_given():
    """Embree's fallback for ``rtcOccluded16`` reads and rewrites behind the ray packet."""
    if embree_c.problem() is not None:
        pytest.skip("no instancing here")
    done = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("guard_probe.py"))],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, "ok\n"), done.stderr[-2000:]
