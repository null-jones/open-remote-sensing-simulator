"""WP-1.16d1: the tracing loop of plain scenes in Rust against the Python tracer.

The Python tracer is the oracle (ADR-0006): it was written first and shares no code with the
Rust one. Tests that need the core are skipped where it is not installed, and fail instead
where ``ORSS_REQUIRE_RUST`` is 1 (CI).
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from tests.render.render_helpers import (
    WL,
    curve,
    parts_scene,
    plane,
    settings,
    small_camera,
)

from orss import rust_core
from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import SKY_ZENITH_EDGES_DEG, TabulatedSky
from orss.errors import InvalidSurfaceParameterError, RenderError
from orss.render import intersect, rust_loop, sampling, streams, tracer
from orss.render import renderer as renderer_module
from orss.render.camera import Camera
from orss.render.geometry import (
    AlphaMask,
    Geometry,
    Instance,
    box_mesh,
    plane_mesh,
    sphere_mesh,
    transform_matrix,
)
from orss.render.histories import Histories, HistoryLimitError
from orss.render.intersect import Hits, make_intersector
from orss.render.materials import (
    BiLambertian,
    Gloss,
    Lambertian,
    MaterialTable,
    Mixture,
    Specular,
    Texture,
    constant_curve,
)
from orss.render.renderer import Renderer, Tile
from orss.render.scene import RenderScene, build_scene


@pytest.fixture(scope="module")
def core() -> types.ModuleType:
    try:
        return importlib.import_module("orss_core")
    except ModuleNotFoundError:
        if os.environ.get("ORSS_REQUIRE_RUST") == "1":
            raise
        pytest.skip("orss-core is not installed (mise run setup with a Rust toolchain)")


# -- step 1: random streams ---------------------------------------------------------------------


@pytest.mark.parametrize("key", [0, 1, 2**63 + 12345, 2**64 - 1])
def test_streams_and_numbers_are_the_same_bytes(core: types.ModuleType, key: int) -> None:
    """WP-1.16d1 equality, random streams: same bytes."""
    rng = np.random.default_rng(5)
    n = 500
    pixel = rng.integers(0, 2**40, n).astype(np.uint64)
    sample = rng.integers(0, 2**34, n).astype(np.uint64)
    replicate = rng.integers(0, 16, n).astype(np.uint64)
    own = streams.sample_streams(key, pixel, sample)
    wanted = streams.replicate_streams(own, replicate)
    for bounce, purpose, count in ((0, streams.JITTER, 2), (7, streams.BSDF, 3), (1023, 13, 1)):
        of = np.zeros(n, np.uint64)
        numbers = np.zeros((n, count), np.float32)
        core.stream_numbers(
            key, pixel, sample, replicate, bounce, purpose, count, of, numbers.ravel()
        )
        assert of.tobytes() == wanted.tobytes()
        assert numbers.tobytes() == streams.uniform(wanted, bounce, purpose, count).tobytes()


# -- step 2: nets -------------------------------------------------------------------------------


@pytest.mark.parametrize("samples", [1, 3, 4, 16, 64])
@pytest.mark.parametrize("linked", [(), (1,), (1, 2, 4)])
def test_nets_are_the_same_bytes(
    core: types.ModuleType, samples: int, linked: tuple[int, ...]
) -> None:
    """WP-1.16d1 equality, nets (linked groups and split replicates too): same bytes."""
    key = 987654321987
    pixels = np.array([0, 1, 17, 4095, 2**33 + 7], np.uint64)
    size = 1 << (samples - 1).bit_length()
    if linked and size < 4:
        pytest.skip("linking needs at least one point in each of the four groups")
    nets = [sampling.ScrambledNet(key, pixels, samples, n) for n in (0, *linked)]
    if linked:
        sampling.link_blocks(key, pixels, nets[0], list(zip(linked, nets[1:], strict=True)), 4)
    net = nets[-1]
    at = np.repeat(np.arange(len(pixels)), size)
    sample = np.tile(np.arange(size), len(pixels))
    for replicate in (0, 1, 3):
        order = np.zeros(len(at), np.int64)
        points = np.zeros((len(at), 2), np.float32)
        core.net_points(key, pixels, samples, [0, *linked], replicate, order, points.ravel())
        assert order.tobytes() == net.order[at, sample].astype(np.int64).tobytes()
        which = np.full(len(at), replicate)
        wanted = sampling.nested_points(net, at, sample, which, 4)
        assert points.tobytes() == wanted.tobytes()


# -- step 3: camera rays ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "camera",
    [
        Camera(64, 48, 0.25),
        Camera(32, 32, 1.0, 5000.0, 30.0, 123.0, 45.0, (10.0, -4.0, 0.0)),
        Camera(16, 16, 0.5, 800.0, 10.0, 90.0, projection="orthographic"),
    ],
)
def test_camera_rays_are_the_same_bytes(core: types.ModuleType, camera: Camera) -> None:
    """WP-1.16d1 equality, camera rays: the same float32, since only + - * / and roots."""
    rng = np.random.default_rng(3)
    uv = rng.uniform(-2.0, 70.0, (2000, 2))
    origin_m = np.array([3.0, -2.0, 0.5])
    top_m = 12.0
    n = len(uv)
    stream = np.zeros(n, np.uint64)
    jitter = np.zeros((n, 2), np.float32)
    # the tracer's own rays for one pixel at column 0, row 0 with these jitters
    pixel = np.zeros(n, np.int64)
    jitter[:] = uv
    wanted = tracer._camera_paths(
        types.SimpleNamespace(top_m=top_m, geometry=types.SimpleNamespace(origin_m=origin_m)),
        camera, jitter, (0, 0, camera.cols), pixel, stream,
    )  # fmt: skip
    origin = np.zeros((n, 3), np.float32)
    direction = np.zeros((n, 3), np.float32)
    row = rust_loop.camera_row(camera, origin_m, top_m)
    core.camera_rays(row, jitter.astype(np.float64), origin.ravel(), direction.ravel())
    assert origin.tobytes() == wanted.origin.tobytes()
    assert direction.tobytes() == wanted.direction.tobytes()


# -- step 4: sun and sky sampling ---------------------------------------------------------------


def bases() -> list[SkyBasis]:
    """The isotropic basis and two tabulated shapes, as the atmosphere tables give."""
    rng = np.random.default_rng(1)
    shape = (len(SKY_ZENITH_EDGES_DEG) - 1, 36)
    return [IsotropicSky()] + [
        TabulatedSky(azimuth, rng.uniform(0.1, 3.0, shape).tolist()) for azimuth in (150.0, 3.5)
    ]


def test_sky_sampling_matches(core: types.ModuleType) -> None:
    """WP-1.16d1 equality, sun and sky sampling: the same directions and densities (to 2 float32
    steps: sin and cos may differ in the last bit between libm and NumPy) and basis values."""
    sky = bases()
    importance = sampling.SkyImportance(sky)
    rng = np.random.default_rng(2)
    u = rng.random((20_000, 2), np.float32)
    towards = rng.normal(size=(20_000, 3))
    towards = (towards / np.linalg.norm(towards, axis=1, keepdims=True)).astype(np.float32)
    direction = np.zeros((len(u), 3), np.float32)
    density = np.zeros(len(u), np.float32)
    towards_density = np.zeros(len(towards), np.float32)
    values = np.zeros((len(towards), len(sky)), np.float32)
    core.sky_sample(
        rust_loop.importance_row(importance), rust_loop.sky_rows(sky), u.ravel(),
        direction.ravel(), density, towards.ravel(), towards_density, values.ravel(),
    )  # fmt: skip
    wanted, wanted_density = importance.sample(u)
    assert np.abs(direction - wanted).max() <= 2 * np.finfo(np.float32).eps
    assert density.tobytes() == wanted_density.tobytes()
    assert towards_density.tobytes() == importance.density(towards).tobytes()
    tracing = tracer._Tracer.__new__(tracer._Tracer)
    tracing.sky = sky
    assert values.tobytes() == tracing.sky_values(towards).tobytes()


def test_other_sky_bases_are_not_supported() -> None:
    """WP-1.16d1: a basis of another kind leaves the run to the Python tracer."""

    class Other(IsotropicSky):
        pass

    assert rust_loop.supported_sky(bases())
    assert not rust_loop.supported_sky([IsotropicSky(), Other()])


# -- step 5: hit data of instanced meshes and the flat ground ------------------------------------


def hit_geometry() -> Geometry:
    """Turned, scaled, mirrored and repeated meshes, smooth and flat."""
    meshes = [box_mesh(), sphere_mesh(2), plane_mesh()]
    placed = [
        (0, transform_matrix((1.0, 1.0, 0.5), (0, 0, 30)), (0,)),
        (0, transform_matrix((-1.0, -1.0, 0.5), (10, 20, 70), (1.0, -2.0, 0.5)), (1,)),
        (1, transform_matrix((-1.0, 1.0, 0.6), scale=(0.6, 0.3, 0.9)), (1,)),
        (1, transform_matrix((1.2, -1.0, 0.4), (30, 0, 0), (0.4, 0.4, 0.4)), (0,)),
        (2, transform_matrix((0.0, 0.0, 0.0), scale=(1.5, 1.5, 1.0)), (1,)),
    ]
    instances = [
        Instance(mesh, matrix, slots, k + 1, k % 2)
        for k, (mesh, matrix, slots) in enumerate(placed)
    ]
    return Geometry(meshes, instances, np.array([0.3, -0.2, 0.0]))


def test_hit_data_and_spawned_rays_match(core: types.ModuleType) -> None:
    """WP-1.16d1 equality, hit data of instanced meshes and the flat ground: normals and
    materials the same bytes, points within 1e-12 m, spawned origins the same float32."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    geometry = hit_geometry()
    intersector = make_intersector(geometry)
    rng = np.random.default_rng(4)
    n = 50_000
    origin = (rng.uniform(-3, 3, (n, 3)) + np.array([0.0, 0.0, 3.0])).astype(np.float32)
    towards = rng.uniform(-2, 2, (n, 3)) - origin
    direction = (towards / np.linalg.norm(towards, axis=1, keepdims=True)).astype(np.float32)
    direction[:100, 2] = np.abs(direction[:100, 2])  # some that miss the ground
    scene = tracer.TraceScene(
        geometry, intersector, MaterialTable([Lambertian(constant_curve(0.5))] * 2), 1, 0,
        np.zeros(2, np.int64), np.zeros(2, np.int64), 1, 2, 5.0,
    )  # fmt: skip
    tracing = tracer._Tracer(scene, np.array([0.0, 0.0, 1.0]), [], tracer.TraceSettings())
    index, surface = tracing.hits(origin, direction)
    two = dataclasses.replace(scene, n_classes=2)
    compiled = rust_loop.compile_scene(core, two, [], sky_sampling=False)
    seen = np.zeros(n, np.int64)
    point = np.zeros((n, 3))
    normals = np.zeros((n, 6), np.float32)
    uv = np.zeros((n, 2), np.float32)
    ids = np.zeros((n, 2), np.int64)
    found = rust_loop.hit_tables(intersector.intersect(origin, direction))
    count = compiled.surfaces(
        origin.ravel(), direction.ravel(), found, seen, point.ravel(), normals.ravel(),
        uv.ravel(), ids.ravel(),
    )  # fmt: skip
    assert count == len(index)
    assert (surface.instance >= 0).sum() > n // 10
    assert np.array_equal(seen[:count], index)
    assert np.abs(point[:count] - surface.point).max() <= 1e-12
    # equal as numbers: a zero may carry the other sign (einsum starts its sums at +0)
    assert np.array_equal(normals[:count, :3], surface.geometric)
    assert np.array_equal(normals[:count, 3:], surface.shading)
    assert np.abs(uv[:count] - surface.uv).max() <= 1e-6
    assert np.array_equal(ids[:count], np.stack([surface.material, surface.instance], axis=1))

    towards = rng.normal(size=(count, 3)).astype(np.float32)
    spawned = np.zeros((count, 3), np.float32)
    core.spawn(surface.point, surface.geometric.ravel(), towards.ravel(), spawned.ravel())
    assert spawned.tobytes() == tracing.spawn(surface.point, surface.geometric, towards).tobytes()


# -- step 6: Lambertian and leaf sampling --------------------------------------------------------


@pytest.mark.parametrize("leaf", [False, True])
def test_surface_sampling_matches(core: types.ModuleType, leaf: bool) -> None:
    """WP-1.16d1 equality, Lambertian and leaf throughput: the same symbols and factors,
    directions and densities within 1e-6 (float32 sin and cos of libm and NumPy differ in the
    last bit)."""
    materials = [
        BiLambertian(curve("r", 0.1, 0.2, 0.4), curve("t", 0.1, 0.1, 0.4))
        if leaf
        else Lambertian(constant_curve(0.5))
    ]
    table = MaterialTable(materials)
    rng = np.random.default_rng(6)
    n = 100_000
    normals = rng.normal(size=(n, 3))
    normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(np.float32)
    u = rng.random((n, 3), np.float32)
    material = np.zeros(n, np.int64)
    symbol = np.full(n, table.first[0])
    wanted, wanted_symbol, factor = tracer._sample(
        table, material, symbol.copy(), normals, normals, np.ones(n, np.float32), u, None,
        np.ones(n, np.float32),
    )  # fmt: skip
    direction = np.zeros((n, 3), np.float32)
    symbols = np.zeros(n, np.int64)
    factors = np.zeros(n, np.float32)
    density = np.zeros(n, np.float32)
    row = (leaf, int(table.first[0]), int(table.second[0]), float(table.mix[0]), -1, -1, -1)
    core.surface_sample(
        row, int(table.first[0]), normals.ravel(), u.ravel(), direction.ravel(), symbols,
        factors, density,
    )  # fmt: skip
    assert np.abs(direction - wanted).max() <= 1e-6
    assert np.array_equal(symbols, wanted_symbol)
    assert factors.tobytes() == factor.tobytes()
    cos_o = np.ones(n, np.float32)
    reference = tracer._bsdf_density(table, material, normals, normals, direction, cos_o)
    assert np.abs(density - reference).max() <= 1e-7


# -- steps 7 to 9: the whole loop ---------------------------------------------------------------


def plain_scene() -> RenderScene:
    """Boxes, spheres with smooth normals, a leaf canopy and a mixture over the ground: every
    kind of surface the loop supports, some shadowed, some repeated."""
    materials = [
        Lambertian(curve("grey", 0.2, 0.5, 0.8)),
        Lambertian(curve("red", 0.7, 0.3, 0.1)),
        BiLambertian(curve("r", 0.1, 0.2, 0.45), curve("t", 0.05, 0.15, 0.4)),
        Mixture(curve("soil", 0.1, 0.2, 0.3), curve("moss", 0.05, 0.3, 0.5), 0.35),
        Lambertian(curve("ground", 0.15, 0.2, 0.25)),
    ]
    ball = sphere_mesh(2)
    placed = [
        (*plane(1.6, 0.9, (30, 0, 0)), [2]),
        (*plane(1.2, 1.3, (0, 20, 45), (0.3, -0.4)), [2]),
        (box_mesh(), transform_matrix((1.0, 1.0, 0.5), (0, 0, 30)), [0]),
        (box_mesh(), transform_matrix((-1.0, -1.0, 0.5), (0, 0, 70)), [3]),
        (ball, transform_matrix((-1.0, 1.0, 0.6), scale=(0.6, 0.6, 0.6)), [1]),
        (ball, transform_matrix((1.2, -1.0, 0.4), scale=(0.4, 0.4, 0.4)), [0]),
    ]
    instances = [
        Instance(k, matrix, tuple(slots), k + 1, k % 3)
        for k, (_, matrix, slots) in enumerate(placed)
    ]
    return build_scene(
        [p[0] for p in placed], instances, materials, ground_material=len(materials) - 1,
        ground_class=1, classes=("ground", "one", "two"),
    )  # fmt: skip


def renderer(
    monkeypatch: pytest.MonkeyPatch, choice: str, scene: RenderScene | None = None, **kw
) -> Renderer:
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
    sky = kw.pop("sky", None)
    camera = kw.pop("camera", None) or small_camera(20, 24, 0.2, view_zenith_deg=20.0)
    values = settings(samples_per_pixel=16, seed=11, workers=1)
    values = dataclasses.replace(values, **kw)
    out = Renderer(
        scene or plain_scene(), camera, 40.0, 120.0, sky if sky is not None else bases(),
        values,
    )  # fmt: skip
    assert out.tracer_name == choice
    return out


def pairs(histories: Histories) -> dict[tuple[int, int], np.ndarray]:
    histories.compact()
    keys = zip(histories.pixel.tolist(), histories.pair_key.tolist(), strict=True)
    return dict(zip(keys, histories.weight, strict=True))


def agreement(python: Histories, rust: Histories) -> float:
    """The share of (pixel, history) pairs of either trace whose weights agree to 1e-5
    relative plus 1e-7 absolute in every channel: the rounding of a cosine is absolute, so a
    grazing record is not right to a relative part (ADR-0006, "Paths")."""
    a, b = pairs(python), pairs(rust)
    both = a.keys() & b.keys()
    one = np.array([a[k] for k in both])
    two = np.array([b[k] for k in both])
    close = np.abs(one - two) <= 1e-5 * np.maximum(np.abs(one), np.abs(two)) + 1e-7
    return np.count_nonzero(close.all(axis=1)) / len(a.keys() | b.keys())


def symbols_by_key(histories: Histories) -> dict[int, tuple[int, ...]]:
    rows = zip(histories.key.tolist(), histories.symbols, histories.length.tolist(), strict=True)
    return {key: tuple(sorted(symbols[:length].tolist())) for key, symbols, length in rows}


#: ways the trace is set up: each changes which numbers, rays and records there are
VARIANTS = {
    "defaults": {},
    "isotropic sky": {"sky": [IsotropicSky()]},
    "no sky sampling": {"sky_sampling": False},
    "no split": {"shadow_splits": 1},
    "sixteen ways": {"shadow_splits": 16, "samples_per_pixel": 8},
    "not a power of two": {"samples_per_pixel": 13, "samples_per_batch": 5},
    "one sample": {"samples_per_pixel": 1},
    "no stratification": {"stratify_pixels": False},
    "sub-nets": {"noise_sub_nets": True, "noise_wavelength_nm": (550.0, 850.0)},
    "noise": {"noise_wavelength_nm": (550.0, 850.0), "samples_per_pixel": 32},
    "roulette at once": {"roulette_from": 0},
    "one bounce": {"max_depth": 1},
    "two tiles": {"tile_size": 13},
    "orthographic": {"camera": Camera(16, 16, 0.3, view_zenith_deg=35.0,
                                      projection="orthographic")},
}  # fmt: skip


def trace(monkeypatch: pytest.MonkeyPatch, choice: str, **kw) -> tuple[Renderer, list[Tile]]:
    made = renderer(monkeypatch, choice, **kw)
    return made, list(made.tiles())


@pytest.mark.parametrize("variant", VARIANTS)
def test_histories_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """WP-1.16d1 equality, light records and path histories: the same keys and symbols, at
    least 99.9 % of (pixel, history) pairs with weights within 1e-5 relative."""
    kw = {"surface_reflectance": True, **VARIANTS[variant]}
    _, python = trace(monkeypatch, "python", **kw)
    _, rust = trace(monkeypatch, "rust", **kw)
    for a, b in zip(python, rust, strict=True):
        assert agreement(a.histories, b.histories) >= 0.999
        one, two = symbols_by_key(a.histories), symbols_by_key(b.histories)
        shared = one.keys() & two.keys()
        assert len(shared) >= 0.999 * len(one.keys() | two.keys())
        assert all(one[k] == two[k] for k in shared)
        assert b.histories.n_channels == a.histories.n_channels
        assert b.truncated_fraction == pytest.approx(a.truncated_fraction, abs=1e-3)
        assert b.vertices_per_path == pytest.approx(a.vertices_per_path, rel=1e-3, abs=0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_truth_and_noise_groups_match(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """WP-1.16d1 equality, noise groups and truth sums: as the paths."""
    kw = {"surface_reflectance": True, **VARIANTS[variant]}
    _, python = trace(monkeypatch, "python", **kw)
    _, rust = trace(monkeypatch, "rust", **kw)
    for a, b in zip(python, rust, strict=True):
        assert np.array_equal(a.missed, b.missed)
        for name in ("material_id", "class_id", "instance_id"):
            assert np.mean(getattr(a.truth, name) == getattr(b.truth, name)) >= 0.999, name
        for name in ("material_abundance", "class_abundance", "shadow_fraction"):
            assert np.abs(getattr(a.truth, name) - getattr(b.truth, name)).max() <= 1e-6, name
        np.testing.assert_allclose(b.truth.height_m, a.truth.height_m, atol=1e-5, rtol=1e-6)
        wavelengths = WL
        np.testing.assert_allclose(
            b.surface_reflectance(wavelengths), a.surface_reflectance(wavelengths), atol=1e-6
        )
        assert (a.noise is None) == (b.noise is None)
        if a.noise is not None:
            for one, two in ((a.noise.k_dir, b.noise.k_dir), (a.noise.k_sky, b.noise.k_sky)):
                near = np.abs(one - two) <= 1e-5 * np.abs(one) + 1e-9
                assert np.mean(near | (np.isnan(one) & np.isnan(two))) >= 0.999


def arrays(tiles: list[Tile]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for tile in tiles:
        transfer, truth = tile.transfer(WL), tile.truth
        out += [transfer.k_dir, transfer.k_sky, truth.instance_id, truth.class_id]
        out += [truth.material_abundance, truth.shadow_fraction, truth.height_m]
        if tile.noise is not None:
            out += [tile.noise.k_dir, tile.noise.k_sky]
    return out


def test_images_of_paired_seeds_agree(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16d1 equality, images: 16 pairs of renders with seeds from ``SeedSequence(116)``;
    for every 4 x 4 pixel block and wavelength |z| < 5 for the mean of the paired differences,
    and the difference at most 0.1 % of the image mean."""
    images: dict[str, list[np.ndarray]] = {"python": [], "rust": []}
    for seed in np.random.SeedSequence(116).generate_state(16):
        for choice, out in images.items():
            _, tiles = trace(monkeypatch, choice, seed=int(seed), samples_per_pixel=8)
            (tile,) = tiles
            transfer = tile.transfer(WL)
            image = transfer.k_dir + transfer.k_sky.sum(axis=0)
            out.append(image.reshape(5, 4, 6, 4, 3).mean(axis=(1, 3)))
    difference = np.stack(images["rust"]) - np.stack(images["python"])
    mean = difference.mean(axis=0)
    error = difference.std(axis=0, ddof=1) / 4.0
    reference = np.stack(images["python"]).mean(axis=0)
    # where the two are the same to rounding there is no spread to divide by
    same = np.abs(mean) <= 1e-6 * np.abs(reference)
    z = np.where(same, 0.0, mean / np.maximum(error, 1e-30))
    assert np.abs(z).max() < 5
    assert np.abs(mean).max() <= 1e-3 * reference.mean()


@pytest.mark.parametrize("workers", [4, 8])
def test_threads_give_the_same_bytes(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """WP-1.16d1: one core on one machine gives the same bytes on 1, 4 and 8 threads."""
    kw = {"tile_size": 8, "noise_wavelength_nm": (550.0,), "surface_reflectance": True}
    _, one = trace(monkeypatch, "rust", workers=1, **kw)
    _, many = trace(monkeypatch, "rust", workers=workers, **kw)
    for a, b in zip(arrays(one), arrays(many), strict=True):
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("after", [1, 4, 9])
def test_cancelling_stops_at_the_same_bounce(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, after: int
) -> None:
    """WP-1.16d1: ``check`` is called before every bounce, as often as by the Python tracer,
    and stops the tile by raising; the renderer can trace again."""

    class StopError(Exception):
        pass

    counts = {}
    for choice in ("python", "rust"):
        made = renderer(monkeypatch, choice, samples_per_pixel=32)
        calls = []

        def check(calls: list[int] = calls) -> None:
            calls.append(1)

        made.check = check
        list(made.tiles())
        counts[choice] = len(calls)

        def stop(calls: list[int] = calls) -> None:
            calls.append(1)
            if len(calls) == after:
                raise StopError

        calls.clear()
        made.check = stop
        with pytest.raises(StopError):
            list(made.tiles())
        assert len(calls) == after
        made.check = None
        assert len(list(made.tiles())) == 1
    assert counts["rust"] == counts["python"] > after


def test_instanced_and_cut_out_geometry_matches(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16d1: instanced meshes, and cut-outs (which the intersector handles)."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 100)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 10)
    checker = Texture(np.indices((8, 8)).sum(axis=0) % 2)
    square = plane_mesh()
    cut = dataclasses.replace(square, masks=(AlphaMask(checker),), face_mask=np.zeros(2, int))
    ball = sphere_mesh(2)
    placed = [(0, (x, y, 0.5)) for x in (-1.0, 0.0, 1.0) for y in (-1.0, 1.0)]
    instances = [
        Instance(mesh, transform_matrix(at, scale=(0.3, 0.3, 0.3)), (0,), k + 1, 0)
        for k, (mesh, at) in enumerate(placed)
    ]
    instances.append(Instance(1, transform_matrix((0, 0, 1.2), (10, 0, 0), (2, 2, 1)), (1,), 9, 0))
    materials = [Lambertian(curve("a", 0.2, 0.5, 0.8)), Lambertian(curve("b", 0.6, 0.4, 0.2))]
    scene = build_scene([ball, cut], instances, materials, ground_material=0)
    made = {}
    for choice in ("python", "rust"):
        out = renderer(monkeypatch, choice, scene)
        assert out.intersector.name == "embree-instanced"
        made[choice] = list(out.tiles())
    (a,), (b,) = made["python"], made["rust"]
    assert agreement(a.histories, b.histories) >= 0.999
    assert np.array_equal(a.truth.instance_id, b.truth.instance_id)
    assert len(np.unique(a.truth.instance_id)) > 4


# -- the choice of the loop ---------------------------------------------------------------------


def unsupported_scene(feature: str) -> types.SimpleNamespace:
    wavelength = np.array([400.0, 900.0])
    grey = Lambertian(constant_curve(0.5))
    material = {
        "gloss": Gloss(constant_curve(0.5), constant_curve(0.04), 0.2),
        "glass or bare metal": Specular("m", wavelength, np.full((24, 2), 0.5), 0.2),
        "texture maps": Lambertian(constant_curve(0.5), Texture(np.ones((2, 2)))),
    }.get(feature, grey)
    table = MaterialTable([grey, material])
    if feature == "a kind of surface unknown to the loop":
        table.kind[0] = 9
    return types.SimpleNamespace(
        materials=table,
        layered=None,
        terrain=object() if feature == "terrain" else None,
        water=object() if feature == "water" else None,
    )


@pytest.mark.parametrize("feature", rust_loop.UNSUPPORTED_FEATURES)
def test_every_unsupported_feature_is_named(feature: str) -> None:
    """WP-1.16d1: the list of what the loop does not do is explicit and each entry is found."""

    class Other(IsotropicSky):
        pass

    sky = [Other() if feature.startswith("a sky basis") else IsotropicSky()]
    values = tracer.TraceSettings(
        samples_per_pixel=70_000 if feature.startswith("more than") else 4
    )
    found = rust_loop.unsupported_features(unsupported_scene(feature), sky, values)
    assert found == [feature]
    plain = unsupported_scene("nothing")
    assert rust_loop.unsupported_features(plain, [IsotropicSky()], tracer.TraceSettings()) == []


def test_an_unsupported_scene_goes_to_python_whole(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16d1: a gloss material keeps the run in the Python tracer, with the same bytes, and
    the provenance says why."""
    gloss = Gloss(curve("d", 0.2, 0.3, 0.4), constant_curve(0.04), 0.3)
    scene = parts_scene([(*plane(2.0, 0.5), [0])], [gloss])
    made = {}
    for choice in ("python", "rust"):
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
        out = Renderer(scene, small_camera(), 40.0, 120.0, settings=settings(seed=2))
        made[choice] = (arrays(list(out.tiles())), out.provenance()["tracer"])
    assert made["rust"][1] == {"loop": "python", "not_in_the_rust_loop": ["gloss"]}
    for a, b in zip(made["python"][0], made["rust"][0], strict=True):
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize(
    ("choice", "loop"), [("auto", "rust"), ("rust", "rust"), ("python", "python")]
)
def test_which_choice_uses_the_loop(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, choice: str, loop: str
) -> None:
    """WP-1.16f: ``auto`` takes the loop as ``rust`` does, ``python`` never; the provenance
    records which traced."""
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    out = Renderer(plain_scene(), small_camera(), 40.0, 120.0, settings=settings())
    assert out.tracer_name == loop
    assert out.provenance()["tracer"] == {"loop": loop, "not_in_the_rust_loop": []}


def test_by_default_a_machine_without_the_core_renders_in_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WP-1.16f: the default asks for nothing: without ``orss-core`` the Python tracer
    traces."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    monkeypatch.delenv(rust_core.CHOICE_VARIABLE, raising=False)
    monkeypatch.setitem(sys.modules, "orss_core", None)
    rust_core._load.cache_clear()  # which core there is, is looked up once a process
    try:
        out = Renderer(plain_scene(), small_camera(), 40.0, 120.0, settings=settings())
        assert out.tracer_name == "python"
        assert next(iter(out.tiles())).transfer(WL).k_dir.max() > 0.0
    finally:
        rust_core._load.cache_clear()


@pytest.mark.parametrize("loop", ["rust", "python"])
def test_the_default_gives_the_same_bytes_for_any_workers_and_tile_size(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch, loop: str
) -> None:
    """WP-1.16f: with ``ORSS_CORE`` unset, an image of a scene the loop takes, and of one it
    leaves to Python (gloss), is the same bytes on 1, 4 and 8 workers and in tiles of 7, 13
    and 64 pixels."""
    pytest.importorskip("embreex", reason="the 'render' extra is not installed")
    monkeypatch.delenv(rust_core.CHOICE_VARIABLE, raising=False)
    gloss = Gloss(curve("d", 0.2, 0.3, 0.4), constant_curve(0.04), 0.3)
    scene = plain_scene() if loop == "rust" else parts_scene([(*plane(2.0, 0.5), [0])], [gloss])
    camera = small_camera(20, 24, 0.2, view_zenith_deg=20.0)
    values = settings(
        samples_per_pixel=8,
        seed=11,
        noise_wavelength_nm=(550.0,),
        surface_reflectance=True,
    )
    images = set()
    for workers, tile_size in ((1, 64), (4, 13), (8, 7)):
        made = Renderer(
            scene,
            camera,
            40.0,
            120.0,
            bases(),
            dataclasses.replace(values, workers=workers, tile_size=tile_size),
        )
        assert made.tracer_name == loop
        image = np.zeros((20, 24, 3))
        shadow = np.zeros((20, 24))
        for tile in made.tiles():
            transfer, truth = tile.transfer(WL), tile.truth
            rows = slice(truth.row_offset, truth.row_offset + truth.shadow_fraction.shape[0])
            cols = slice(truth.col_offset, truth.col_offset + truth.shadow_fraction.shape[1])
            image[rows, cols] = transfer.k_dir + transfer.k_sky.sum(axis=0)
            shadow[rows, cols] = truth.shadow_fraction
        images.add(image.tobytes() + shadow.tobytes())
    assert len(images) == 1


# -- what the core refuses ----------------------------------------------------------------------


def test_hostile_input_to_the_core_is_an_error(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16d1: indices, lengths and budgets are checked at the boundary; the caller gets an
    exception of ``orss.errors``, and a failed tile cannot be used again."""
    made = renderer(monkeypatch, "rust")
    scene = made._trace_scene
    settings_of = made._trace_settings()

    def run(**changes: object) -> None:
        intersector = changes.pop("intersector", scene.intersector)
        budget = changes.pop("budget", rust_loop.DEFAULT_BUDGET_BYTES)
        out = dataclasses.replace(scene, intersector=intersector, **changes)
        compiled = rust_loop.compile_scene(core, out, made.sky_bases, True)
        rust_loop.trace_block(
            core, compiled, out, made.camera, made.sun, len(made.sky_bases), settings_of, 1,
            (0, 0, 4, 4), budget_bytes=budget,
        )  # fmt: skip

    run()
    with pytest.raises((RenderError, InvalidSurfaceParameterError), match="ground"):
        run(ground_material=99)
    with pytest.raises((RenderError, InvalidSurfaceParameterError), match="material_name"):
        run(material_name=scene.material_name + 50)
    with pytest.raises((RenderError, InvalidSurfaceParameterError), match="smaller tiles"):
        run(budget=10_000)

    class Wrong:
        thread_safe = True

        def __init__(self, **bad: int) -> None:
            self.bad = bad

        def intersect(self, origin: np.ndarray, direction: np.ndarray) -> Hits:
            found = scene.intersector.intersect(origin, direction)
            return dataclasses.replace(
                found, **{k: getattr(found, k) + v for k, v in self.bad.items()}
            )

        def occluded(self, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
            return scene.intersector.occluded(origin, direction)[:-1]

    for bad in ({"face": 10_000}, {"instance": -100}, {"index": 10_000_000}, {}):
        with pytest.raises((RenderError, InvalidSurfaceParameterError), match=r"hits|blocked"):
            run(intersector=Wrong(**bad))


def test_a_slot_outside_the_material_table_is_refused(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounds of each instance's slots are checked when the scene is copied."""
    made = renderer(monkeypatch, "rust")
    scene = made._trace_scene
    real = rust_loop.geometry_tables

    def shifted(geometry: Geometry) -> dict[str, np.ndarray]:
        tables = real(geometry)
        tables["slot_offset"] = tables["slot_offset"] + np.uint32(len(tables["material"]))
        return tables

    monkeypatch.setattr(rust_loop, "geometry_tables", shifted)
    with pytest.raises((RenderError, InvalidSurfaceParameterError), match="slot_offset"):
        rust_loop.compile_scene(core, scene, made.sky_bases, True)


def held_by(core: types.ModuleType, made: Renderer, budget: int) -> None:
    scene = made._trace_scene
    compiled = rust_loop.compile_scene(core, scene, made.sky_bases, True)
    rust_loop.trace_block(
        core, compiled, scene, made.camera, made.sun, len(made.sky_bases),
        made._trace_settings(), 1, (0, 0, 20, 24), budget_bytes=budget,
    )  # fmt: skip


def test_the_budget_is_checked_while_the_tile_is_traced(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A budget that the arrays made at the start fit and the records do not: refused during
    the trace, before the merged copy is made."""
    made = renderer(
        monkeypatch, "rust", samples_per_pixel=64, samples_per_batch=4, max_depth=30,
        roulette_survival=1.0,
    )  # fmt: skip
    started: list[int] = []
    made.check = lambda: started.append(1)
    real = rust_loop.trace_block

    def checked(*args: object, **kw: object) -> object:
        return real(*args, check=made.check, **kw)

    monkeypatch.setattr(rust_loop, "trace_block", checked)
    low, high = 2**10, 2**32
    while high - low > 2**10:  # the least budget the whole tile gets through
        middle = (low + high) // 2
        try:
            held_by(core, made, middle)
            high = middle
        except HistoryLimitError:
            low = middle
    started.clear()
    with pytest.raises(HistoryLimitError, match="smaller tiles"):
        held_by(core, made, low)
    assert started  # rays were traced: it was not the check before the first of them


def test_the_core_counts_histories_as_python_does(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16h: the limit of the table is the same count in both loops: the block gets
    through at its own table's size and not at a byte less."""
    made = renderer(monkeypatch, "rust")
    size = renderer(monkeypatch, "python").trace_tile((0, 0, 8, 9)).histories.table_bytes
    assert made.trace_tile((0, 0, 8, 9)).histories.table_bytes == size
    assert len(made.trace_tile((0, 0, 8, 9)).parts) == 1
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", size)
    assert len(made.trace_tile((0, 0, 8, 9)).parts) == 1
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", size - 1)
    assert len(made.trace_tile((0, 0, 8, 9)).parts) == 4


def test_a_tile_over_the_limit_is_split_by_the_core(
    core: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16h (finding M1 of WP-1.16g): never handed to the Python tracer, which holds more."""

    def refuse(*args: object, **kw: object) -> None:
        raise AssertionError("the Python tracer was called")

    made = renderer(monkeypatch, "rust")
    monkeypatch.setattr(renderer_module, "trace_block", refuse)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", 8_000)
    assert max(len(tile.parts) for tile in made.tiles()) > 1


MEASURE = """
import resource, sys, types
import numpy as np
from orss import rust_core
from orss.render import rust_loop
from tests.render import test_rust_loop as t

scale = 1 if sys.platform == "darwin" else 1024
patch = __import__("pytest").MonkeyPatch()
made = t.renderer(patch, "rust", samples_per_pixel=64, max_depth=40, roulette_survival=1.0,
                  tile_size=96, camera=t.small_camera(96, 96, 0.04))
found = {}
real = rust_loop._result
def result(tile, sizes, *args):
    found.update(sizes)
    return real(tile, sizes, *args)
rust_loop._result = result
core = rust_core.module()
scene = made._trace_scene
compiled = rust_loop.compile_scene(core, scene, made.sky_bases, True)
def run(block):
    rust_loop.trace_block(core, compiled, scene, made.camera, made.sun, len(made.sky_bases),
                          made._trace_settings(), 1, block, budget_bytes=2**34)
run((0, 0, 2, 2))
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
run((0, 0, 96, 96))
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
print(after - before, found["counted_bytes"])
"""


@pytest.mark.exhaustive
def test_the_memory_counted_covers_the_peak(core: types.ModuleType) -> None:
    """A tile of many histories: the process grows by less than 1.3 times what the budget
    counted (``ru_maxrss`` in a process of its own)."""
    out = subprocess.run(
        [sys.executable, "-c", MEASURE], capture_output=True, text=True, check=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
    )  # fmt: skip
    grown, counted = (int(v) for v in out.stdout.split()[-2:])
    assert counted > 100 * 2**20  # else the measurement is of noise
    assert grown < 1.3 * counted, f"grown {grown >> 20} MiB, counted {counted >> 20} MiB"
