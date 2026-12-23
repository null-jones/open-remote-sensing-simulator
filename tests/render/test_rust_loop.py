"""WP-1.16d1: the tracing loop of plain scenes in Rust against the Python tracer.

The Python tracer is the oracle (ADR-0006): it was written first and shares no code with the
Rust one. Tests that need the core are skipped where it is not installed, and fail instead
where ``ORSS_REQUIRE_RUST`` is 1 (CI).
"""

from __future__ import annotations

import importlib
import os
import types

import numpy as np
import pytest

from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import SKY_ZENITH_EDGES_DEG, TabulatedSky
from orss.render import rust_loop, sampling, streams, tracer
from orss.render.camera import Camera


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
