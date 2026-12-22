"""Running a renderer on the cases, and checks that need no expected image.

A renderer plugs in as one function, :class:`RenderFunction`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from scipy.stats import qmc

from orss.scene.spec import ConstantSpectrum, SceneSpec, SunAngles, TabulatedSpectrum
from validation.l1.cases import Case
from validation.l1.compare import Comparison, compare, compare_renders
from validation.l1.geometry import FloatArray
from validation.l1.oracles import Oracle
from validation.l1.radiometry import ISOTROPIC, SkyShape


@dataclass(frozen=True)
class Transfer:
    """What a renderer returns for one case.

    Attributes:
        k_dir_per_sr: ``(rows, columns, bands)``, radiance per unit irradiance on a plane
            normal to the beam, sr^-1. All zeros if not rendered.
        k_sky: ``(bases, rows, columns, bands)``, radiance per unit radiance of each sky shape.
        samples: paths per pixel, used to leave out pixels too finely divided to test.
        abundance: optional truth layer, the fraction of each pixel covered by each material,
            by material id; compared where the oracle knows it.
        shadow_fraction: optional truth layer, the fraction of each pixel where a visible
            surface that is not black is hidden from the sun by an object.
    """

    k_dir_per_sr: FloatArray
    k_sky: FloatArray
    samples: int
    abundance: Mapping[str, FloatArray] | None = None
    shadow_fraction: FloatArray | None = None


class RenderFunction(Protocol):
    """Render ``case.scene`` seen by ``case.view`` at ``case.wavelength_nm``.

    ``case.sky`` gives the sky shapes in order. The seed must decide all randomness: two seeds
    give independent images. Pixels use a box filter. Rows run from the top of the image.
    """

    def __call__(self, case: Case, seed: np.random.SeedSequence) -> Transfer: ...


def _run(
    render: RenderFunction, case: Case, seed: np.random.SeedSequence, count: int
) -> list[Transfer]:
    results = [render(case, child) for child in seed.spawn(count)]
    size = (case.view.rows, case.view.columns, len(case.wavelength_nm))
    for r in results:
        if r.k_dir_per_sr.shape != size or r.k_sky.shape != (len(case.sky), *size):
            raise ValueError(
                f"{case.name}: K_dir must have shape {size} (rows, columns, bands) and K_sky "
                f"{(len(case.sky), *size)}; got {r.k_dir_per_sr.shape} and {r.k_sky.shape}"
            )
    return results


def _renders(
    render: RenderFunction, case: Case, seed: np.random.SeedSequence, count: int
) -> tuple[FloatArray, FloatArray, int]:
    results = _run(render, case, seed, count)
    return (
        np.stack([r.k_dir_per_sr for r in results]),
        np.stack([r.k_sky for r in results]),
        sum(r.samples for r in results),
    )


def run_case(
    render: RenderFunction,
    case: Case,
    seed: np.random.SeedSequence,
    *,
    renders: int | None = None,
    resolution: float | None = 0.01,
) -> list[Comparison]:
    """Render a case several times and compare with its oracle.

    ``resolution`` is relative to the largest expected value of each image: the test fails if
    the noise is such that an offset of the image mean that large, beyond the oracle's own
    bound, would pass. ``renders`` defaults to ``case.renders``.
    """
    oracle = case.oracle()
    results = _run(render, case, seed, case.renders if renders is None else renders)
    k_dir = np.stack([r.k_dir_per_sr for r in results])
    k_sky = np.stack([r.k_sky for r in results])
    pixels = oracle.testable(sum(r.samples for r in results))
    images = [("K_sky " + s.name, k_sky[:, j], oracle.k_sky[j]) for j, s in enumerate(case.sky)]
    bounds = [oracle.k_sky_bound] * len(images)
    if math.isfinite(oracle.k_dir_bound_per_sr):
        images.append(("K_dir", k_dir, oracle.k_dir_per_sr))
        bounds.append(oracle.k_dir_bound_per_sr)
    for name, layers, expected in _truth_layers(results, oracle):
        images.append((name, layers, expected))
        bounds.append(oracle.edge_bound)
    out: list[Comparison] = []
    for (name, stack, expected), bound in zip(images, bounds, strict=True):
        largest = float(np.abs(expected[oracle.mask]).max())
        out += compare_renders(
            stack,
            expected,
            tolerance=bound,
            # An image that must be black has no scale; it must simply be black.
            resolution=None if resolution is None or largest == 0 else resolution * largest + bound,
            mask=oracle.mask,
            pixel_mask=pixels,
            name=f"{case.name}, {name}",
        )
    return out


def _truth_layers(
    results: Sequence[Transfer], oracle: Oracle
) -> list[tuple[str, FloatArray, FloatArray]]:
    """Truth layers that both sides have, with a trailing axis of length 1."""
    layers = []
    maps = [r.abundance for r in results if r.abundance is not None]
    if len(maps) == len(results):
        for material, expected in oracle.abundance.items():
            # A renderer may leave out a material that it never saw.
            stack = np.stack([m.get(material, np.zeros(expected.shape)) for m in maps])
            layers.append((f"abundance of {material}", stack[..., None], expected[..., None]))
    shadows = [r.shadow_fraction for r in results if r.shadow_fraction is not None]
    if len(shadows) == len(results) and oracle.shadow_fraction is not None:
        expected = oracle.shadow_fraction
        layers.append(("shadow fraction", np.stack(shadows)[..., None], expected[..., None]))
    return layers


def _difference(name: str, stack: FloatArray, scale: float, tolerance: float = 0.0) -> Comparison:
    """Whether per-render image means of a quantity that should vanish average to zero.

    ``scale`` is the size of the terms that cancel; it sets the rounding allowance.
    """
    count = len(stack)
    means = stack.reshape(count, -1, stack.shape[-1]).mean(axis=1)
    return compare(
        means.mean(axis=0),
        np.zeros(means.shape[1]),
        means.std(axis=0, ddof=1) / math.sqrt(count),
        tolerance=tolerance + 1e-5 * scale,
        renders=count,
        name=name,
    )


def check_sky_superposition(
    render: RenderFunction,
    case: Case,
    first: SkyShape,
    second: SkyShape,
    seed: np.random.SeedSequence,
    *,
    renders: int = 16,
) -> Comparison:
    """``K_sky`` of ``2 b_1 + 3 b_2`` must be ``2 K_sky,1 + 3 K_sky,2``. Any scene."""
    both = SkyShape("combined", lambda s: 2 * first.along(s) + 3 * second.along(s))
    case = replace(case, sky=(ISOTROPIC, first, second, both))
    _, k, _ = _renders(render, case, seed, renders)
    return _difference(
        f"{case.name}, sky superposition", k[:, 3] - 2 * k[:, 1] - 3 * k[:, 2], float(k[:, 3].max())
    )


def scale_reflectance(scene: SceneSpec, factor: float) -> SceneSpec:
    """The same scene with every reflectance multiplied by a factor of at most 1."""
    data = scene.model_dump()
    for name, material in scene.materials.items():
        source = material.reflectance
        target = data["materials"][name]["reflectance"]
        if isinstance(source, ConstantSpectrum):
            target["value"] = source.value * factor
        elif isinstance(source, TabulatedSpectrum):
            target["values"] = [v * factor for v in source.values]
    return SceneSpec.model_validate(data)


def check_reflectance_linearity(
    render: RenderFunction, case: Case, seed: np.random.SeedSequence, *, renders: int = 16
) -> list[Comparison]:
    """Halving every reflectance must halve both transfers.

    Valid only where one reflection is the whole answer: nothing that reflects sees anything
    else that reflects. (With interreflection the change must be larger than a half.)
    """
    one, two = seed.spawn(2)
    dir_full, sky_full, _ = _renders(render, case, one, renders)
    dim = replace(case, scene=scale_reflectance(case.scene, 0.5))
    dir_half, sky_half, _ = _renders(render, dim, two, renders)
    return [
        _difference(
            f"{case.name}, {name} linear in reflectance", 2 * half - full, float(full.max())
        )
        for name, half, full in (("K_dir", dir_half, dir_full), ("K_sky", sky_half, sky_full))
    ]


def with_sun(scene: SceneSpec, zenith_deg: float, azimuth_deg: float) -> SceneSpec:
    """The same scene under another sun."""
    data = scene.model_dump()
    data["sun"] = {
        "type": "angles",
        "solar_zenith_deg": float(zenith_deg),
        "solar_azimuth_deg": float(azimuth_deg % 360),
    }
    return SceneSpec.model_validate(data)


def check_reciprocity(
    render: RenderFunction,
    case: Case,
    other: tuple[float, float],
    seed: np.random.SeedSequence,
    *,
    renders: int = 16,
) -> Comparison:
    """Swapping sun and camera must not change the light an object sends out.

    For any scene of finite extent on black ground, ``J(a -> b) = integral of K_dir dA`` over
    the image (area perpendicular to the view, W/sr per unit normal irradiance) equals
    ``J(b -> a)``, reflections between surfaces included. The view of ``case`` must contain
    every reflecting surface from both directions. ``other`` is the (zenith, azimuth) of the
    second direction; the first is the case's own view direction. A perspective camera breaks
    the symmetry by about object size over altitude, which is allowed for with an object as
    large as the image; use an orthographic view for a sharp test.
    """
    if not isinstance(case.scene.sun, SunAngles):
        raise TypeError("the scene must give the sun by its angles")
    zenith, azimuth = case.view.view_zenith_deg, case.view.view_azimuth_deg
    forward = replace(case, scene=with_sun(case.scene, *other))
    back = replace(
        case,
        scene=with_sun(case.scene, zenith, azimuth),
        view=replace(case.view, view_zenith_deg=other[0], view_azimuth_deg=other[1] % 360),
    )
    one, two = seed.spawn(2)
    a = _renders(render, forward, one, renders)[0].sum(axis=(1, 2)) * forward.view.pixel_area_m2
    b = _renders(render, back, two, renders)[0].sum(axis=(1, 2)) * back.view.pixel_area_m2
    allowance = 0.0
    if case.view.projection == "perspective":
        extent = max(case.view.rows, case.view.columns) * case.view.nadir_gsd_m
        steepest = math.tan(math.radians(max(zenith, other[0])))
        allowance = 2 * extent / case.view.altitude_m * (1 + steepest) * float(np.mean(a))
    return _difference(f"{case.name}, reciprocity", (a - b)[:, None, :], float(a.max()), allowance)


def sun_weight(zenith_deg: float) -> float:
    """One over the density of the sun's ``cos(zenith)`` in :func:`check_sky_from_sun`."""
    return 1.0 / (0.5 + math.cos(math.radians(zenith_deg)))


def sun_term(case: Case, lit: Case, transfer: Transfer) -> FloatArray:
    """One sun's estimate of each ``K_sky`` image mean, ``(skies, bands)``."""
    sun = lit.scene.sun
    assert isinstance(sun, SunAngles)  # noqa: S101 - made by with_sun
    weight = 2 * math.pi * sun_weight(sun.solar_zenith_deg)
    mean = transfer.k_dir_per_sr.mean(axis=(0, 1))
    shapes = [s.evaluate(sun.solar_zenith_deg, sun.solar_azimuth_deg) for s in case.sky]
    return np.array([weight * float(b) * mean for b in shapes])


def check_sky_from_sun(
    render: RenderFunction,
    case: Case,
    seed: np.random.SeedSequence,
    *,
    suns: int = 1024,
    replicates: int = 16,
) -> list[Comparison]:
    """The sky is many suns: ``K_sky,j = integral of b_j(s) K_dir(s) d(omega)``.

    Ties the two outputs together, including the factor of pi between their units, on any
    scene with any reflections. Image means are compared.

    The suns are ``replicates`` independently scrambled Sobol nets of ``suns / replicates``
    points (a power of two) in the azimuth and in ``u``, with
    ``cos(zenith) = (sqrt(1 + 8 u) - 1) / 2``: a density ``1/2 + cos(zenith)``, half uniform
    and half towards the zenith, where ``K_dir`` is large, with weights bounded by 2. Each net
    gives an unbiased estimate; their scatter is the standard error.
    """
    per_net = suns // replicates
    if replicates < 2 or per_net * replicates != suns or per_net & (per_net - 1):
        raise ValueError("suns must be replicates times a power of two, with 2 or more nets")
    draw, sky_seed, *children = seed.spawn(suns + 2)
    rng = np.random.default_rng(draw)
    nets = [
        qmc.Sobol(2, scramble=True, rng=rng).random_base2(per_net.bit_length() - 1)
        for _ in range(replicates)
    ]
    u, turns = np.concatenate(nets).T
    cosines = (np.sqrt(1 + 8 * u) - 1) / 2
    zeniths = np.minimum(np.degrees(np.arccos(cosines)), 89.999)
    terms = []
    for zenith, azimuth, child in zip(zeniths, 360 * turns, children, strict=True):
        lit = replace(case, scene=with_sun(case.scene, zenith, azimuth))
        terms.append(sun_term(case, lit, render(lit, child)))
    estimate = np.array(terms).reshape(replicates, per_net, len(case.sky), -1).mean(axis=1)
    sky = _renders(render, case, sky_seed, 16)[1].mean(axis=(2, 3))
    error = np.sqrt(estimate.var(axis=0, ddof=1) / replicates + sky.var(axis=0, ddof=1) / len(sky))
    return [
        compare(
            estimate.mean(axis=0)[j],
            sky.mean(axis=0)[j],
            error[j],
            renders=min(replicates, len(sky)),
            name=f"{case.name}, {s.name} sky as a sum of suns",
        )
        for j, s in enumerate(case.sky)
    ]


def summary(comparisons: Sequence[Comparison]) -> str:
    """One line for each comparison."""
    return "\n".join(str(c) for c in comparisons)
