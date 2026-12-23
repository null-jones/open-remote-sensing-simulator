"""WP-1.10g: at the camera hit of a layered surface every diffuse material there is recorded,
not one picked.

The oracles for the radiance are closed forms (flat ground, and ground beside a long wall with
two vertices to each path) and the same renderer with the averaging switched off (one material
picked at every hit), which has the same expectation.

Every test runs under the Python tracer and, where the core is installed, under the Rust loop
too (a render that the loop cannot do stays in Python).
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, renders, settings, small_camera, z_of_means

from orss import rust_core
from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.render import split, tracer
from orss.render.materials import BiLambertian, Gloss, Lambertian, Material, MaterialTable, Mixture
from orss.render.renderer import Renderer, RenderSettings, tile_bytes
from orss.render.scene import RenderScene, compile_scene
from orss.scene.spec.models import SceneSpec

SUN = (40.0, 150.0)
RHO = {"low": 0.15, "high": 0.75, "paint": 0.45, "grey": 0.3}
#: brighter towards one side: a second sky basis whose share differs from the first's
GRADED = TabulatedSky(0.0, [[1 + np.cos(np.radians(10 * k + 5)) for k in range(36)]] * 13)


CORES = ["python"]
if importlib.util.find_spec("orss_core") or os.environ.get("ORSS_REQUIRE_RUST") == "1":
    CORES.append("rust")


@pytest.fixture(autouse=True, params=CORES)
def _loop(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, request.param)


def document(*, wall: bool) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": SUN[0], "solar_azimuth_deg": SUN[1]},
        "ground": {"material": "worn"},
        "materials": {
            **{name: {"reflectance": value} for name, value in RHO.items()},
            "worn": {
                "type": "layered",
                # an even blend everywhere, so that every hit has something to choose between
                "base": {
                    "blend": [
                        {"material": "low", "share": 0.5},
                        {"material": "high", "share": 0.5},
                    ],
                    "sharpness": 0,
                },
                "layers": [
                    {"type": "noise", "material": "high", "coverage": 0.4, "scales_m": [1.5, 0.2]},
                    {"type": "noise", "material": "grey", "coverage": 0.3, "scales_m": [0.5, 0.1]},
                    {
                        "type": "markings",
                        "material": "paint",
                        "strokes": [
                            {
                                "type": "segment",
                                "start_m": [-3, -0.5],
                                "end_m": [3, 0.1],
                                "width_m": 0.4,
                            }
                        ],
                    },
                ],
            },
        },
    }
    if wall:  # along the north edge, so that paths meet the ground again after the wall
        doc["objects"] = {
            "wall": {
                "geometry": {"type": "box", "size_m": [12, 0.2, 4]},
                "transform": {"translation_m": [0, 2.2, 2]},
                "material": "high",
                "semantic_class": "building",
                "instance_id": 1,
            }
        }
    return doc


def compiled(*, wall: bool) -> RenderScene:
    return compile_scene(SceneSpec.model_validate(document(wall=wall)), seed=3)


def with_materials(scene: RenderScene, swapped: dict[str, Material]) -> RenderScene:
    """The scene with other materials under the same names among its layers' materials (a scene
    document cannot put a leaf or a mixture there; the tracer must still be right with them)."""
    table = scene.materials
    materials = list(table.materials)
    names = list(table.names or [])
    assert scene.layered is not None
    (entry,) = scene.layered.entries
    for row in entry.materials:
        materials[row] = swapped.get(names[row], materials[row])
    made = MaterialTable(materials, names)
    labels = replace(scene.labels, spectra=tuple(c.key for c in made.curves))
    return replace(scene, materials=made, labels=labels)


def with_lobes(scene: RenderScene) -> RenderScene:
    """The same scene with a gloss, a leaf and a mixture among its layers' materials."""
    return with_materials(
        scene,
        {
            "high": Gloss(curve("g", 0.3, 0.4, 0.5), curve("f", 0.1, 0.1, 0.1), 0.3),
            "grey": BiLambertian(curve("r", 0.2, 0.3, 0.4), curve("t", 0.2, 0.2, 0.2)),
            "paint": Mixture(curve("m1", 0.6, 0.5, 0.4), curve("m2", 0.1, 0.2, 0.9), 0.3),
        },
    )


def maker(
    scene: RenderScene, bases: list[Any] | None = None, **kw: Any
) -> Callable[[int], Renderer]:
    camera = small_camera(8, 8, 0.6, view_zenith_deg=20.0, view_azimuth_deg=180.0)
    kw.setdefault("samples_per_pixel", 16)
    return lambda seed: Renderer(
        scene, camera, *SUN, sky_bases=bases, settings=settings(seed=seed, **kw)
    )


def picked(make: Callable[[int], Renderer], count: int, entropy: int) -> tuple[Any, Any]:
    """``renders`` with one material picked at every hit, the camera hit included."""
    with pytest.MonkeyPatch.context() as patch:
        # the switch is in the Python tracer: the Rust loop always splits, so keep to Python
        patch.setenv(rust_core.CHOICE_VARIABLE, "python")
        patch.setattr(tracer, "split_first_hits", lambda *args: None)
        return renders(make, count, entropy)


def test_flat_ground_is_exact_at_every_sample_count() -> None:
    """On flat ground the sun gives rho cos(theta) / pi and the isotropic sky rho, so each pixel
    is its abundances times the reflectances, with no noise of choosing even at one sample."""
    scene = compiled(wall=False)
    for samples in (1, 16):
        found = maker(scene, samples_per_pixel=samples)(7)
        (tile,) = found.tiles()
        block = tile.transfer(WL)
        names = found.labels.materials
        rho = tile.truth.material_abundance @ np.array([RHO[n] for n in names])
        assert block.k_sky[0] == pytest.approx(
            np.repeat(rho[..., None], len(WL), -1), rel=1e-5, abs=0
        )
        sun = rho[..., None] * np.cos(np.radians(SUN[0])) / np.pi
        assert block.k_dir == pytest.approx(np.repeat(sun, len(WL), -1), rel=1e-5, abs=0)
    # pixels are mixtures, and picking one material for each sample does not give them exactly
    with pytest.MonkeyPatch.context() as patch:
        # the switch is in the Python tracer: the Rust loop always splits, so keep to Python
        patch.setenv(rust_core.CHOICE_VARIABLE, "python")
        patch.setattr(tracer, "split_first_hits", lambda *args: None)
        (other,) = maker(scene, samples_per_pixel=16)(7).tiles()
    assert np.median(np.abs(other.transfer(WL).k_sky[0][..., 0] - rho)) > 0.01


@pytest.mark.parametrize("lobes", [False, True], ids=["diffuse", "gloss_leaf_mixture"])
def test_the_mean_is_that_of_picking(lobes: bool) -> None:
    """|z| < 5 in every pixel, channel and band against picking, with a wall for later bounces
    and two sky bases. With a gloss and a leaf among the layers the diffuse picks are
    renormalised."""
    scene = compiled(wall=True)
    if lobes:
        scene = with_lobes(scene)
    count = 24
    make = maker(scene, [IsotropicSky(), GRADED], samples_per_pixel=16)
    averaged = renders(make, count, 1500 + lobes)
    reference = picked(make, count, 1600 + lobes)
    for a, b in zip(averaged, reference, strict=True):
        assert np.abs(z_of_means(a, b)).max() < 5
        # over the image, where a bias would not hide in one pixel's noise
        assert np.abs(z_of_means(a.mean(axis=(-3, -2)), b.mean(axis=(-3, -2)))).max() < 5


def test_the_pixel_noise_is_less_than_with_picking() -> None:
    """On flat diffuse layers the noise left is that of where the samples fall in the pixel: the
    standard deviation between renders, median over pixels, was half that of picking (0.49 for the
    sun and 0.54 for the sky when written)."""
    make = maker(compiled(wall=False))
    averaged = renders(make, 24, 1800)
    reference = picked(make, 24, 1801)
    for a, b in zip(averaged, reference, strict=True):
        assert np.median(a.std(0) / b.std(0)) < 0.7


A = Lambertian(curve("a", 0.05, 0.1, 0.5))
B = Lambertian(curve("b", 0.6, 0.3, 0.1))
LEAF = BiLambertian(curve("lr", 0.1, 0.3, 0.5), curve("lt", 0.05, 0.3, 0.45))
MIXED = Mixture(curve("m1", 0.0, 0.1, 0.9), curve("m2", 0.9, 0.6, 0.05), 0.3)
WALL_M, WALL_DISTANCE_M, PIXEL_M, WALL_RHO = 4.0, 1.0, 0.02, 0.8


def reflectance(material: Material) -> np.ndarray:
    if isinstance(material, Mixture):
        return (
            1 - material.weight
        ) * material.first.values + material.weight * material.second.values
    assert isinstance(material, Lambertian | BiLambertian)
    return material.reflectance.values


@pytest.mark.parametrize(
    "parts",
    [
        [(A, 0.3), (B, 0.7)],
        [(A, 0.2), (B, 0.5), (LEAF, 0.3)],
        [(A, 0.4), (MIXED, 0.6)],
        [(MIXED, 0.5), (LEAF, 0.5)],
    ],
    ids=["two", "two_and_leaf", "one_and_mixture", "mixture_and_leaf"],
)
def test_layered_ground_beside_a_long_wall_has_its_closed_form(
    parts: list[tuple[Material, float]],
) -> None:
    """Paths of two vertices (ground, then ground or wall). At distance ``y`` from a long wall of
    height ``H`` that faces the sun, the wall fills ``F = (1 - y / sqrt(y^2 + H^2)) / 2`` of the
    ground's cosine-weighted hemisphere, so with the area-weighted reflectance ``g``, the wall's
    ``r`` and the solar zenith ``t``: ``K_dir = g / pi (cos t + r sin t F)`` and, for the
    isotropic sky, ``K_sky = g ((1 - F) + r F / 2)`` (the wall sees half the sky). |z| < 5 of
    the image mean over 24 renders, and within 1 %."""
    names = ["low", "high", "grey"][: len(parts)]
    doc = document(wall=False)
    doc["sun"] = {"type": "angles", "solar_zenith_deg": SUN[0], "solar_azimuth_deg": 180.0}
    doc["materials"]["worn"] = {
        "type": "layered",
        "base": {
            "blend": [
                {"material": n, "share": share} for n, (_, share) in zip(names, parts, strict=True)
            ],
            "sharpness": 0,
        },
    }
    doc["materials"]["wall"] = {"reflectance": WALL_RHO}
    doc["objects"] = {
        "wall": {
            "geometry": {"type": "box", "size_m": [2000, 2, WALL_M]},
            "transform": {"translation_m": [0, 1, WALL_M / 2]},
            "material": "wall",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    scene = compile_scene(SceneSpec.model_validate(doc), seed=1)
    scene = with_materials(scene, {n: m for n, (m, _) in zip(names, parts, strict=True)})
    camera = small_camera(8, 8, PIXEL_M, target_m=(0.0, -WALL_DISTANCE_M, 0.0))
    found = renders(
        lambda seed: Renderer(
            scene, camera, SUN[0], 180.0, settings=settings(seed=seed, max_depth=2)
        ),
        24,
        1700,
    )
    g = sum(share * reflectance(material) for material, share in parts)
    y = WALL_DISTANCE_M + (np.arange(8) - 3.5) * PIXEL_M
    f = (1 - y / np.hypot(y, WALL_M)).mean() / 2
    zenith = np.radians(SUN[0])
    expected = (
        g / np.pi * (np.cos(zenith) + WALL_RHO * np.sin(zenith) * f),
        g * ((1 - f) + WALL_RHO * f / 2),
    )
    for values, exact in zip((found[0], found[1][:, 0]), expected, strict=True):
        means = values.mean(axis=(1, 2))  # (renders, wavelengths)
        error = means.std(0, ddof=1) / np.sqrt(len(means))
        assert np.abs((means.mean(0) - exact) / error).max() < 5
        assert means.mean(0) == pytest.approx(exact, rel=0.01, abs=0)


def test_every_noise_group_gets_its_share_of_the_split_records() -> None:
    """On flat ground each group's sums are an estimate of the pixel from its own samples, so
    each must lie between the darkest and the brightest material, and their mean is the image."""
    scene = compiled(wall=False)
    camera = maker(scene)(7).camera
    renderer = Renderer(
        scene, camera, *SUN, settings=settings(seed=7, noise_wavelength_nm=(550.0,))
    )
    (tile,) = renderer.tiles()
    assert tile.noise is not None
    groups = tile.noise.k_sky[:, 0, ..., 0]  # (groups, rows, cols)
    assert groups.shape[0] == 4
    assert np.all(groups > min(RHO.values()) - 1e-5)
    assert np.all(groups < max(RHO.values()) + 1e-5)
    assert groups.mean(axis=0) == pytest.approx(tile.transfer(WL).k_sky[0][..., 1], rel=1e-5, abs=0)
    sun = tile.noise.k_dir[..., 0] / (np.cos(np.radians(SUN[0])) / np.pi)
    assert sun == pytest.approx(groups, rel=1e-5, abs=0)


def test_spreading_in_small_chunks_gives_the_same_image() -> None:
    make = maker(compiled(wall=True))
    (whole,) = make(5).tiles()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(split, "_CHUNK", 8)
        (chunked,) = make(5).tiles()
    a, b = whole.transfer(WL), chunked.transfer(WL)
    assert b.k_dir == pytest.approx(a.k_dir, rel=1e-5, abs=0)
    assert b.k_sky == pytest.approx(a.k_sky, rel=1e-5, abs=0)


def test_only_the_spectra_at_the_hits_take_memory_and_the_estimate_counts_them() -> None:
    """Spectra that no layer holds do not widen the arrays; the tile's size grows with the
    spectra that a hit can be split into."""
    scene = compiled(wall=False)
    table = scene.materials
    unused = [Lambertian(curve(f"u{i}", 0.1, 0.1, 0.1 + i * 1e-4)) for i in range(500)]
    names = list(table.names or []) + [f"u{i}" for i in range(500)]
    made = MaterialTable([*table.materials, *unused], names)
    assert scene.layered is not None
    pad = np.full(500, -1, np.int64)
    layered = replace(scene.layered, entry_of=np.concatenate([scene.layered.entry_of, pad]))
    keys = np.arange(made.n_symbols, dtype=np.uint64)
    points = np.random.default_rng(0).uniform(-2.0, 2.0, (64, 2))
    marker = np.full(64, np.flatnonzero(layered.entry_of >= 0)[0])
    parts = layered.fractions(marker, points)
    layered.pick(parts, marker, np.random.default_rng(1).random(64))
    found = split.split_first_hits(made, layered, parts, marker, keys)
    assert found is not None
    assert found.share.shape[1] <= len(RHO)
    assert split.spectra_per_hit(made, layered) == len(RHO)
    plain = RenderSettings()
    assert tile_bytes(plain, 64, 64, 8, 100, 40) > tile_bytes(plain, 64, 64, 8, 100)


def test_a_scene_without_layers_never_reaches_the_averaging() -> None:
    doc = document(wall=True)
    doc["ground"]["material"] = "low"
    scene = compile_scene(SceneSpec.model_validate(doc), seed=3)

    def refuse(*args: object) -> None:
        raise AssertionError("an unlayered scene was split")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tracer, "split_first_hits", refuse)
        (tile,) = maker(scene)(1).tiles()
    assert np.isfinite(tile.transfer(WL).k_dir).all()
