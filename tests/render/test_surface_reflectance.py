"""WP-1.10f: surface reflectance from the camera samples of the image.

The oracle is a regular grid of rays through every pixel, cast and mixed here, far finer than
the samples: what each pixel sees, by area.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, settings, small_camera

from orss.errors import RenderError
from orss.render.materials import BiLambertian, Lambertian, Mixture, Texture
from orss.render.renderer import Renderer
from orss.render.scene import RenderScene, build_scene, compile_scene
from orss.scene.spec.models import SceneSpec

#: these tests are about the Python tracer
pytestmark = pytest.mark.usefixtures("python_tracer")

SUN = (40.0, 150.0)
GRID = 128  # reference rays per pixel side


def spectral(*values: float) -> dict[str, Any]:
    return {"type": "tabulated", "wavelength_nm": [float(w) for w in WL], "values": list(values)}


def document(ground: str) -> dict[str, Any]:
    """A turned slab over the ground, so that its edges cross pixels at an angle."""
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": SUN[0], "solar_azimuth_deg": SUN[1]},
        "ground": {"material": ground},
        "materials": {
            "low": {"reflectance": spectral(0.05, 0.1, 0.4)},
            "high": {"reflectance": spectral(0.8, 0.7, 0.6)},
            "paint": {"reflectance": spectral(0.5, 0.9, 0.2)},
            "worn": {
                "type": "layered",
                "base": {"material": "low", "brightness": {"cv": 0.2}},
                "layers": [
                    {"type": "noise", "material": "high", "coverage": 0.4, "scales_m": [1.5, 0.3]},
                    {
                        "type": "markings",
                        "material": "paint",
                        "strokes": [
                            {
                                "type": "segment",
                                "start_m": [-3, -1],
                                "end_m": [3, -0.6],
                                "width_m": 0.3,
                            }
                        ],
                    },
                ],
            },
        },
        "objects": {
            "slab": {
                "geometry": {"type": "box", "size_m": [2.2, 1.6, 0.4]},
                "transform": {"translation_m": [0.1, 0.2, 0.2], "rotation_deg": [0, 0, 23]},
                "material": "paint",
                "semantic_class": "building",
                "instance_id": 1,
            }
        },
    }


def scene_of(ground: str) -> RenderScene:
    return compile_scene(SceneSpec.model_validate(document(ground)), seed=3)


def renderer(scene: RenderScene, seed: int = 0, **kw: Any) -> Renderer:
    camera = kw.pop("camera", small_camera(gsd=0.5))
    kw.setdefault("surface_reflectance", True)
    return Renderer(scene, camera, *SUN, settings=settings(seed=seed, **kw))


def rendered(found: Renderer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(surface reflectance, abundance, K_dir) of one render."""
    rows, cols = found.image_shape
    reflectance = np.zeros((rows, cols, len(WL)))
    abundance = np.zeros((rows, cols, len(found.labels.materials)))
    k_dir = np.zeros((rows, cols, len(WL)))
    for tile in found.tiles():
        r, c = tile.row_offset, tile.col_offset
        h, w = tile.missed.shape
        reflectance[r : r + h, c : c + w] = tile.surface_reflectance(WL)
        abundance[r : r + h, c : c + w] = tile.truth.material_abundance
        k_dir[r : r + h, c : c + w] = tile.transfer(WL).k_dir
    return reflectance, abundance, k_dir


def by_grid(found: Renderer) -> np.ndarray:
    """The oracle: the mean, over a regular grid of rays through each pixel, of the reflectance
    of what each ray hits first (a layered surface: its materials by their area fractions)."""
    scene = found.scene
    rows, cols = found.image_shape
    table = scene.materials
    spectra = table.spectra(WL)
    geometry = scene.geometry(np.zeros(3))
    out = np.zeros((rows, cols, len(WL)))
    offsets = (np.arange(GRID) + 0.5) / GRID
    u = (np.arange(cols)[:, None] + offsets).ravel()
    for row in range(rows):
        vv, uu = np.meshgrid(row + offsets, u, indexing="ij")
        origin, direction = found.camera.rays(uu.ravel(), vv.ravel(), np.zeros(3))
        hits = found.intersector.intersect(origin.astype(np.float32), direction.astype(np.float32))
        ground = -origin[:, 2] / direction[:, 2]
        material = np.full(len(origin), scene.ground_material)
        xy = origin[:, :2] + ground[:, None] * direction[:, :2]
        nearer = hits.t <= ground[hits.index] * (1 + 1e-6) + 1e-6
        surface = geometry.surface(
            hits.instance[nearer], hits.face[nearer], hits.u[nearer], hits.v[nearer]
        )
        material[hits.index[nearer]] = surface.material
        xy[hits.index[nearer]] = surface.point[:, :2]
        value = spectra[table.first[material]]
        if scene.layered is not None:
            for at, numbers, fractions, _, _ in scene.layered.fractions(material, xy):
                value[at] = fractions.T @ spectra[table.first[numbers]]
        out[row] = value.reshape(GRID, cols, GRID, len(WL)).mean(axis=(0, 2))
    return out


@pytest.mark.parametrize(
    ("ground", "target_m", "entropy"),
    [
        ("low", (0.0, 0.0, 0.0), 1100),
        ("worn", (0.0, 0.0, 0.0), 1101),
        ("worn", (30.0, 30.0, 0.0), 1102),
    ],
    ids=["mixed_edges", "layered", "layered_away_from_the_origin"],
)
def test_surface_reflectance_is_the_mean_of_what_the_pixel_sees(
    ground: str, target_m: tuple[float, float, float], entropy: int
) -> None:
    """|z| < 5 against the grid for every pixel and band, over independent renders. The
    allowance of 0.002 (reflectance) is for the grid itself, which places an edge to half a grid
    step (below 0.004 of the contrast), and for slivers that 16 renders of 64 samples rarely meet.
    """
    scene = scene_of(ground)
    entropy = np.random.SeedSequence(1100 if ground == "low" else 1101).generate_state(16)
    values = np.stack([rendered(renderer(scene, int(s), samples_per_pixel=64))[0] for s in entropy])
    expected = by_grid(renderer(scene))
    error = values.std(0, ddof=1) / np.sqrt(len(values))
    difference = values.mean(0) - expected
    assert (np.abs(difference) <= 5 * error + 0.002).all()
    # the error over the whole image, where the edges average out
    totals = values.mean(axis=(1, 2))
    spread = totals.std(0, ddof=1) / np.sqrt(len(values))
    assert (np.abs(totals.mean(0) - expected.mean(axis=(0, 1))) <= 5 * spread + 2e-4).all()
    # edges are in the image: some pixels are mixtures
    assert (values.std(0) > 0.01).sum() > 10


def test_unlayered_reflectance_is_abundance_times_spectra_in_every_pixel() -> None:
    reflectance, abundance, _ = rendered(renderer(scene_of("low"), samples_per_pixel=16))
    found = renderer(scene_of("low"))
    names = found.labels.materials
    spectra = {"low": (0.05, 0.1, 0.4), "paint": (0.5, 0.9, 0.2)}
    table = np.array([spectra.get(name, (0.0, 0.0, 0.0)) for name in names])
    assert np.abs(reflectance - abundance @ table).max() < 1e-6  # float32 rounding
    share = abundance[..., names.index("paint")]
    assert ((share > 0.05) & (share < 0.95)).sum() > 3


def test_mixtures_scale_maps_and_leaves() -> None:
    """What the separate pass left out: a mixture is its weighted mean, a scale map multiplies,
    and of a leaf only the reflectance counts, not the transmittance."""
    first, second = curve("a", 0.1, 0.2, 0.3), curve("b", 0.7, 0.6, 0.5)
    half = Texture(np.full((2, 2), 0.5))
    quarter = Texture(np.full((2, 2), 0.25))
    cases = [
        (Mixture(first, second, 0.25), 0.75 * first.values + 0.25 * second.values),
        (Mixture(first, second, quarter), 0.75 * first.values + 0.25 * second.values),
        (Lambertian(second, scale=half), 0.5 * second.values),
        (BiLambertian(first, curve("t", 0.3, 0.3, 0.3)), first.values),
    ]
    for material, expected in cases:
        scene = build_scene([], [], [material], ground_material=0)
        reflectance = rendered(renderer(scene))[0]
        assert reflectance == pytest.approx(np.broadcast_to(expected, reflectance.shape), 1e-6)


def test_asking_for_it_leaves_the_image_and_labels_as_they_are() -> None:
    scene = scene_of("worn")
    with_it = renderer(scene, samples_per_pixel=16)
    without = renderer(scene, samples_per_pixel=16, surface_reflectance=False)
    for a, b in zip(with_it.tiles(), without.tiles(), strict=True):
        assert a.transfer(WL).k_dir.tobytes() == b.transfer(WL).k_dir.tobytes()
        assert a.transfer(WL).k_sky.tobytes() == b.transfer(WL).k_sky.tobytes()
        assert a.truth.material_abundance.tobytes() == b.truth.material_abundance.tobytes()
        with pytest.raises(RenderError, match="surface_reflectance"):
            b.surface_reflectance(WL)


def test_spectra_given_later_and_sky_without_hits() -> None:
    scene = scene_of("low")
    found = renderer(scene)
    tile = next(iter(found.tiles()))
    spectra = found.scene.materials.spectra(WL)
    assert tile.surface_reflectance(WL, spectra / 2) == pytest.approx(
        tile.surface_reflectance(WL) / 2, rel=1e-6, abs=0
    )
    with pytest.raises(RenderError, match="symbols"):
        tile.surface_reflectance(WL, spectra[0])


def test_pixels_that_see_the_sky_have_no_reflectance() -> None:
    camera = small_camera(8, 8, 200.0, altitude_m=100.0, view_zenith_deg=60.0)
    (tile,) = renderer(scene_of("low"), camera=camera).tiles()
    reflectance = tile.surface_reflectance(WL)
    assert tile.missed.any()
    assert not tile.missed.all()
    seen = ~np.isnan(tile.truth.height_m)
    assert np.isnan(reflectance[~seen]).all()
    assert np.isfinite(reflectance[seen]).all()
