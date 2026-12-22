"""WP-1.10a: the whole chain, checked on the written files against independent expectations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.services.run.conftest import (
    BANDS,
    RunWriter,
    files_of,
    plate_scene,
    sensor_document,
)
from validation.l1.alignment import ShiftFinder
from validation.l1.cases import LIFT_M, Case, orientation_scene
from validation.l1.geometry import View
from validation.l1.orientation import match_orientation

from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.io import read_zarr
from orss.services.atmosphere import resolve_atmosphere
from orss.services.products import label_legend
from orss.services.projects import create_project
from orss.services.run import load_run, renderer, run_file

H_J_S, C_M_S, K_J_K = 6.62607015e-34, 2.99792458e8, 1.380649e-23
SIGMA = 5.670374419e-8


def layers(output: Path) -> dict[str, np.ndarray]:
    product = read_zarr(output / "product.zarr")
    return {
        name: np.asarray(product[name].read_block(slice(None), slice(None)))
        for name in product.names
    }


def labels_of(output: Path) -> dict[str, Any]:
    provenance = read_zarr(output / "product.zarr").provenance
    assert provenance is not None
    return dict(provenance.to_dict()["extra"]["labels"])


# --------------------------------------------------------------------------- orientation


def rotated(case: Case, turn_deg: float) -> dict[str, Any]:
    """The scene turned counter-clockwise by ``turn_deg``, which is how a sensor turned
    clockwise by the same angle sees the original (the run documents have no heading)."""
    scene = case.scene.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    scene["kind"], scene["schema_version"] = "scene", 0
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    for item in scene["objects"].values():
        x, y, z = item["transform"]["translation_m"]
        item["transform"]["translation_m"] = [c * x - s * y, s * x + c * y, z]
        item["transform"]["rotation_deg"] = [0.0, 0.0, turn_deg]
    scene["sun"]["solar_azimuth_deg"] = (scene["sun"]["solar_azimuth_deg"] - turn_deg) % 360
    return scene


def test_orientation_of_every_written_file(write_run: RunWriter, tmp_path: Path) -> None:
    """Acceptance: the asymmetric L1 scene, a turned sensor, 20 degrees off nadir; cube,
    picture and labels as written all match the oracle's orientation."""
    case = orientation_scene()
    heading = case.view.heading_deg
    view = View(32, 32, 0.5, view_zenith_deg=20, view_azimuth_deg=100, heading_deg=heading)
    expected = case.with_view(view).oracle()
    sensor = sensor_document(view_zenith_deg=20, view_azimuth_deg=100 - heading, detector=DETECTOR)
    run = write_run(rotated(case, heading), sensor, outputs=EVERYTHING)
    out = tmp_path / "out"
    run_file(run, out)

    written = layers(out)
    cube = match_orientation(written["radiance"].astype(float), expected.k_dir_per_sr)
    assert cube.orientation == "correct"
    assert cube.margin > 0.1
    picture = np.asarray(Image.open(out / "quicklook.png"), dtype=float)
    # Bands shown: nearest 640 and 550 nm are both 550, and 450; the picture has gamma 2.2.
    shown = np.clip(expected.k_dir_per_sr[:, :, [1, 1, 0]], 0, None) ** (1 / 2.2)
    assert match_orientation(picture, shown).orientation == "correct"

    names = labels_of(out)["abundance"]
    truth = np.stack([expected.abundance[name] for name in names if name in expected.abundance], -1)
    ours = written["abundance"][:, :, [i for i, n in enumerate(names) if n in expected.abundance]]
    labels = match_orientation(ours.astype(float), truth)
    assert labels.orientation == "correct"
    assert labels.correlation > 0.98
    assert_every_layer_in_place(case, expected, written, labels_of(out))


def assert_every_layer_in_place(
    case: Case, expected: Any, written: dict[str, np.ndarray], names: dict[str, Any]
) -> None:
    """Each layer on the pixels the oracle says are wholly one material; the scene has no
    symmetry, so a flipped or turned layer fails. A new layer must be added here."""
    scene = case.scene
    for name in ("toa_reflectance", "dn"):
        found = match_orientation(written[name].astype(float), expected.k_dir_per_sr)
        assert found.orientation == "correct", name
    assert not written["saturated"].any()
    pure = {n: share > 0.999 for n, share in expected.abundance.items()}
    assert sum(int(p.sum()) for p in pure.values()) > 500
    for material, pixels in pure.items():
        assert pixels.sum() >= 3, material
        objects = {k: o for k, o in scene.objects.items() if o.material == material}
        classes = {o.semantic_class for o in objects.values()} or {scene.ground.semantic_class}
        owners = {str(o.instance_id) for o in objects.values()} or {"0"}
        ids = written["material_id"][pixels]
        assert {names["material_id"][str(i)] for i in ids} == {material}
        assert {str(i) for i in written["instance_mask"][pixels]} <= owners
        assert {names["class_mask"][str(i)] for i in written["class_mask"][pixels]} <= classes
        table = scene.materials[material].reflectance  # type: ignore[union-attr]
        albedo = (
            np.interp([c for c, _ in BANDS], table.wavelength_nm, table.values)
            if hasattr(table, "values")
            else np.full(3, table.value)
        )
        seen = written["surface_reflectance"][pixels]
        # a band averages a sloping spectrum; materials differ by far more
        assert seen == pytest.approx(np.broadcast_to(albedo, seen.shape), abs=0.03)
        height = written["height"][pixels]
        if material == "ground":
            assert np.all(height == 0.0)
        elif material == "black":
            assert np.all((height > 0.0) & (height <= 4.0 + 1e-5))
        else:
            assert height == pytest.approx(LIFT_M, abs=1e-4)
    # the post's shadow: ground the sun does not reach is what the oracle shows dark
    direct = expected.k_dir_per_sr[:, :, 0]
    dark = pure["ground"] & (direct < 0.01 * direct.max())
    lit = pure["ground"] & (direct > 0.99 * np.median(direct[pure["ground"]]))
    assert dark.sum() >= 4
    assert written["shadow_fraction"][dark].min() > 0.9
    assert written["shadow_fraction"][lit].max() < 0.1
    # Without a sky, open flat ground has no sampling noise: it is confined to pixels that an
    # edge crosses, which places the noise layers.
    mixed = np.stack(list(expected.abundance.values())).max(axis=0) < 0.999
    for name in ("radiance_noise_560nm", "radiance_noise_840nm"):
        noisy = np.nan_to_num(written[name]) > 0
        assert noisy.sum() > 40, name
        assert mixed[noisy].mean() > 0.7, name
    assert set(written) == {
        "radiance_noise_560nm",
        "radiance_noise_840nm",
        "radiance",
        "dn",
        "saturated",
        "toa_reflectance",
        "surface_reflectance",
        "instance_mask",
        "class_mask",
        "material_id",
        "abundance",
        "shadow_fraction",
        "height",
    }


# --------------------------------------------------------------------------- closed form


def planck_sun(wavelength_nm: np.ndarray) -> np.ndarray:
    """``TSI pi B(lambda, 5772 K) / (sigma T^4)``, W m^-2 nm^-1: the documented synthetic sun."""
    w = wavelength_nm * 1e-9
    b = 2 * H_J_S * C_M_S**2 / w**5 / np.expm1(H_J_S * C_M_S / (w * K_J_K * 5772.0))
    return np.asarray(1361.0 * math.pi * b / (SIGMA * 5772.0**4) * 1e-9)


DETECTOR = {
    "quantum_efficiency": 0.7,
    "integration_time_s": 1e-5,
    "full_well_electrons": 100_000,
    "read_noise_electrons": 10,
    "dark_current_electrons_per_s": 0,
    "bit_depth": 16,
    "gain_electrons_per_dn": 2.0,
    "bias_dn": 100,
}


def electrons(
    radiance: Any, centre_nm: float, fwhm_nm: float, altitude_m: float = 500.0
) -> tuple[float, float]:
    """Band-mean radiance and signal electrons of a spectrum, by the radiometric equation."""
    w = np.linspace(centre_nm - 1.5 * fwhm_nm, centre_nm + 1.5 * fwhm_nm, 4001)
    response = np.exp(-math.log(2) * (2 * (w - centre_nm) / fwhm_nm) ** 2)
    spectrum = radiance(w)
    mean = np.trapezoid(response * spectrum, w) / np.trapezoid(response, w)
    photons = np.trapezoid(response * spectrum * w * 1e-9 / (H_J_S * C_M_S), w)
    solid_angle = (0.5 / altitude_m) ** 2
    throughput = 1e-5 * 0.7 * 0.9 * math.pi * 0.0125**2 * solid_angle
    return float(mean), float(photons * throughput)


def assert_plate(
    out: Path, radiance: Any, radiance_se_rel: float, altitude_m: float = 500.0
) -> None:
    written = layers(out)
    pixels = written["radiance"].shape[0] * written["radiance"].shape[1]
    for band, (centre, fwhm) in enumerate(BANDS):
        mean, signal = electrons(radiance, centre, fwhm, altitude_m)
        ours = written["radiance"][:, :, band]
        # 1e-3: the run's 1 nm grid against a 4001-point integral, and float32 storage.
        assert ours.mean() == pytest.approx(mean, rel=1e-3 + 5 * radiance_se_rel, abs=0)
        dn = written["dn"][:, :, band].astype(float)
        noise = math.sqrt(signal + 10.0**2) / 2.0
        expected = signal / 2.0 + 100
        standard_error = math.hypot(noise / math.sqrt(pixels), radiance_se_rel * signal / 2.0)
        # z < 5 on the mean DN, plus 0.1 % of the signal for the quadrature as above.
        assert abs(dn.mean() - expected) < 5 * standard_error + 1e-3 * signal / 2.0
        assert dn.std() == pytest.approx(noise, rel=0.2, abs=0)


def test_plate_without_atmosphere_to_digital_numbers(write_run: RunWriter, tmp_path: Path) -> None:
    """Acceptance: ``L = rho E cos(zenith) / pi`` through the chain to the instrument's DN."""
    run = write_run(
        plate_scene(0.3), sensor_document(detector=DETECTOR), outputs=["radiance", "dn"]
    )
    out = tmp_path / "out"
    run_file(run, out)
    cos_sun = math.cos(math.radians(40.0))
    assert_plate(out, lambda w: 0.3 * planck_sun(w) * cos_sun / math.pi, 0.0)


def test_plate_under_the_atmosphere_to_digital_numbers(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Acceptance: ``L = L_path + (T + t_d) rho E_g / (pi (1 - s rho))`` through the chain,
    with multiple scattering and an airborne sensor."""
    run = write_run(
        plate_scene(0.3),
        sensor_document(altitude_m=3000.0, gsd_m=0.5, detector=DETECTOR),
        atmosphere="midlatitude_summer_clear",
        outputs=["radiance", "dn"],
        samples_per_pixel=32,
    )
    out = tmp_path / "out"
    run_file(run, out)
    bundle, _ = load_run(run)
    grid = SpectralGrid(np.array(bundle.spectral_grid.wavelengths_nm()))
    tables = resolve_atmosphere(
        bundle.atmosphere,
        acquisition=bundle.acquisition,
        solar_1au=synthetic_solar_irradiance(),
        grid=grid,
    ).compute_tables()
    factors = np.array([b.horizontal_irradiance_factor for b in tables.sky_bases])
    ground = (
        tables.direct_irradiance_normal_w_m2_nm * math.cos(math.radians(40.0))
        + factors @ tables.sky_radiance_coeff_w_m2_sr_nm
    )
    exact = tables.path_radiance_w_m2_sr_nm + (
        tables.transmittance_up + tables.transmittance_up_diffuse
    ) * 0.3 * ground / (math.pi * (1 - tables.spherical_albedo * 0.3))

    def radiance(w: np.ndarray) -> np.ndarray:
        return np.asarray(np.interp(w, grid.wavelength_nm, exact))

    # Only the anisotropic sky shapes are sampled: 32 000 directions, sky below half the light.
    assert_plate(out, radiance, 0.002, 3000.0)
    assert tables.geometry.sensor_altitude_m == 3000.0


# --------------------------------------------------------------------------- alignment


def test_labels_align_with_radiance(write_run: RunWriter, tmp_path: Path) -> None:
    """Acceptance: on flat shadow-free panels the labels and the radiance are displaced from
    the exact geometry by less than a tenth of a pixel."""
    case = orientation_scene()
    scene = rotated(case, 0.0)
    del scene["objects"]["post"]
    flat = Case(
        "panels",
        type(case.scene).model_validate(scene),
        View(32, 32, 0.5),
        case.solver,
    )
    run = write_run(
        scene, sensor_document(), outputs=["radiance", "abundance"], samples_per_pixel=64
    )
    out = tmp_path / "out"
    run_file(run, out)
    written = layers(out)
    names = labels_of(out)["abundance"]
    finder = ShiftFinder(flat)
    abundance = {
        name: written["abundance"][:, :, i].astype(float)
        for i, name in enumerate(names)
        if name != "black"
    }
    wanted = set(flat.oracle().abundance)
    abundance = {name: abundance.get(name, np.zeros((32, 32))) for name in wanted}
    assert finder.of_abundance(abundance).aligned(0.1)
    cos_sun = math.cos(math.radians(40.0))
    scale = np.array(
        [electrons(lambda w: planck_sun(w) * cos_sun / math.pi, c, f)[0] for c, f in BANDS]
    )
    k_dir = written["radiance"].astype(float) / scale * cos_sun / math.pi
    assert finder.of_radiance(k_dir).aligned(0.1)


# --------------------------------------------------------------------------- determinism


def busy_scene() -> dict[str, Any]:
    scene = plate_scene(0.2)
    scene["materials"]["red"] = {"reflectance": 0.6}
    scene["objects"] = {
        f"box{i}": {
            "geometry": {"type": "box", "size_m": [3, 2, 2]},
            "transform": {"translation_m": [-5 + 5 * i, -4 + 4 * i, 1]},
            "material": "red",
            "semantic_class": "thing",
            "instance_id": i + 1,
        }
        for i in range(3)
    }
    return scene


EVERYTHING = [
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "instance_id",
    "class_mask",
    "material_id",
    "abundance",
    "shadow_fraction",
    "height",
]


def test_same_seed_and_any_tile_order_give_identical_files(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance: the same seed gives the same bytes; so does another tile order."""
    monkeypatch.setattr(renderer, "TILE_PX", 16)
    run = write_run(
        busy_scene(),
        atmosphere="midlatitude_summer_clear",
        outputs=EVERYTHING,
        samples_per_pixel=4,
    )
    run_file(run, tmp_path / "a")
    run_file(run, tmp_path / "b")
    bundle, pack = load_run(run)
    from orss.services.run import run_simulation

    run_simulation(
        bundle, run.parent, tmp_path / "c", pack=pack, tile_order=lambda t: list(t)[::-1]
    )
    first = files_of(tmp_path / "a")
    assert first == files_of(tmp_path / "b")
    assert first == files_of(tmp_path / "c")


def test_another_seed_gives_another_image(write_run: RunWriter, tmp_path: Path) -> None:
    for seed in (1, 2):
        run = write_run(busy_scene(), name=f"s{seed}", seed=seed, samples_per_pixel=4)
        run_file(run, tmp_path / f"out{seed}")
    assert not np.array_equal(
        layers(tmp_path / "out1")["radiance"], layers(tmp_path / "out2")["radiance"]
    )


def test_labels_and_truth_of_a_box(write_run: RunWriter, tmp_path: Path) -> None:
    run = write_run(busy_scene(), outputs=EVERYTHING, samples_per_pixel=4)
    run_file(run, tmp_path / "out")
    written = layers(tmp_path / "out")
    names = labels_of(tmp_path / "out")
    assert names["instance_mask"] == {"0": "ground", "1": "box0", "2": "box1", "3": "box2"}
    assert sorted(names["class_mask"].values()) == ["ground", "thing"]
    inside = written["instance_mask"] == 2
    # A 3 x 2 m box at 0.5 m pixels covers 24 pixels exactly.
    assert inside.sum() == 24
    assert written["height"][inside] == pytest.approx(2.0, abs=1e-6)
    assert written["abundance"].sum(axis=-1) == pytest.approx(1.0, abs=1e-6)
    assert written["surface_reflectance"][inside] == pytest.approx(0.6, abs=1e-6)
    assert written["shadow_fraction"].max() == pytest.approx(1.0, abs=0)
    # Apparent reflectance of the sunlit plate without atmosphere is its albedo.
    assert np.median(written["toa_reflectance"]) == pytest.approx(0.2, rel=1e-3, abs=0)


def test_surroundings_are_used_and_recorded(write_run: RunWriter, tmp_path: Path) -> None:
    """Acceptance: the run's background replaces the image mean; provenance says which."""
    kwargs: dict[str, Any] = {"atmosphere": "midlatitude_summer_hazy", "samples_per_pixel": 2}
    plain = write_run(plate_scene(0.05), name="plain", **kwargs)
    bright = write_run(
        plate_scene(0.05),
        name="bright",
        surroundings={"reflectance": 0.6, "name": "snow"},
        **kwargs,
    )
    a = run_file(plain, tmp_path / "a")
    b = run_file(bright, tmp_path / "b")
    assert any("own mean" in text for text in a.warnings)
    assert not any("own mean" in text for text in b.warnings)
    extra = read_zarr(tmp_path / "b" / "product.zarr").provenance.extra  # type: ignore[union-attr]
    assert extra["surroundings"] == "background reflectance: snow"
    # Brighter surroundings add scattered light: more than 5 % at every band over a dark plate.
    ratio = layers(tmp_path / "b")["radiance"] / layers(tmp_path / "a")["radiance"]
    assert ratio.mean(axis=(0, 1)).min() > 1.05


def test_a_viewer_names_the_labels(write_run: RunWriter, tmp_path: Path) -> None:
    """The product viewer's legend (orss.services.products) finds the names of a run's ids."""
    run = write_run(plate_scene(), sensor_document(pixels=16), outputs=["radiance", "material_id"])
    project = tmp_path / "project"
    create_project(project, "Legends")
    run_file(run, project / "outputs" / "one")
    legend = label_legend(project, "one~product.zarr", "material_id")
    assert [c.name for c in legend.classes] == ["grey"]
