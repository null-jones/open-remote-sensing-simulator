"""WP-2.7 P3: the files of one chip, from a hand-made run product."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from PIL import Image

from orss.core import SpectralGrid
from orss.errors import OrssError
from orss.factory.chip import RGB_WHITE, draw_overlay, export_chip
from orss.factory.labels import CLASSES, SURFACES
from orss.instrument import (
    band_set_from_spec,
    detector_parameters_from_spec,
    signal_electrons,
)
from orss.instrument.spec.models import SensorSpec
from orss.io import BandTable, Layer, Product, Provenance, write_zarr
from orss.scene.spec.models import SceneSpec

CENTRES = (475.0, 560.0, 670.0, 720.0, 840.0)
WIDTHS = (30.0, 30.0, 20.0, 10.0, 40.0)
SIZE = 40
SENSOR = SensorSpec.model_validate(
    {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {
            "type": "list",
            "items": [
                {"id": f"b{int(c)}", "center_nm": c, "fwhm_nm": w}
                for c, w in zip(CENTRES, WIDTHS, strict=True)
            ],
        },
        "camera": {
            "type": "framing",
            "focal_length_mm": 4.5,
            "pixel_pitch_um": 3.75,
            "columns": SIZE,
            "rows": SIZE,
        },
        "platform": {"altitude_m": 120.0},
        "detector": {
            "quantum_efficiency": 0.6,
            "integration_time_s": 0.0005,
            "full_well_electrons": 20000,
            "read_noise_electrons": 5,
            "bit_depth": 12,
        },
        "optics": {"aperture_diameter_mm": 2.0, "transmission": 0.85},
    }
)
SCENE = SceneSpec.model_validate(
    {
        "kind": "scene",
        "schema_version": 0,
        "materials": {"m": {"reflectance": {"type": "constant", "value": 0.2}}},
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "m", "semantic_class": "ground"},
        "objects": {
            "car": {
                "semantic_class": "vehicle",
                "instance_id": 1,
                "material": "m",
                "geometry": {"type": "plane", "size_m": [1.0, 1.0]},
                "transform": {"translation_m": [0.0, 0.0, 0.001]},
            }
        },
    }
)
RADIANCE = 0.02  # W m-2 sr-1 nm-1, in every band
FACTOR = 5.0  # apparent reflectance per radiance


def _run(folder: Path, **replaced: Any) -> Path:
    """A run output whose camera is 40 x 40 pixels of 0.1 m, looking straight down."""
    grid = SpectralGrid.regular(350.0, 1000.0, 1.0)
    params = detector_parameters_from_spec(SENSOR)
    assert params.gain_electrons_per_dn is not None
    assert params.bias_dn is not None
    flat = np.full((1, grid.size), RADIANCE)
    electrons = signal_electrons(flat, grid, band_set_from_spec(SENSOR, grid), params)
    dn = np.rint(electrons / params.gain_electrons_per_dn + params.bias_dn).astype(np.uint16)
    shape = (SIZE, SIZE, len(CENTRES))
    instance = np.zeros((SIZE, SIZE), np.int32)
    instance[15:25, 15:25] = 1  # the car: 1 m at 0.1 m pixels, in the middle
    classes = np.where(instance == 1, 1, 0).astype(np.int16)
    shadow = np.zeros((SIZE, SIZE), np.float32)
    shadow[:, :10] = 1.0
    abundance = np.zeros((SIZE, SIZE, 2), np.float32)
    abundance[:20, :, 0] = 1.0
    abundance[20:, :, 1] = 1.0
    bands = BandTable(CENTRES, WIDTHS, ("blue", "green", "red", "red_edge", "nir"))

    def cube(value: float) -> np.ndarray:
        return np.full(shape, value, np.float32)

    arrays: dict[str, tuple[np.ndarray, str, str, BandTable | None]] = {
        "radiance": (cube(RADIANCE), "radiance", "W m-2 sr-1 nm-1", bands),
        "dn": (np.broadcast_to(dn[0], shape).copy(), "digital_number", "DN", bands),
        "saturated": (np.zeros(shape, bool), "mask", "1", bands),
        "toa_reflectance": (cube(RADIANCE * FACTOR), "reflectance", "1", bands),
        "surface_reflectance": (cube(0.2), "reflectance", "1", bands),
        "abundance": (abundance, "truth", "1", None),
        "shadow_fraction": (shadow, "truth", "1", None),
        "instance_mask": (instance, "mask", "1", None),
        "class_mask": (classes, "mask", "1", None),
        "radiance_noise_560nm": (np.full((SIZE, SIZE), 0.004, np.float32), "truth", "1", None),
    }
    extra = {
        "camera": {"rows": SIZE, "columns": SIZE, "nadir_gsd_m": 0.1},
        "acquisition": {
            "sensor_altitude_m": 120.0,
            "view_zenith_deg": 0.0,
            "view_azimuth_deg": 0.0,
            "scene_centre_offset_m": [0.0, 0.0],
        },
        "labels": {
            "class_mask": {"0": "ground", "1": "vehicle"},
            "abundance": ["illustrative_asphalt", "grass_dry"],
        },
    }
    for name, value in replaced.items():
        if value is None:
            arrays.pop(name)
        else:
            extra["labels"][name] = value
    product = Product(
        tuple(
            Layer(name, data, kind, unit, table)
            for name, (data, kind, unit, table) in arrays.items()
        ),
        Provenance(
            renderer_name="hand",
            renderer_version="1",
            input_documents_hash="sha256:" + "0" * 64,
            seed=1,
            extra=extra,
        ),
    )
    folder.mkdir(parents=True)
    write_zarr(product, folder, "product.zarr")
    return folder


@pytest.fixture(scope="module")
def chip(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("chip")
    run = _run(folder / "run")
    found = export_chip(run, SCENE, SENSOR, folder, folder / "out", "00007", {"split": "val"})
    return folder / "out", found


def test_wp27_p3_a_chip_holds_these_files(chip: tuple[Path, dict[str, Any]]) -> None:
    out, _ = chip
    assert sorted(p.name for p in out.iterdir()) == [
        "abundance.npy",
        "annotations.json",
        "chip.json",
        "image.tif",
        "mask_class.png",
        "mask_instance.png",
        "mask_surface.png",
        "radiance.tif",
        "rgb.png",
        "shadow.tif",
        "surface_reflectance.tif",
    ]


def test_wp27_p3_the_image_is_the_calibrated_dn_as_reflectance(
    chip: tuple[Path, dict[str, Any]],
) -> None:
    out, facts = chip
    image = tifffile.imread(out / "image.tif")
    assert image.shape == (SIZE, SIZE, 5)
    assert image.dtype == np.float32
    step = np.array(facts["calibration"]["radiance_w_m2_sr_nm_per_dn"]) * FACTOR
    # within half a DN of the radiance times the factor (and the 1 nm grid's 0.1 %)
    assert np.all(np.abs(image - RADIANCE * FACTOR) <= 0.5 * step + 1e-3 * RADIANCE * FACTOR)
    assert facts["calibration"]["reflectance_per_radiance"] == pytest.approx([FACTOR] * 5)
    assert tifffile.imread(out / "radiance.tif") == pytest.approx(RADIANCE)
    rgb = np.asarray(Image.open(out / "rgb.png"))
    assert rgb.shape == (SIZE, SIZE, 3)
    expected = 255 * (RADIANCE * FACTOR / RGB_WHITE) ** (1 / 2.2)
    assert rgb.astype(float) == pytest.approx(expected, abs=2)


def test_wp27_p3_masks_use_the_fixed_ids(chip: tuple[Path, dict[str, Any]]) -> None:
    out, facts = chip
    classes = np.asarray(Image.open(out / "mask_class.png"))
    assert classes[20, 20] == CLASSES.index("vehicle")
    assert classes[0, 0] == CLASSES.index("ground")
    surface = np.asarray(Image.open(out / "mask_surface.png"))
    assert surface[0, 0] == SURFACES.index("asphalt")
    assert surface[39, 0] == SURFACES.index("grass")
    assert np.asarray(Image.open(out / "mask_instance.png"))[20, 20] == 1
    abundance = np.load(out / "abundance.npy")
    assert abundance.shape == (SIZE, SIZE, len(SURFACES))
    assert facts["classes"] == list(CLASSES)
    assert facts["no_label"] == 255


def test_wp27_p3_annotations_are_coco_boxes_and_masks(
    chip: tuple[Path, dict[str, Any]],
) -> None:
    out, facts = chip
    (car,) = json.loads((out / "annotations.json").read_text())
    assert car["bbox"] == [15, 15, 10, 10]
    assert car["area"] == 100
    assert (car["iscrowd"], car["truncated"], car["name"]) == (0, False, "car")
    assert sum(car["segmentation"]["counts"]) == SIZE * SIZE
    assert facts["vehicles"] == 1
    assert facts["split"] == "val"
    assert facts["id"] == "00007"
    assert json.loads((out / "chip.json").read_text()) == json.loads(json.dumps(facts))


def test_wp27_p3_noise_is_recorded_for_sunlit_and_shadow(
    chip: tuple[Path, dict[str, Any]],
) -> None:
    _, facts = chip
    sunlit, shadowed = facts["noise"]["sunlit"], facts["noise"]["shadowed"]
    assert (sunlit["pixels"], shadowed["pixels"]) == (30 * SIZE, 10 * SIZE)
    green = sunlit["bands"]["560"]
    electrons = green["electrons"]
    # shot, read and quantisation noise of the budget, by hand
    gain = 20000 / 4095
    expected = np.sqrt(electrons + 25 + gain**2 / 12) / electrons
    assert green["sensor"] == pytest.approx(expected, rel=1e-3, abs=0)
    assert green["render"] == pytest.approx(0.004, rel=1e-3, abs=0)
    assert sunlit["bands"]["840"]["render"] is None


def test_wp27_p3_the_same_run_gives_the_same_bytes(
    chip: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, _ = chip
    run = out.parent / "run"
    again = tmp_path / "again"
    export_chip(run, SCENE, SENSOR, tmp_path, again, "00007", {"split": "val"})
    for path in sorted(out.iterdir()):
        assert (again / path.name).read_bytes() == path.read_bytes(), path.name


def test_wp27_p3_the_overlay_draws_boxes(chip: tuple[Path, dict[str, Any]]) -> None:
    out, _ = chip
    vehicles = json.loads((out / "annotations.json").read_text())
    rgb = np.asarray(Image.open(out / "rgb.png"))
    picture = draw_overlay(rgb, vehicles, np.asarray(Image.open(out / "mask_instance.png")))
    assert picture.size == (3 * SIZE, 3 * SIZE)
    assert picture.getpixel((45, 45)) == (255, 220, 0)


def test_wp27_p3_a_run_without_a_needed_layer_is_refused(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", dn=None)
    with pytest.raises(OrssError, match="lacks the layers dn"):
        export_chip(run, SCENE, SENSOR, tmp_path, tmp_path / "out", "0")
    assert not (tmp_path / "out").exists()
