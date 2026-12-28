"""WP-2.7 P3: the files of one chip, from a hand-made run product.

The camera is tilted, turned and off centre, the values differ from band to band and pixel to
pixel, and the car's mask is found by casting a ray through each pixel to the ground, not by
the projection that the code under test uses.
"""

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from numpy.typing import NDArray
from PIL import Image

from orss.core import SpectralGrid
from orss.errors import OrssError
from orss.factory import chip as chip_module
from orss.factory.checks import chip_noise
from orss.factory.chip import RGB_WHITE, draw_overlay, export_chip
from orss.factory.labels import CLASSES, SURFACES
from orss.factory.noise import MEDIAN_OF_TRUE, REGIONS
from orss.instrument import (
    band_set_from_spec,
    detector_parameters_from_spec,
    signal_electrons,
)
from orss.instrument.spec.models import SensorSpec
from orss.io import BandTable, Layer, Product, Provenance, write_zarr
from orss.scene.recipes import car_park, lawn
from orss.scene.spec.models import SceneSpec
from orss.services.geometry.camera import Camera

CENTRES = (475.0, 560.0, 670.0, 720.0, 840.0)
WIDTHS = (30.0, 30.0, 20.0, 10.0, 40.0)
NAMES = ("blue", "green", "red", "red_edge", "nir")
ROWS = COLUMNS = 40
ALTITUDE_M, GSD_M = 120.0, 0.1
VIEW = {"view_zenith_deg": 18.0, "view_azimuth_deg": 70.0, "image_top_azimuth_deg": 40.0}
TARGET_M = (1.0, -0.5)
CAMERA = Camera(
    ROWS,
    COLUMNS,
    GSD_M,
    ALTITUDE_M,
    VIEW["view_zenith_deg"],
    VIEW["view_azimuth_deg"],
    TARGET_M,
    VIEW["image_top_azimuth_deg"],
)
CAR_SIZE_M, CAR_SCALE, CAR_YAW_DEG = (1.0, 0.8), (1.5, 1.0, 1.0), 35.0


def _car_centre() -> tuple[float, float]:
    """A ground point near the image's right edge, so that the edge cuts the car."""
    found = CAMERA.ground(COLUMNS - 3.0, ROWS / 2 + 4.0)
    assert found is not None
    return found


CAR_AT_M = _car_centre()
SENSOR = SensorSpec.model_validate(
    {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {
            "type": "list",
            "items": [
                {"id": f"b{int(c)}", "name": n, "center_nm": c, "fwhm_nm": w}
                for c, w, n in zip(CENTRES, WIDTHS, NAMES, strict=True)
            ],
        },
        "camera": {
            "type": "framing",
            "focal_length_mm": ALTITUDE_M * 3.75e-3 / GSD_M,
            "pixel_pitch_um": 3.75,
            "columns": COLUMNS,
            "rows": ROWS,
        },
        "platform": {"altitude_m": ALTITUDE_M},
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


def _scene(ground_class: str = "ground", **car: Any) -> SceneSpec:
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "materials": {"m": {"reflectance": {"type": "constant", "value": 0.2}}},
            "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
            "ground": {"material": "m", "semantic_class": ground_class},
            "objects": {
                "car": {
                    "semantic_class": "vehicle",
                    "instance_id": 1,
                    "material": "m",
                    "geometry": {"type": "plane", "size_m": list(CAR_SIZE_M)},
                    "transform": {
                        "translation_m": [*CAR_AT_M, 0.001],
                        "rotation_deg": [0.0, 0.0, CAR_YAW_DEG],
                        "scale": list(CAR_SCALE),
                    },
                    **car,
                }
            },
        }
    )


SCENE = _scene()


def _car_hit(u: float, v: float) -> bool:
    """Whether the ray through image point ``(u, v)`` reaches the ground on the car."""
    point = CAMERA.ground(u, v)
    assert point is not None
    yaw = math.radians(CAR_YAW_DEG)
    east, north = point[0] - CAR_AT_M[0], point[1] - CAR_AT_M[1]
    along = east * math.cos(yaw) + north * math.sin(yaw)
    across = -east * math.sin(yaw) + north * math.cos(yaw)
    return (
        abs(along) <= CAR_SIZE_M[0] * CAR_SCALE[0] / 2
        and abs(across) <= CAR_SIZE_M[1] * CAR_SCALE[1] / 2
    )


MASK = np.array([[_car_hit(c + 0.5, r + 0.5) for c in range(COLUMNS)] for r in range(ROWS)])


def _inside_fraction() -> float:
    """The share of the whole car that the image holds, by rays at a quarter pixel."""
    steps = np.arange(-20.125, 60.0, 0.25)
    near = [(u, v) for u in steps[steps > 25] for v in steps if 0 < v < 45]
    hits = [(u, v) for u, v in near if _car_hit(u, v)]
    return sum(0 < u < COLUMNS and 0 < v < ROWS for u, v in hits) / len(hits)


ROW, COL = np.mgrid[0:ROWS, 0:COLUMNS]
RADIANCE = np.stack(  # W m-2 sr-1 nm-1
    [0.01 * (b + 1) + 1e-5 * ROW + 2e-5 * COL for b in range(5)], axis=2
)
FACTOR = np.array([5.0, 4.0, 3.0, 2.5, 2.0])  # apparent reflectance per radiance
SURFACE = np.stack([0.05 * (b + 1) + 1e-3 * ROW + 1e-4 * COL for b in range(5)], axis=2)
SHADOW = np.where(COL < 8, 1.0, np.where(COL < 12, 0.5, 0.0)).astype(np.float32)
MATERIALS = ["illustrative_asphalt", "grass_dry", "illustrative_grime"]


def _abundance() -> NDArray[np.float32]:
    out = np.zeros((ROWS, COLUMNS, 3), np.float32)
    out[:20, :, 0] = 1.0  # asphalt above, grass below, a patch of grime in each
    out[20:, :, 1] = 1.0
    out[5:8, 5:8] = (0.0, 0.0, 1.0)
    out[MASK] = (0.0, 0.0, 1.0)  # and grime on the car
    return out


def _electrons_per_radiance() -> NDArray[np.float64]:
    grid = SpectralGrid.regular(350.0, 1000.0, 1.0)
    params = detector_parameters_from_spec(SENSOR)
    flat = np.ones((1, grid.size))
    return np.asarray(signal_electrons(flat, grid, band_set_from_spec(SENSOR, grid), params))[0]


def _digital_numbers() -> NDArray[np.uint16]:
    params = detector_parameters_from_spec(SENSOR)
    assert params.gain_electrons_per_dn is not None
    assert params.bias_dn is not None
    electrons = RADIANCE * _electrons_per_radiance()
    return np.rint(electrons / params.gain_electrons_per_dn + params.bias_dn).astype(np.uint16)


def _run(
    folder: Path,
    *,
    drop: str | None = None,
    ground_class: str = "ground",
    instance_value: int = 1,
    labels: Mapping[str, Any] | None = None,
    other_class: int = 0,
) -> Path:
    """A run output of 40 x 40 pixels; ``other_class`` of the car's pixels are classed as
    ground."""
    instance = np.where(MASK, instance_value, 0).astype(np.int32)
    classes = np.where(MASK, 1, 0).astype(np.int16)
    classes.ravel()[np.flatnonzero(MASK)[:other_class]] = 0
    saturated = np.zeros((ROWS, COLUMNS, 5), bool)
    saturated[0, :4, 0] = True
    saturated[1, :4, 1] = True
    bands = BandTable(CENTRES, WIDTHS, NAMES)
    arrays: dict[str, tuple[NDArray[Any], str, str, BandTable | None]] = {
        "radiance": (RADIANCE.astype(np.float32), "radiance", "W m-2 sr-1 nm-1", bands),
        "dn": (_digital_numbers(), "digital_number", "DN", bands),
        "saturated": (saturated, "mask", "1", bands),
        "toa_reflectance": ((RADIANCE * FACTOR).astype(np.float32), "reflectance", "1", bands),
        "surface_reflectance": (SURFACE.astype(np.float32), "reflectance", "1", bands),
        "abundance": (_abundance(), "truth", "1", None),
        "shadow_fraction": (SHADOW, "truth", "1", None),
        "instance_mask": (instance, "mask", "1", None),
        "class_mask": (classes, "mask", "1", None),
        "radiance_noise_560nm": (
            np.full((ROWS, COLUMNS), 0.004, np.float32),
            "truth",
            "1",
            None,
        ),
    }
    if drop:
        del arrays[drop]
    extra = {
        "camera": {"rows": ROWS, "columns": COLUMNS, "nadir_gsd_m": GSD_M},
        "acquisition": {
            "sensor_altitude_m": ALTITUDE_M,
            "scene_centre_offset_m": list(TARGET_M),
            **VIEW,
        },
        "labels": {
            "class_mask": {"0": ground_class, "1": "vehicle"},
            "instance_mask": {"0": "ground", "1": "car"},
            "abundance": MATERIALS,
            **(labels or {}),
        },
        "versions": {"orss": "test"},
        "material_pack_sha256": ["ab" * 32],
        "samples_per_pixel": 64,
        "assets": [],
    }
    product = Product(
        tuple(
            Layer(name, data, kind, unit, table)
            for name, (data, kind, unit, table) in arrays.items()
        ),
        Provenance(
            renderer_name="hand",
            renderer_version="1",
            input_documents_hash="sha256:" + "0" * 64,
            seed=2**60,
            extra=extra,
        ),
    )
    folder.mkdir(parents=True)
    write_zarr(product, folder, "product.zarr")
    (folder / "ATTRIBUTION.md").write_text("# Attribution\n\nA hand-made run.\n")
    return folder


@pytest.fixture(scope="module")
def chip(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("chip")
    run = _run(folder / "run")
    found = export_chip(
        run,
        SCENE,
        SENSOR,
        folder,
        folder / "out",
        "00007",
        {"split": "val", "rows": "not the facts' to say"},
        image_id=7,
        input_hash="sha256:" + "0" * 64,
    )
    return folder / "out", found


def test_wp27_p3_a_chip_holds_these_files(chip: tuple[Path, dict[str, Any]]) -> None:
    out, _ = chip
    assert sorted(p.name for p in out.iterdir()) == [
        "ATTRIBUTION.md",
        "abundance.npy",
        "annotations.json",
        "attributions.json",
        "chip.json",
        "image.tif",
        "instances.csv",
        "mask_class.png",
        "mask_instance.png",
        "mask_surface.png",
        "radiance.tif",
        "rgb.png",
        "shadow.tif",
        "surface_reflectance.tif",
    ]
    assert (out / "ATTRIBUTION.md").read_text().endswith("A hand-made run.\n")
    assert not list(out.parent.glob(".out.*"))


def test_wp27_p3_the_image_is_the_calibrated_dn_as_reflectance(
    chip: tuple[Path, dict[str, Any]],
) -> None:
    out, facts = chip
    image = tifffile.imread(out / "image.tif")
    assert image.shape == (ROWS, COLUMNS, 5)
    assert image.dtype == np.float32
    step = np.array(facts["calibration"]["radiance_w_m2_sr_nm_per_dn"]) * FACTOR
    # within half a DN of the radiance times the factor (and the 1 nm grid's 0.1 %)
    truth = RADIANCE * FACTOR
    assert np.all(np.abs(image - truth) <= 0.5 * step + 1e-3 * truth)
    assert facts["calibration"]["reflectance_per_radiance"] == pytest.approx(FACTOR.tolist())
    assert tifffile.imread(out / "radiance.tif") == pytest.approx(RADIANCE, rel=1e-6, abs=0)
    assert tifffile.imread(out / "surface_reflectance.tif") == pytest.approx(
        SURFACE, rel=1e-6, abs=0
    )
    assert np.array_equal(tifffile.imread(out / "shadow.tif"), SHADOW)
    rgb = np.asarray(Image.open(out / "rgb.png")).astype(float)
    # red, green and blue are bands 670, 560 and 475; one count of rounding
    expected = 255 * np.clip(image[:, :, [2, 1, 0]] / RGB_WHITE, 0, 1) ** (1 / 2.2)
    assert rgb == pytest.approx(expected, abs=1)
    assert np.abs(expected[:, :, 0] - expected[:, :, 2]).max() > 10


def test_wp27_p3_the_tiffs_say_what_they_hold(chip: tuple[Path, dict[str, Any]]) -> None:
    out, _ = chip
    with tifffile.TiffFile(out / "image.tif") as file:
        said = json.loads(file.pages[0].description)
    assert said == {
        "quantity": "apparent reflectance",
        "unit": "1",
        "bands": list(NAMES),
        "scale": 1,
        "nodata": "NaN",
        "wavelength_nm": list(CENTRES),
    }
    with tifffile.TiffFile(out / "radiance.tif") as file:
        assert json.loads(file.pages[0].description)["unit"] == "W m-2 sr-1 nm-1"


def test_wp27_p3_masks_use_the_fixed_ids(chip: tuple[Path, dict[str, Any]]) -> None:
    out, facts = chip
    classes = np.asarray(Image.open(out / "mask_class.png"))
    assert np.all(classes[MASK] == CLASSES.index("vehicle"))
    surface = np.asarray(Image.open(out / "mask_surface.png"))
    assert surface[0, 0] == SURFACES.index("asphalt")
    assert surface[39, 0] == SURFACES.index("grass")
    # grime is asphalt on the ground and "other" on an object
    assert surface[6, 6] == SURFACES.index("asphalt")
    assert np.all(surface[MASK] == SURFACES.index("other"))
    assert np.array_equal(np.asarray(Image.open(out / "mask_instance.png")) == 1, MASK)
    abundance = np.load(out / "abundance.npy")
    assert abundance.shape == (ROWS, COLUMNS, len(SURFACES))
    assert facts["classes"] == list(CLASSES)
    assert facts["no_label"] == 255


@pytest.mark.parametrize("recipe", [car_park, lawn])
def test_wp27_p3_the_ground_is_classed_by_what_it_shows(tmp_path: Path, recipe: Any) -> None:
    ground_class = recipe()["ground"]["semantic_class"]  # "ground" and "vegetation"
    run = _run(tmp_path / "run", ground_class=ground_class)
    export_chip(run, _scene(ground_class), SENSOR, tmp_path, tmp_path / "out", "0")
    classes = np.asarray(Image.open(tmp_path / "out" / "mask_class.png"))
    grass = (ROW >= 20) & ~MASK
    assert np.all(classes[grass] == CLASSES.index("vegetation"))
    assert np.all(classes[(ROW < 20) & ~MASK] == CLASSES.index("ground"))
    assert np.all(classes[MASK] == CLASSES.index("vehicle"))


def test_wp27_p3_annotations_are_coco_boxes_and_masks(
    chip: tuple[Path, dict[str, Any]],
) -> None:
    out, facts = chip
    coco = json.loads((out / "annotations.json").read_text())
    assert coco["images"] == [{"id": 7, "file_name": "rgb.png", "width": 40, "height": 40}]
    names = ["vehicle", "container", "ship", "crane", "truck"]
    assert coco["categories"] == [{"id": i, "name": n} for i, n in enumerate(names, 1)]
    assert facts["instances"] == 1
    (car,) = coco["annotations"]
    assert (car["id"], car["image_id"], car["category_id"]) == (7 * 65536 + 1, 7, 1)
    assert (car["asset_id"], car["kind"]) == (None, None)  # a plain shape
    rows, columns = np.nonzero(MASK)
    assert car["bbox"] == [
        columns.min(),
        rows.min(),
        np.ptp(columns) + 1,
        np.ptp(rows) + 1,
    ]
    assert car["area"] == MASK.sum()
    inside = _inside_fraction()
    assert 0.3 < inside < 0.9  # the edge cuts it
    assert car["truncated"]
    # filled at a quarter pixel: a few per cent for a car of 150 pixels
    assert car["inside_fraction"] == pytest.approx(inside, abs=0.04)
    assert car["visible_fraction"] == pytest.approx(inside, abs=0.04)
    assert (car["iscrowd"], car["name"]) == (0, "car")
    counts = car["segmentation"]["counts"]
    decoded = np.concatenate([np.full(n, i % 2 == 1) for i, n in enumerate(counts)])
    assert np.array_equal(decoded.reshape(ROWS, COLUMNS, order="F"), MASK)
    assert facts["vehicles"] == 1
    assert (facts["split"], facts["id"], facts["rows"]) == ("val", "00007", 40)
    assert json.loads((out / "chip.json").read_text()) == json.loads(json.dumps(facts))


def test_wp27_p3_a_library_vehicle_keeps_its_model_and_kind(tmp_path: Path) -> None:
    (tmp_path / "assets" / "vehicles" / "saloon_compact.0123456789").mkdir(parents=True)
    path = "assets/vehicles/saloon_compact.0123456789/l1.obj"
    (tmp_path / path).write_text(
        "v -0.5 -0.4 0\nv 0.5 -0.4 0\nv 0.5 0.4 0\nv -0.5 0.4 0\nf 1 2 3 4\n"
    )
    run = _run(tmp_path / "run")
    scene = _scene(geometry={"type": "mesh", "path": path})
    export_chip(run, scene, SENSOR, tmp_path, tmp_path / "out", "0")
    (car,) = json.loads((tmp_path / "out" / "annotations.json").read_text())["annotations"]
    assert (car["asset_id"], car["kind"]) == ("saloon_compact", "saloon")


def test_wp27_p3_the_run_and_the_pixels_are_recorded(chip: tuple[Path, dict[str, Any]]) -> None:
    out, facts = chip
    assert facts["run"] == {
        "input_documents_hash": "sha256:" + "0" * 64,
        "renderer": "hand 1",
        "seed": str(2**60),
        "versions": {"orss": "test"},
        "material_pack_sha256": ["ab" * 32],
        "samples_per_pixel": 64,
        "assets": [],
        "gap_fills": [],
        "core": None,  # a hand-made run names none
        "loop": None,
    }
    assert facts["view_and_sun_verified"] is True
    assert facts["vehicle_pixels_of_another_class"] == 0
    shares = facts["material_share"]
    assert list(shares) == MATERIALS
    assert shares["grass_dry"] == pytest.approx(float(_abundance()[:, :, 1].mean()), abs=1e-6)
    credits = json.loads((out / "attributions.json").read_text())
    assert credits == {"assets": [], "spectra": [], "collections": []}
    assert facts["band_names"] == list(NAMES)
    image = tifffile.imread(out / "image.tif")
    digest = hashlib.sha256(b"<f4(40, 40, 5)" + image.tobytes()).hexdigest()
    assert facts["sha256_of_values"]["image"] == digest
    assert sorted(facts["sha256_of_values"]) == [
        "abundance",
        "image",
        "mask_class",
        "mask_instance",
        "mask_surface",
        "radiance",
        "rgb",
        "shadow",
        "surface_reflectance",
    ]


def test_wp27_p4_a_vehicle_pixel_of_another_class_is_counted_not_repaired(
    tmp_path: Path,
) -> None:
    """The run says ground where its instance mask says car: the chip keeps both and counts."""
    run = _run(tmp_path / "run", other_class=3)
    facts = export_chip(run, SCENE, SENSOR, tmp_path, tmp_path / "out", "0")
    classes = np.asarray(Image.open(tmp_path / "out" / "mask_class.png"))
    assert facts["vehicle_pixels_of_another_class"] == 3
    assert np.sum((classes != CLASSES.index("vehicle")) & MASK) == 3


def test_wp27_p3_noise_is_recorded_for_sunlit_and_shadow(
    chip: tuple[Path, dict[str, Any]],
) -> None:
    _, facts = chip
    sunlit, shadowed = facts["noise"]["sunlit_ground"], facts["noise"]["shadowed_ground"]
    ground_sunlit, ground_shadowed = (SHADOW <= 0.05) & ~MASK, (SHADOW >= 0.95) & ~MASK
    assert (sunlit["pixels"], shadowed["pixels"]) == (ground_sunlit.sum(), ground_shadowed.sum())
    assert facts["noise"]["vehicles"]["pixels"] == MASK.sum()
    assert facts["noise"]["other_objects"]["pixels"] == 0
    assert facts["noise"]["trees_and_shrubs"]["pixels"] == 0
    green = sunlit["bands"]["560"]
    signal = (RADIANCE * _electrons_per_radiance())[:, :, 1]
    # the 1 nm grid and the rounding to 5 decimals: 0.1 %
    electrons = float(np.median(signal[ground_sunlit]))
    assert green["electrons"] == pytest.approx(electrons, rel=1e-3, abs=0)
    assert shadowed["bands"]["560"]["electrons"] == pytest.approx(
        float(np.median(signal[ground_shadowed])), rel=1e-3, abs=0
    )
    # shot, read and quantisation noise of the budget, by hand
    gain = 20000 / 4095
    expected = np.sqrt(electrons + 25 + gain**2 / 12) / electrons
    assert green["sensor"] == pytest.approx(expected, rel=1e-3, abs=0)
    # the layer's median over the median of a standard error from four sets
    assert green["render"] == pytest.approx(0.004 / 0.888, rel=2e-3, abs=0)  # 5 decimals
    # the root mean square of a constant layer is the constant, not divided
    assert green["render_rms"] == pytest.approx(0.004, rel=2e-3, abs=0)
    assert sunlit["bands"]["840"]["render"] is None
    # four pixels saturated in one band and four others in another
    assert facts["saturated_share"] == pytest.approx(8 / 1600)


def test_wp27_p3_the_same_run_gives_the_same_bytes(
    chip: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    out, _ = chip
    export_chip(
        out.parent / "run",
        SCENE,
        SENSOR,
        tmp_path,
        tmp_path / "again",
        "00007",
        {"split": "val"},
        image_id=7,
    )
    again = json.loads((tmp_path / "again" / "chip.json").read_text())
    assert again["view_and_sun_verified"] is False
    for path in sorted(out.iterdir()):
        if path.name != "chip.json":
            assert (tmp_path / "again" / path.name).read_bytes() == path.read_bytes(), path.name


def test_wp27_p3_the_overlay_draws_boxes(chip: tuple[Path, dict[str, Any]]) -> None:
    out, _ = chip
    vehicles = json.loads((out / "annotations.json").read_text())["annotations"]
    rgb = np.asarray(Image.open(out / "rgb.png"))
    picture = draw_overlay(rgb, vehicles, np.asarray(Image.open(out / "mask_instance.png")))
    assert picture.size == (3 * COLUMNS, 3 * ROWS)
    x, y, _, _ = vehicles[0]["bbox"]
    assert picture.getpixel((3 * x, 3 * y)) == (255, 60, 60)  # red: cut by the edge


def test_wp27_p3_a_run_without_a_needed_layer_is_refused(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", drop="dn")
    with pytest.raises(OrssError, match="lacks the layers dn"):
        export_chip(run, SCENE, SENSOR, tmp_path, tmp_path / "out", "0")
    assert not (tmp_path / "out").exists()


def _other_sensor(**camera: Any) -> SensorSpec:
    data = SENSOR.model_dump(mode="json", exclude_defaults=True)
    data["camera"] = {**data["camera"], "type": "framing", **camera}
    return SensorSpec.model_validate(data)


def _fewer_bands() -> SensorSpec:
    data = copy.deepcopy(SENSOR.model_dump(mode="json", exclude_defaults=True))
    data["bands"]["type"] = "list"
    data["bands"]["items"].pop()
    data["camera"]["type"] = "framing"
    return SensorSpec.model_validate(data)


@pytest.mark.parametrize(
    ("scene", "sensor", "input_hash", "says"),
    [
        (_scene(instance_id=2), SENSOR, None, "the object names"),
        (SCENE, _fewer_bands(), None, "the bands"),
        (SCENE, _other_sensor(focal_length_mm=4.0), None, "the image size or ground pixel"),
        (SCENE, _other_sensor(rows=ROWS + 1), None, "the image size or ground pixel"),
        (SCENE, SENSOR, "sha256:" + "1" * 64, "the input hash"),
    ],
)
def test_wp27_p3_documents_of_another_run_are_refused(
    tmp_path: Path, scene: SceneSpec, sensor: SensorSpec, input_hash: str | None, says: str
) -> None:
    run = _run(tmp_path / "run")
    with pytest.raises(OrssError, match=f"does not belong.*{says}"):
        export_chip(run, scene, sensor, tmp_path, tmp_path / "out", "0", input_hash=input_hash)
    assert not (tmp_path / "out").exists()


def test_wp27_p3_an_existing_folder_is_refused_and_left_alone(tmp_path: Path) -> None:
    run = _run(tmp_path / "run")
    (tmp_path / "out").mkdir()
    with pytest.raises(OrssError, match="already exists"):
        export_chip(run, SCENE, SENSOR, tmp_path, tmp_path / "out", "0")
    assert list((tmp_path / "out").iterdir()) == []


def test_wp27_p3_a_failed_write_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(tmp_path / "run")

    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(chip_module, "_json", full)
    with pytest.raises(OSError, match="No space left"):
        export_chip(run, SCENE, SENSOR, tmp_path, tmp_path / "chips" / "out", "0")
    assert list((tmp_path / "chips").iterdir()) == []


def test_wp27_p3_more_instances_than_16_bits_number_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chip_module, "_MAX_INSTANCE", 0)  # no 40 x 40 image shows 65536
    run = _run(tmp_path / "run")
    with pytest.raises(OrssError, match="shows 1 instances"):
        export_chip(run, SCENE, SENSOR, tmp_path, tmp_path / "out", "0")


def test_wp27_p3_the_camera_is_the_run_s(chip: tuple[Path, dict[str, Any]]) -> None:
    extra = chip_module._load(chip[0].parent / "run")[1]
    found = chip_module._camera(extra)
    points = np.array([[0.0, 0.0, 0.0], [2.0, -1.0, 0.5], [-1.0, 1.5, 1.2]])
    assert found.project(points)[0] == pytest.approx(CAMERA.project(points)[0], abs=1e-9)


def test_wp27_the_median_factor_fits_the_renderers_noise_groups() -> None:
    """``render = median(layer) / MEDIAN_OF_TRUE`` holds for this many independent groups."""
    tracer = pytest.importorskip("orss.render.tracer")
    medians_of_chi2 = {3: 2.365974}  # tabulated medians of chi-squared, by degrees of freedom
    freedom = tracer.NOISE_GROUPS - 1
    expected = math.sqrt(medians_of_chi2[freedom] / freedom)
    assert pytest.approx(expected, abs=5e-4) == MEDIAN_OF_TRUE


def test_wp27_vehicles_trees_and_other_objects_have_regions_of_their_own() -> None:
    instance = np.array([[0, 1, 2, 3, 3, 3]])  # ground, a car, a building, a tree
    names = ("ground", "vehicle", "building", "tree", "shrub", "tree")
    classes = np.array([[CLASSES.index(n) for n in names]], np.uint8)
    layer = np.array([[0.001, 0.002, 0.004, 0.01, 0.03, 0.05]], np.float32)
    layers = {
        "shadow_fraction": np.zeros((1, 6), np.float32),
        "instance_mask": instance,
        "radiance_noise_560nm": layer,
    }
    params = detector_parameters_from_spec(SENSOR)
    signal = np.full((1, 6, 1), 1000.0)
    found = chip_module._noise(layers, signal, params, [560.0], [1], classes)
    assert {k: v["pixels"] for k, v in found.items()} == {
        "sunlit_ground": 1,
        "shadowed_ground": 0,
        "vehicles": 1,
        "containers": 0,
        "trees_and_shrubs": 3,
        "other_objects": 1,
    }
    band = found["trees_and_shrubs"]["bands"]["560"]
    assert band["render"] == pytest.approx(0.03 / 0.888, rel=1e-3, abs=0)
    assert band["render_rms"] == pytest.approx(
        math.sqrt((0.01**2 + 0.03**2 + 0.05**2) / 3), rel=1e-3, abs=0
    )


def test_a_held_region_is_judged_by_its_root_mean_square() -> None:
    """The median of the recorded noise reads far too low where few paths carry it, so a region
    that holds a set back is judged by the root mean square; the others by the median."""
    under = {"render": 0.005, "render_rms": 0.009, "sensor": 0.01}
    empty = {"pixels": 0, "bands": {}}
    noise = dict.fromkeys(REGIONS, empty)
    noise["sunlit_ground"] = {"pixels": 500, "bands": {"840": under}}
    noise["trees_and_shrubs"] = {"pixels": 500, "bands": {"840": under}}
    found = chip_noise({"recipe": "car_park", "noise": noise})
    assert found.state == "above"
    assert found.ratios["sunlit_ground"] == (pytest.approx(0.9), "840")
    assert found.ratios["trees_and_shrubs"] == (pytest.approx(0.5), "840")
    (line,) = found.lines
    assert line.startswith("sunlit ground, 840 nm: render 0.0090")


@pytest.mark.parametrize(("kind", "category"), [("container", 2), ("ship", 3), ("truck", 5)])
def test_wp213k_an_object_of_an_instance_class_is_annotated_in_its_category(
    tmp_path: Path, kind: str, category: int
) -> None:
    run = _run(tmp_path / "run")
    scene = _scene(semantic_class=kind)
    facts = export_chip(run, scene, SENSOR, tmp_path, tmp_path / "chip", "00007", image_id=7)
    coco = json.loads((tmp_path / "chip" / "annotations.json").read_text())
    (one,) = coco["annotations"]
    assert (one["category_id"], one["instance_id"]) == (category, 1)
    assert facts["instances"] == 1
    assert facts["vehicles"] == int(kind == "truck")
