"""CR-2: a data set names a sensor document or a shipped preset instead of bands."""

import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import tifffile
import yaml
from PIL import Image
from tests.factory.fake_run import fake_render
from tests.factory.test_draws import dataset
from tests.scene.recipes.fake_library import make_library

from orss.core import SpectralGrid
from orss.errors import OrssError, SpecValidationError
from orss.factory.chip import OPAQUE_GROUND_SHARE
from orss.factory.documents import scene_documents
from orss.factory.draws import draw_scene, fill_warning
from orss.factory.sensor import preset_sensor
from orss.factory.spec import DatasetSpec
from orss.instrument import band_set_from_spec
from orss.instrument.spec.models import SensorSpec
from orss.scene.recipes.assets import AssetLibrary
from orss.services import dataset_jobs
from orss.services.dataset_timing import chip_memory_bytes, estimate_time
from orss.services.datasets import (
    _band_facts,
    _plain,
    build_dataset,
    check_dataset,
    current_build_key,
    dataset_chip,
    finish_dataset,
    load_dataset,
    plan_dataset,
)
from orss.services.run import load_run, plan_run

TERMINALS = {
    "lawn": {"share": 0},
    "terminal": {"share": 1, "surroundings_m": 600},
    "splits": {"train": 4, "val": 0, "test": 0, "test_assets": 0},
    "held_out_assets": [],
}
CAR_PARKS = {
    "lawn": {"share": 0},
    "splits": {"train": 4, "val": 0, "test": 0, "test_assets": 0},
    "held_out_assets": [],
}
HEAD = "kind: dataset\nschema_version: 0\nseed: 3\n"
LINES = (
    "lawn: {share: 0}\nheld_out_assets: []\n"
    "splits: {train: 4, val: 1, test: 1, test_assets: 0}\ncount: 6\n"
)
SWIR = """kind: sensor
schema_version: 0
bands:
  type: list
  items:
    - {id: s1, center_nm: 1610, fwhm_nm: 90}
    - {id: s2, center_nm: 2200, fwhm_nm: 180}
camera: {type: framing, focal_length_mm: 100, pixel_pitch_um: 15, columns: 64, rows: 64}
platform: {altitude_m: 800}
"""


def refused(**fields: Any) -> str:
    with pytest.raises(ValueError) as found:  # noqa: PT011 - the message is checked
        dataset(**fields)
    return str(found.value)


def swir(tmp_path: Path, text: str = SWIR, extra: str = "") -> DatasetSpec:
    (tmp_path / "swir.yaml").write_text(text)
    document = HEAD + "sensor: {document: swir.yaml, chip_px: 64}\n" + extra
    return load_dataset(document, tmp_path)


def test_cr2_a1_a_preset_gives_bands_altitude_and_ground_pixel() -> None:
    spec = dataset(sensor={"preset": "sentinel2a_msi", "chip_px": 96}, **TERMINALS)
    assert spec.band_count() == 13
    assert spec.altitude_m() == 786_000
    assert (spec.gsd_range().min, spec.gsd_range().max) == (10, 10)
    documents = scene_documents(spec, draw_scene(spec, 0))
    sensor = SensorSpec.model_validate(documents.sensor)
    assert sensor.camera.type == "gsd"
    assert (sensor.camera.rows(), sensor.camera.columns()) == (96, 96)
    assert sensor.bands == preset_sensor("sentinel2a_msi").bands
    assert sensor.noise is not None
    assert "dn" in documents.run["outputs"]


def test_cr2_a1_a_sensor_document_is_read_from_the_datasets_folder(tmp_path: Path) -> None:
    spec = swir(tmp_path)
    assert [b.center_nm for b in spec.named_sensor().band_table()] == [1610, 2200]  # type: ignore[union-attr]
    assert spec.gsd_range().min == pytest.approx(0.12, rel=1e-9, abs=0)  # 800 m * 15 um / 100 mm
    with pytest.raises(OrssError, match="has not been read"):
        load_dataset(HEAD + "sensor: {document: swir.yaml}\n").named_sensor()


def test_cr2_a1_a_framing_camera_may_draw_the_ground_pixel_and_keeps_its_f_number() -> None:
    fields = {"sensor": {"preset": "generic_vnir_swir_10nm", "chip_px": 64}, **CAR_PARKS}
    spec = dataset(view={"gsd_m": {"min": 0.5, "max": 0.5}}, **fields)
    made = SensorSpec.model_validate(scene_documents(spec, draw_scene(spec, 0)).sensor)
    assert made.camera.focal_length_mm == pytest.approx(180.0, rel=1e-9, abs=0)  # 3000 m, 30 um
    assert made.optics.aperture_diameter_mm == pytest.approx(90.0, rel=1e-6, abs=0)  # f/2
    assert dataset(**fields).gsd_range().max == 1.0


@pytest.mark.parametrize(
    ("fields", "said"),
    [
        ({"sensor": {"preset": "sentinel9"}}, "sensor presets are"),
        ({"sensor": {"preset": "sentinel2a_msi", "document": "a.yaml"}}, "not both"),
        (
            {"sensor": {"preset": "sentinel2a_msi", "altitude_m": 100}},
            "/altitude_m: must be left out",
        ),
        (
            {"sensor": {"preset": "sentinel2a_msi"}, "view": {"gsd_m": {"min": 1, "max": 1}}},
            "records pixels of 10 m",
        ),
        ({"sensor": {"preset": "sentinel2a_msi"}}, "car parks are at most"),
        (
            {"sensor": {"preset": "landsat8_oli"}, "lawn": {"share": 1}},
            "lawns are at most 45 m",
        ),
    ],
)
def test_cr2_a2_what_cannot_be_drawn_is_refused_with_its_field(
    fields: dict[str, Any], said: str
) -> None:
    assert said in refused(**fields)


def test_cr2_a2_a_small_scene_under_a_satellite_pixel_is_warned_of() -> None:
    spec = dataset(sensor={"preset": "sentinel2a_msi", "chip_px": 256}, **TERMINALS)
    assert spec.scale_warnings() == ()  # 384 + 2 * 600 m is over half of 2560 m
    wide = dataset(sensor={"preset": "sentinel2a_msi", "chip_px": 512}, **TERMINALS)
    assert "container terminals cover at most 32%" in wide.scale_warnings()[0]
    large = dataset(
        sensor={"preset": "sentinel2a_msi", "chip_px": 64},
        car_park={"fill_image": True},
        **CAR_PARKS,
    )
    assert "bare ground of one material" in large.scale_warnings()[0]
    assert any("bare ground" in line for line in plan_dataset(large).site_warnings)


def test_cr2_a3_a_sensor_without_noise_has_no_digital_numbers(tmp_path: Path) -> None:
    documents = scene_documents(swir(tmp_path), draw_scene(swir(tmp_path), 0))
    assert "dn" not in documents.run["outputs"]
    assert "radiance" in documents.run["outputs"]


def test_cr2_a4_memory_disk_and_time_count_the_bands() -> None:
    drone = dataset(sensor={"chip_px": 256}, **CAR_PARKS)
    many = dataset(sensor={"preset": "generic_vnir_swir_10nm"}, **CAR_PARKS)
    assert chip_memory_bytes(many) > chip_memory_bytes(drone) + 1e9
    assert plan_dataset(many).bytes > 20 * plan_dataset(drone).bytes
    assert (
        estimate_time(many, range(4), []).central_s > estimate_time(drone, range(4), []).central_s
    )


def test_cr2_a4_a_set_too_large_for_memory_is_refused_with_a_way_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", "4")
    spec = dataset(sensor={"preset": "generic_vnir_swir_10nm", "chip_px": 512}, **CAR_PARKS)
    assert any("will be refused" in line for line in plan_dataset(spec).site_warnings)
    with pytest.raises(SpecValidationError, match=r"lower sensor\.chip_px"):
        build_dataset(spec, tmp_path / "out", cache=tmp_path / "cache")
    assert not (tmp_path / "out").exists()


def test_cr2_a5_a_set_of_bands_is_written_as_before() -> None:
    plain = _plain(dataset(), exclude_defaults=False)
    assert "preset" not in plain["sensor"]
    assert "document" not in plain["sensor"]
    assert plain["view"]["gsd_m"] == {"min": 0.1, "max": 0.15}
    assert chip_memory_bytes(dataset()) > 0


def test_cr2_a5_a_named_set_round_trips_through_its_written_form() -> None:
    spec = dataset(sensor={"preset": "sentinel2a_msi", "chip_px": 96}, **TERMINALS)
    written = _plain(spec, exclude_defaults=False)
    assert written["sensor"] == {"chip_px": 96, "preset": "sentinel2a_msi"}
    again = DatasetSpec.model_validate(written)
    assert [draw_scene(again, i) for i in range(3)] == [draw_scene(spec, i) for i in range(3)]
    assert np.isclose(again.gsd_range().max, 10)


def test_cr2_a3_a_chip_of_a_silent_sensor_says_so_and_has_no_digital_numbers(
    tmp_path: Path,
) -> None:
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    spec = swir(tmp_path, extra=LINES)
    dataset_chip(spec, 0, tmp_path / "chip", library=library, render=fake_render)
    chip = json.loads((tmp_path / "chip" / "chip.json").read_text())
    assert chip["sensor_noise"] == "none"
    assert chip["bands_nm"] == [1610, 2200]
    assert chip["fwhm_nm"] == [90, 180]
    names = {p.name for p in (tmp_path / "chip").iterdir()}
    assert "dn.tif" not in names
    with np.load(tmp_path / "chip" / "image.npz") as held:
        assert held["image"].shape == (64, 64, 2)
        assert held["wavelength_nm"].tolist() == [1610, 2200]
        assert held["fwhm_nm"].tolist() == [90, 180]
        assert np.isfinite(held["image"]).all()
        image = held["image"]
    with tifffile.TiffFile(tmp_path / "chip" / "image.tif") as tiff:
        about = json.loads(tiff.pages[0].description)
        np.testing.assert_array_equal(tiff.asarray(), image)
    assert about["fwhm_nm"] == [90, 180]


def test_cr2_a6_a_build_gives_the_cards_statistics_over_the_training_split(
    tmp_path: Path,
) -> None:
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    spec = swir(tmp_path, extra=LINES)
    report = build_dataset(
        spec, tmp_path / "set", library=library, cache=tmp_path / "cache", render=fake_render
    )
    assert report.complete
    lines = (tmp_path / "set" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    train = [r for r in records if r["split"] == "train"]
    values = np.concatenate(
        [np.load(tmp_path / "set" / "chips" / r["id"] / "image.npz")["image"] for r in train]
    ).reshape(-1, 2)
    card = (tmp_path / "set" / "README.md").read_text()
    assert "## The sensor" in card
    assert "The sensor states no noise" in card
    assert "Bands the air closes" not in card
    for mean, std in zip(values.mean(axis=0), values.std(axis=0), strict=True):
        assert f"{mean:.5f}" in card
        assert f"{std:.5f}" in card
    assert (tmp_path / "set" / "sensor.yaml").is_file()
    again = load_dataset((tmp_path / "set" / "dataset.yaml").read_bytes(), tmp_path / "set")
    assert again.named_sensor() == spec.named_sensor()


@pytest.mark.external
def test_cr2_a3_the_band_facts_mark_the_bands_the_air_closes(tmp_path: Path) -> None:
    """Needs the gas table. The air is opaque at 1380 nm and nearly clear at 560 nm: the
    atmosphere's transmission of water vapour at 1.38 um is near 0, at 560 nm over 0.6 both
    ways for a clear summer sky."""
    sensor = SWIR
    for old, new in (
        ("id: s1, center_nm: 1610, fwhm_nm: 90", "id: g, center_nm: 560, fwhm_nm: 30"),
        ("id: s2, center_nm: 2200, fwhm_nm: 180", "id: c, center_nm: 1375, fwhm_nm: 20"),
    ):
        assert old in sensor
        sensor = sensor.replace(old, new)
    examples = Path(__file__).parents[2] / "examples"
    shutil.copy(examples / "scenes" / "flat_site.yaml", tmp_path / "scene.yaml")
    (tmp_path / "sensor.yaml").write_text(sensor)
    (tmp_path / "run.yaml").write_text(
        "kind: run\nschema_version: 0\nscene: {path: scene.yaml}\nsensor: {path: sensor.yaml}\n"
        "atmosphere: {preset: midlatitude_summer_clear}\nseed: 1\noutputs: [radiance]\n"
    )
    bundle, pack = load_run(tmp_path / "run.yaml", None)
    facts = _band_facts(plan_run(bundle, tmp_path, pack=pack))
    clear, closed = facts.ground_share
    assert 0.6 < clear < 1.05
    assert closed < OPAQUE_GROUND_SHARE / 5
    assert np.isfinite(facts.reflectance_per_radiance).all()
    assert (facts.reflectance_per_radiance > 0).all()


@pytest.mark.parametrize(
    ("path", "said"),
    [
        ("missing.yaml", "there is no sensor document"),
        ("../outside.yaml", "it may not leave"),
    ],
)
def test_cr2_a1_a_sensor_document_that_cannot_be_read_names_its_field(
    tmp_path: Path, path: str, said: str
) -> None:
    (tmp_path / "set").mkdir()
    (tmp_path / "outside.yaml").write_text(SWIR)
    with pytest.raises(SpecValidationError, match=said) as found:
        load_dataset(HEAD + f"sensor: {{document: {path}}}\n", tmp_path / "set")
    assert [i.path for i in found.value.issues] == ["/sensor/document"]


DETECTOR = """kind: sensor
schema_version: 0
metadata: {name: Two bands with a detector}
bands:
  type: list
  items:
    - {id: g, center_nm: 560, fwhm_nm: 30}
    - {id: n, center_nm: 840, fwhm_nm: 40, native_gsd_m: 0.2}
camera: {type: framing, focal_length_mm: 120, pixel_pitch_um: 3.75, columns: 32, rows: 32}
platform: {altitude_m: 3200}
optics: {transmission: 0.8, aperture_diameter_mm: 60}
detector:
  quantum_efficiency: 0.6
  integration_time_s: 0.0001
  full_well_electrons: 20000
  read_noise_electrons: 10
  dark_current_electrons_per_s: 1
  bit_depth: 14
  bias_dn: 200
"""


@pytest.mark.parametrize("named", [True, False])
def test_cr2_a3_a_coarse_detector_band_is_calibrated_by_the_light_it_collects(
    tmp_path: Path, named: bool
) -> None:
    """A pixel twice as wide takes four times the light; the image must be the radiance's own
    reflectance in every band, not four times it."""
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    if named:
        spec = swir(tmp_path, DETECTOR, LINES)
    else:  # a set of bands has the same fault to avoid
        bands = [
            {"id": "g", "center_nm": 560, "fwhm_nm": 30},
            {"id": "n", "center_nm": 840, "fwhm_nm": 40, "native_gsd_m": 0.2},
        ]
        spec = dataset(
            sensor={"chip_px": 32, "bands": {"type": "list", "items": bands}},
            view={"gsd_m": {"min": 0.1, "max": 0.1}},
            **CAR_PARKS,
        )
    dataset_chip(spec, 0, tmp_path / "chip", library=library, render=fake_render)
    chip = json.loads((tmp_path / "chip" / "chip.json").read_text())
    image = tifffile.imread(tmp_path / "chip" / "image.tif")
    radiance = tifffile.imread(tmp_path / "chip" / "radiance.tif")
    factor = np.array(chip["calibration"]["reflectance_per_radiance"])
    per_dn = np.array(chip["calibration"]["radiance_w_m2_sr_nm_per_dn"])
    # one digital number is the most the rounding can move a pixel; 1e-3 is for the two
    # spectral grids the made-up run and the calibration integrate on
    allowed = per_dn * factor + 1e-3 * radiance * factor
    assert np.all(np.abs(image - radiance * factor) <= allowed)


@pytest.mark.parametrize("sensor", [SWIR, DETECTOR], ids=["silent", "detector"])
def test_cr2_a3_a_named_set_passes_its_checks_is_reused_and_resumes(
    tmp_path: Path, sensor: str
) -> None:
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    spec = swir(tmp_path, sensor, LINES)
    renders: list[int] = []
    stop = [True]

    def render(*args: Any, **kwargs: Any) -> Any:
        if stop[0] and len(renders) == 2:
            raise KeyboardInterrupt
        renders.append(1)
        return fake_render(*args, **kwargs)

    def build(out: str) -> Any:
        return build_dataset(
            spec, tmp_path / out, library=library, cache=tmp_path / "cache", render=render
        )

    with pytest.raises(KeyboardInterrupt):
        build("first")
    assert len(renders) == 2
    (folder,) = (p for p in (tmp_path / "cache").iterdir() if p.is_dir())
    early = finish_dataset(spec, tmp_path / "early", folder, sources={})
    assert (early.chips, early.fails) == (2, ())
    stop[0] = False
    resumed = build("second")
    assert (resumed.chips, resumed.reused, len(renders)) == (6, 2, 6)
    again = build("third")
    assert (again.reused, len(renders)) == (6, 6)
    assert again.fails == ()
    assert check_dataset(tmp_path / "third")["fails"] == []
    # one edited file is found
    chip = next((tmp_path / "third" / "chips").iterdir())
    name = "dn.tif" if (chip / "dn.tif").is_file() else "image.npz"
    (chip / name).write_bytes(b"not it")
    assert check_dataset(tmp_path / "third")["fails"]


def test_cr2_a3_a_second_worker_keeps_the_first_ones_chips(tmp_path: Path) -> None:
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    spec = swir(tmp_path, DETECTOR, LINES)
    renders: list[int] = []

    def render(*args: Any, **kwargs: Any) -> Any:
        renders.append(1)
        return fake_render(*args, **kwargs)

    def build(out: str) -> Any:
        return build_dataset(
            spec, tmp_path / out, library=library, cache=tmp_path / "cache", render=render
        )

    with ThreadPoolExecutor(2) as workers:
        reports = list(workers.map(build, ("one", "two")))
    assert len(renders) == 6  # each chip once between them
    assert [r.fails for r in reports] == [(), ()]
    assert sum(r.reused for r in reports) == 6


def _built(tmp_path: Path, sensor: str, render: Any = fake_render) -> tuple[Path, str]:
    """A built set of ``sensor``: the folder of its first chip and the card."""
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    build_dataset(
        swir(tmp_path, sensor, LINES),
        tmp_path / "set",
        library=library,
        cache=tmp_path / "cache",
        render=render,
    )
    card = (tmp_path / "set" / "README.md").read_text(encoding="utf-8")
    return tmp_path / "set" / "chips" / "00000", card


def _sunlit_radiance(chip: Path, band: int) -> float:
    ground = np.asarray(Image.open(chip / "mask_instance.png")) == 0
    return float(np.median(tifffile.imread(chip / "radiance.tif")[:, :, band][ground]))


def test_cr2_a3_the_detector_chips_numbers_are_those_worked_out_by_hand(tmp_path: Path) -> None:
    text = DETECTOR + "  gain_electrons_per_dn: 2\n"
    chip, card = _built(tmp_path, text)
    record = json.loads((chip / "chip.json").read_text())
    # electrons per W m-2 sr-1 nm-1: time, efficiency, transmission, pupil area, pixel solid
    # angle, a Gaussian band's integral (FWHM sqrt(pi / (4 ln 2))) and photons per joule
    area = math.pi * 0.030**2
    solid = (3.75e-6 / 0.120) ** 2
    per_radiance = [
        1e-4
        * 0.6
        * 0.8
        * area
        * solid
        * w
        * math.sqrt(math.pi / (4 * math.log(2)))
        * (c * 1e-9)
        / (6.62607015e-34 * 299792458.0)
        * block**2
        for c, w, block in ((560, 30, 1), (840, 40, 2))
    ]
    # 0.5 %: the made-up run's flat spectrum and the band's centre stand for the integral
    expected = [2 / k for k in per_radiance]
    assert record["calibration"]["radiance_w_m2_sr_nm_per_dn"] == pytest.approx(
        expected, rel=5e-3, abs=0
    )
    for i, (name, k) in enumerate(zip(("560", "840"), per_radiance, strict=True)):
        electrons = _sunlit_radiance(chip, i) * k
        # shot, read 10 e-, dark 1 e-/s and the digital step of 2 e-
        noise = math.sqrt(electrons + 10**2 + 1 * 1e-4 + 2**2 / 12) / electrons
        said = record["noise"]["sunlit_ground"]["bands"][name]["sensor"]
        assert said == pytest.approx(noise, rel=1e-2, abs=0)
    assert record["sensor_noise"] == "detector"
    assert (chip / "dn.tif").is_file()
    assert "Noise is drawn by the sensor's detector" in card
    assert "The ground shows in every band" in card
    assert "Bands the air closes" not in card


RATIO = """kind: sensor
schema_version: 0
metadata: {name: Three bands with a ratio}
bands:
  type: list
  items:
    - {id: g, center_nm: 560, fwhm_nm: 30}
    - {id: n, center_nm: 840, fwhm_nm: 40}
    - {id: s, center_nm: 1610, fwhm_nm: 90}
camera: {type: framing, focal_length_mm: 120, pixel_pitch_um: 3.75, columns: 32, rows: 32}
platform: {altitude_m: 3200}
noise:
  type: signal_to_noise
  fixed_share: 0.25
  bands:
    g: {reference_radiance_w_m2_sr_nm: 0.1, snr: 100}
    n: {reference_radiance_w_m2_sr_nm: 0.1, snr: 100}
    s: {reference_radiance_w_m2_sr_nm: 0.1, snr: 100}
  digital_numbers:
    bit_depth: 14
    dn_per_unit_reflectance: 10000
    offset_dn: 1000
    sun_zenith_in_reflectance: true
"""


def test_cr2_a3_the_ratio_chips_numbers_are_those_worked_out_by_hand(tmp_path: Path) -> None:
    def closing(*args: Any, **kwargs: Any) -> Any:
        made = fake_render(*args, **kwargs)
        assert made.bands is not None
        # 0.04 lies under the share of 0.05 and 0.06 over it
        return replace(made, bands=replace(made.bands, ground_share=np.array([0.5, 0.06, 0.04])))

    chip, card = _built(tmp_path, RATIO, closing)
    record = json.loads((chip / "chip.json").read_text())
    # the stand-in's facts: 2.0 reflectance per radiance for the digital numbers, 3.0 for the
    # image. DN = 10000 * 2 * L + 1000
    calibration = record["calibration"]
    assert calibration["radiance_w_m2_sr_nm_per_dn"] == pytest.approx([1 / 20000] * 3, abs=0)
    assert calibration["radiance_offset_w_m2_sr_nm"] == pytest.approx([-0.05] * 3, abs=0)
    image = tifffile.imread(chip / "image.tif")
    radiance = tifffile.imread(chip / "radiance.tif")
    dn = tifffile.imread(chip / "dn.tif")
    np.testing.assert_array_equal(dn, np.rint(20000 * radiance.astype(np.float64) + 1000))
    # half a digital number is 2.5e-5 in radiance, three times that in reflectance
    np.testing.assert_allclose(image, 3.0 * radiance, rtol=0, atol=1e-4)
    for i, name in enumerate(("560", "840", "1610")):
        level = _sunlit_radiance(chip, i)
        noise = math.sqrt((0.1 / 100) ** 2 * (0.25 + 0.75 * level / 0.1)) / level
        said = record["noise"]["sunlit_ground"]["bands"][name]["sensor"]
        assert said == pytest.approx(noise, rel=1e-3, abs=0)
    assert record["bands_without_ground"] == [2]
    assert record["fwhm_nm"] == [30, 40, 90]
    with np.load(chip / "image.npz") as held:
        assert held["fwhm_nm"].tolist() == [30, 40, 90]
    assert record["sensor_noise"] == "signal_to_noise"
    assert "signal-to-noise" in card
    assert "Bands the air closes" in card
    assert "1610 nm" in card


def test_cr2_a3_a_silent_sensors_image_is_the_runs_reflectance(tmp_path: Path) -> None:
    chip, card = _built(tmp_path, SWIR)
    image = tifffile.imread(chip / "image.tif")
    radiance = tifffile.imread(chip / "radiance.tif")
    np.testing.assert_allclose(image, 3.0 * radiance, rtol=1e-6, atol=0)
    assert "The sensor states no noise" in card


def test_cr2_a3_the_ground_share_and_reflectance_factor_of_a_made_up_air() -> None:
    """Direct, sky and diffuse light over a level white ground, by hand: with E_toa 10, the
    sun's cosine 0.5, two-way direct 2, two-way sky 0.3 and diffuse up 0.1 of a global 4."""
    grid = SpectralGrid.regular(400.0, 700.0, 1.0)
    bands = band_set_from_spec(preset_band(550, 30), grid)
    size = grid.size
    tables = SimpleNamespace(
        geometry=SimpleNamespace(cos_solar_zenith=0.5),
        sky_bases=[SimpleNamespace(horizontal_irradiance_factor=1.0)],
        two_way_direct_w_m2_nm=np.full(size, 2.0),
        two_way_sky_w_m2_sr_nm=np.full((1, size), 0.3),
        transmittance_up_diffuse=np.full(size, 0.1),
        global_horizontal_irradiance_w_m2_nm=lambda: np.full(size, 4.0),
        solar_irradiance_toa_w_m2_nm=np.full(size, 10.0),
    )
    plan = SimpleNamespace(
        atmosphere=SimpleNamespace(compute_tables=lambda: tables),
        grid=grid,
        band_set=bands,
        ratio=None,
    )
    facts = _band_facts(plan)  # type: ignore[arg-type]
    assert facts.ground_share == pytest.approx([(2 * 0.5 + 0.3 + 0.1 * 4) / 5], rel=1e-9, abs=0)
    assert facts.reflectance_per_radiance == pytest.approx([math.pi / 5], rel=1e-9, abs=0)


def preset_band(centre_nm: float, fwhm_nm: float) -> SensorSpec:
    text = SWIR.replace(
        "center_nm: 1610, fwhm_nm: 90", f"center_nm: {centre_nm}, fwhm_nm: {fwhm_nm}"
    )
    text = text.replace("    - {id: s2, center_nm: 2200, fwhm_nm: 180}\n", "")
    return SensorSpec.model_validate(yaml.safe_load(text))


def test_cr2_a1_a_changed_sensor_document_is_another_cache_key(tmp_path: Path) -> None:
    first = current_build_key(swir(tmp_path), None, folder=tmp_path)
    second = current_build_key(
        swir(tmp_path, SWIR.replace("fwhm_nm: 90", "fwhm_nm: 91")), None, folder=tmp_path
    )
    assert first is not None
    assert first != second


@pytest.mark.parametrize(
    ("preset", "said"),
    [
        ("sentinel2a_msi", ["ESA, Sentinel-2", "**Assumed by ORSS**", "10, 20, 60 m"]),
        (
            "wyvern_dragonette_003",
            ["Permission is hereby granted", "the aperture, the integration"],
        ),
    ],
)
def test_cr2_a6_the_card_of_a_preset_cites_it_names_assumptions_and_keeps_its_document(
    tmp_path: Path, preset: str, said: list[str]
) -> None:
    library = AssetLibrary.open([make_library(tmp_path / "lib")])
    spec = dataset(
        sensor={"preset": preset, "chip_px": 64},
        car_park={"fill_image": True},
        count=6,
        lawn={"share": 0},
        held_out_assets=[],
        splits={"train": 4, "val": 1, "test": 1, "test_assets": 0},
    )
    report = build_dataset(
        spec, tmp_path / "set", library=library, cache=tmp_path / "cache", render=fake_render
    )
    assert report.complete
    card = (tmp_path / "set" / "README.md").read_text(encoding="utf-8")
    for words in said:
        assert words in card, words
    assert "Nothing here says how a real instrument performs." in card
    kept = SensorSpec.model_validate(yaml.safe_load((tmp_path / "set" / "sensor.yaml").read_text()))
    assert kept.bands == preset_sensor(preset).bands
    assert (tmp_path / "set" / "WYVERN-LICENSE.txt").is_file() == preset.startswith("wyvern")
    record = json.loads((tmp_path / "set" / "chips" / "00000" / "chip.json").read_text())
    assert len(record["band_gsd_m"]) == len(record["bands_nm"])
    with np.load(tmp_path / "set" / "chips" / "00000" / "image.npz") as held:
        assert held["gsd_m"].tolist() == record["band_gsd_m"]


def test_cr2_a4_the_plan_says_what_is_not_measured_and_cannot_be_judged(tmp_path: Path) -> None:
    hyper = dataset(sensor={"preset": "generic_vnir_swir_10nm", "chip_px": 64}, **CAR_PARKS)
    said = " ".join(plan_dataset(hyper).site_warnings)
    assert "not measured" in said
    assert "about 700" in said
    text = DETECTOR.replace("center_nm: 560", "center_nm: 1610").replace(
        "center_nm: 840", "center_nm: 2200"
    )
    swir_only = " ".join(plan_dataset(swir(tmp_path, text, LINES)).site_warnings)
    assert "cannot be judged" in swir_only
    assert plan_dataset(dataset()).site_warnings == ()


@pytest.mark.parametrize("named", [True, False])
def test_cr2_a4_only_the_drone_cameras_timings_are_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, named: bool
) -> None:
    kept: list[Any] = []
    monkeypatch.setattr(dataset_jobs, "note_timing", kept.append)
    monkeypatch.setattr(dataset_jobs, "append_line", lambda *_: None)
    spec = swir(tmp_path) if named else dataset()
    context = SimpleNamespace(output_path=lambda name: tmp_path / name)
    item = SimpleNamespace(name="d", revision_id="r")
    journal = dataset_jobs._journal_of(context, item, spec, preview=False)  # type: ignore[arg-type]
    journal({"chip": {"state": "made", "seconds": 30.0, "recipe": "car_park"}})
    assert len(kept) == (0 if named else 1)


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("center_nm: 2200", "center_nm: 8600", "above 2500 nm"),
        ("fwhm_nm: 180}", "fwhm_nm: 180, native_gsd_m: 0.3}", "whole multiple"),
    ],
)
def test_cr2_a2_bands_a_set_cannot_make_are_refused_at_load(
    tmp_path: Path, old: str, new: str, said: str
) -> None:
    with pytest.raises(SpecValidationError, match=said) as found:
        swir(tmp_path, SWIR.replace(old, new))
    assert [i.path for i in found.value.issues] == ["/sensor/document"]


def test_cr2_a2_a_satellite_that_no_car_park_fills_is_said_so() -> None:
    spec = dataset(
        sensor={"preset": "sentinel2a_msi", "chip_px": 64},
        car_park={"fill_image": True},
        lawn={"share": 0},
        held_out_assets=[],
        splits={"train": 1, "val": 0, "test": 0, "test_assets": 0},
        count=1,
    )
    said = fill_warning(spec)
    assert said is not None
    assert "the sensor's ground pixel is 640 m" in said
