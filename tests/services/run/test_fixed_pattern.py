"""WP-2.15d: a detector's fixed pattern reaches the digital numbers of a run.

The oracle for "which pixel gets which value" is the whole maps of ``make_*_map`` (tested in
``tests/instrument``), put into the detector's equation by hand.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from numpy.typing import NDArray

from orss.factory.chip import export_chip
from orss.instrument import (
    analytic_snr,
    calibration,
    make_dark_current_map,
    make_offset_map,
    make_prnu_map,
)
from orss.services.run import estimate as estimate_module
from orss.services.run import pipeline
from orss.services.run import renderer as run_renderer
from orss.services.run.api import run_file, run_simulation
from orss.services.run.estimate import estimate_run
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, plate_scene, sensor_document
from .test_streamed import _layers, _same_products

#: two column groups of the detector, so that a tile's first column matters
COLS = 300
_PATTERN = {
    "prnu_relative_std": 0.05,
    "drnu_relative_std": 0.5,
    "offset_nonuniformity_electrons": 200.0,
}
#: a mean signal near 1000 DN of 4095; 200 electrons of dark, so its pattern shows
_BASE = {"integration_time_s": 2e-5, "dark_current_electrons_per_s": 1e7}


def _sensor(kind: str, rows: int, detector: dict[str, Any], columns: int = COLS) -> dict[str, Any]:
    sensor = sensor_document(gsd_m=0.5, detector={**_BASE, **detector})
    if kind == "line":  # given by GSD and swath: a pushbroom
        sensor["camera"] = {
            "type": "gsd",
            "gsd_m": 0.5,
            "swath_m": 0.5 * columns,
            "along_track_m": 0.5 * rows,
        }
    else:  # 0.5 m at 500 m: 100 um / 100 mm (f/4)
        sensor["camera"] = {
            "type": "framing",
            "focal_length_mm": 100.0,
            "pixel_pitch_um": 100.0,
            "columns": columns,
            "rows": rows,
        }
    return sensor


def _write(
    write_run: RunWriter,
    kind: str,
    detector: dict[str, Any],
    *,
    name: str,
    rows: int = 64,
    columns: int = COLS,
    seed: int = 11,
    scene: dict[str, Any] | None = None,
    **run: Any,
) -> Path:
    """A flat grey plate under a sun alone: the same radiance in every pixel."""
    return write_run(
        scene or plate_scene(0.2),
        _sensor(kind, rows, detector, columns),
        name=name,
        seed=seed,
        **{"samples_per_pixel": 2, "noise_estimate": False, "outputs": ["radiance", "dn"], **run},
    )


def _residual(path: Path, out: Path) -> tuple[NDArray[np.float64], NDArray[np.float64], Any]:
    """Each pixel's DN less what its radiance alone would give, in DN with the band's mean
    taken off; the mean signal in electrons of each band; and the detector's parameters."""
    plan = plan_run(load_run_bundle(path), path.parent)
    assert plan.detector is not None
    layers = _layers(out)
    radiance = np.asarray(layers["radiance"], np.float64)
    found = calibration(plan.grid, plan.band_set, plan.detector)
    assert plan.detector.gain_electrons_per_dn is not None
    dn = np.asarray(layers["dn"], np.float64)
    residual = dn - radiance / found.gain_w_m2_sr_nm
    signal = radiance.mean((0, 1)) / found.gain_w_m2_sr_nm * plan.detector.gain_electrons_per_dn
    assert layers["saturated"].mean() == 0.0
    return residual - residual.mean((0, 1)), signal, plan.detector


def _expected(params: Any, signal: NDArray[np.float64], rows: int) -> NDArray[np.float64]:
    """``(S (g - 1) + D (k - 1) + o) / gain`` of the maps of the sensor, in DN."""
    shape = (rows, COLS, signal.size)
    gain = make_prnu_map(shape, relative_std=params.prnu_relative_std, seed=params.pattern_seed)
    dark = make_dark_current_map(
        shape, relative_std=params.drnu_relative_std, seed=params.pattern_seed
    )
    offset = make_offset_map(
        shape, std_electrons=params.offset_nonuniformity_electrons, seed=params.pattern_seed
    )
    electrons = signal * (gain - 1.0) + params.dark_electrons * (dark - 1.0) + offset
    return np.asarray(electrons / params.gain_electrons_per_dn, np.float64)


@pytest.mark.parametrize(("kind", "figure"), [("line", "column"), ("frame", "pixel")])
def test_the_digital_numbers_carry_the_pattern_of_the_sensor(
    write_run: RunWriter, tmp_path: Path, kind: str, figure: str
) -> None:
    path = _write(write_run, kind, _PATTERN, name=kind)
    run_file(path, tmp_path / "out")
    residual, signal, params = _residual(path, tmp_path / "out")
    expected = _expected(params, signal, 1 if kind == "line" else 64)
    if kind == "line":  # the mean over the 64 lines leaves the column's own value
        residual = residual.mean(0, keepdims=True)
    for band in range(signal.size):
        a, b = expected[:, :, band].ravel(), residual[:, :, band].ravel()
        a, b = a - a.mean(), b - b.mean()
        # the noise of a pixel is 7 DN against a pattern of about 50: r near 0.99
        assert np.corrcoef(a, b)[0, 1] > 0.95, band
        assert float(a @ b / (a @ a)) == pytest.approx(1.0, rel=0.1, abs=0), band
    record = json.loads((tmp_path / "out" / "summary.json").read_text())["fixed_pattern"]
    assert record["varies_with"] == figure
    assert record["prnu_relative_std"] == 0.05
    assert record["pattern_seed"] == 0
    assert record["in_digital_numbers"] is True
    assert record["in_radiance_and_reflectance"] is False


def test_the_pattern_is_the_sensors_and_not_the_runs(write_run: RunWriter, tmp_path: Path) -> None:
    def columns(name: str, seed: int, **detector: Any) -> NDArray[np.float64]:
        path = _write(write_run, "line", {**_PATTERN, **detector}, name=name, seed=seed)
        run_file(path, tmp_path / f"out-{name}")
        return _residual(path, tmp_path / f"out-{name}")[0].mean(0)[:, 1]

    first, again = columns("first", 1), columns("again", 2)
    other = columns("other", 1, pattern_seed=1)
    assert np.corrcoef(first, again)[0, 1] > 0.95
    # 300 independent columns: the correlation of unrelated patterns has SE 0.058
    assert abs(np.corrcoef(first, other)[0, 1]) < 5 / np.sqrt(COLS)


def test_a_uniform_detector_is_as_before(write_run: RunWriter, tmp_path: Path) -> None:
    runs = {}
    for name, detector in (("zero", {}), ("seeded", {"pattern_seed": 7})):
        out = tmp_path / f"out-{name}"
        run_file(_write(write_run, "line", detector, name=name), out)
        assert "fixed_pattern" not in json.loads((out / "summary.json").read_text())
        runs[name] = _layers(out)
    for layer, values in runs["zero"].items():
        np.testing.assert_array_equal(values, runs["seeded"][layer], err_msg=layer)


@pytest.mark.parametrize("blurred", [False, True], ids=["sharp", "blurred"])
@pytest.mark.parametrize("kind", ["line", "frame"])
def test_the_same_digital_numbers_for_any_block_tile_order_and_workers(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, blurred: bool
) -> None:
    sensor = _sensor(kind, 200, _PATTERN)
    if blurred:  # two bands are detected on their own, coarser pixels
        sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 0.8}
        sensor["bands"]["items"][0]["native_gsd_m"] = 1.5
        sensor["bands"]["items"][2]["native_gsd_m"] = 1.0
    path = write_run(
        plate_scene(0.2),
        sensor,
        samples_per_pixel=2,
        noise_estimate=False,
        outputs=["radiance", "dn"],
    )
    run_file(path, tmp_path / "whole")
    # the whole image, a few rows of it at a time
    monkeypatch.setattr(pipeline, "STRIP_BYTES", 2_000_000)
    run_file(path, tmp_path / "strips")
    _same_products(tmp_path / "whole", tmp_path / "strips")

    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    run_file(path, tmp_path / "streamed")
    _same_products(tmp_path / "whole", tmp_path / "streamed")

    def backwards(windows: Sequence[Any]) -> list[Any]:
        return list(windows)[::-1]

    # other tiles, so other blocks, taken backwards by two workers
    monkeypatch.setattr(run_renderer, "TILE_PX", 64)
    run_simulation(load_run_bundle(path), path.parent, tmp_path / "tiles", tile_order=backwards)
    _same_products(tmp_path / "whole", tmp_path / "tiles")
    monkeypatch.undo()


def test_the_noise_budget_is_the_scatter_over_a_uniform_scene(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """The DN variance over a uniform plate against ``analytic_snr``: temporal without a
    pattern, total with one, over six specimens (and as many independent noise seeds)."""
    specimens = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(2153).spawn(6)]
    ratios: dict[str, list[NDArray[np.float64]]] = {"uniform": [], "pattern": []}
    for k, specimen in enumerate(specimens):
        for name, detector in (("uniform", {}), ("pattern", _PATTERN)):
            path = _write(
                write_run,
                "frame",
                {**detector, "pattern_seed": specimen},
                name=f"{name}{k}",
                seed=specimen,
            )
            run_file(path, tmp_path / f"out-{name}{k}")
            residual, signal, params = _residual(path, tmp_path / f"out-{name}{k}")
            budget = analytic_snr(signal, params, include_fixed_pattern=name == "pattern")
            assert budget.approximations_valid.all()
            predicted = budget.total_variance_e2 / params.gain_electrons_per_dn**2
            ratios[name].append((residual**2).mean((0, 1)) / predicted)
    for name, found in ratios.items():
        per_seed = np.array(found).mean(axis=1)
        mean, error = per_seed.mean(), per_seed.std(ddof=1) / np.sqrt(per_seed.size)
        # 19200 pixels a band: the variance of one render has a standard error near 1 %
        assert abs(mean - 1.0) / error < 5.0, (name, mean, error)
        assert mean == pytest.approx(1.0, rel=0.05, abs=0), name


def test_the_chips_of_a_set_share_the_pattern(write_run: RunWriter, tmp_path: Path) -> None:
    """As the images of one camera do: the chips' runs differ in their seed only."""
    detector = {**_PATTERN, "integration_time_s": 2e-5}
    # a chip names each material's surface, so the plate wears one it knows
    scene = plate_scene()
    scene["ground"]["material"] = "illustrative_asphalt"
    scene["materials"] = {"illustrative_asphalt": {"reflectance": 0.2}}
    images = []
    for name, seed in (("one", 1), ("two", 2)):
        path = _write(
            write_run,
            "frame",
            detector,
            name=name,
            rows=40,
            columns=40,
            seed=seed,
            scene=scene,
            outputs=[
                "radiance",
                "dn",
                "toa_reflectance",
                "surface_reflectance",
                "abundance",
                "shadow_fraction",
                "instance_mask",
                "class_mask",
            ],
        )
        run_file(path, tmp_path / f"out-{name}")
        # a chip carries the run's credits, and this scene uses nothing that needs one
        (tmp_path / f"out-{name}" / "ATTRIBUTION.md").write_text("# Attribution\n")
        bundle = load_run_bundle(path)
        chip = export_chip(
            tmp_path / f"out-{name}",
            bundle.scene,
            bundle.sensor,
            path.parent,
            tmp_path / f"chip-{name}",
            name,
        )
        assert chip["fixed_pattern"]["in_image"] is True
        assert chip["fixed_pattern"]["in_noise_sensor"] is False
        assert chip["fixed_pattern"]["varies_with"] == "pixel"
        images.append(tifffile.imread(tmp_path / f"chip-{name}" / "image.tif"))
    a, b = (np.asarray(image[:, :, 1], np.float64) for image in images)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9  # 1600 pixels; noise gives r near 0


def test_the_plan_counts_the_maps_of_a_frame_camera(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame camera's maps are made for the block in work; a pushbroom's are one row."""
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)

    def planned(kind: str, name: str, detector: dict[str, Any]) -> int:
        path = _write(write_run, kind, detector, name=name, rows=64, columns=256)
        return estimate_run(load_run_bundle(path)).beside_bytes

    # one tile's rows (64), 256 columns, 3 bands, three maps of float32
    assert planned("frame", "a", _PATTERN) - planned("frame", "b", {}) == 64 * 256 * 3 * 3 * 4
    assert planned("line", "c", _PATTERN) == planned("line", "d", {})
