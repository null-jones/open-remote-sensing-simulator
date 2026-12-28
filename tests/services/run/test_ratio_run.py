"""CR-7: runs of a sensor whose noise is a signal-to-noise ratio."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.io import read_zarr
from orss.services.run import estimate as estimate_module
from orss.services.run import pipeline
from orss.services.run.api import run_file
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import BANDS, RunWriter, files_of, plate_scene, sensor_document

SNR = 150.0
OUTPUTS = ["radiance", "toa_reflectance", "dn"]


def noise_block(radiance: list[float] | None = None, **entry: Any) -> dict[str, Any]:
    reference = radiance or [0.05] * len(BANDS)
    return {
        "type": "signal_to_noise",
        "fixed_share": 0.333,
        "bands": {
            f"b{i}": {"reference_radiance_w_m2_sr_nm": value, "snr": SNR, **entry}
            for i, value in enumerate(reference)
        },
        "digital_numbers": {
            "type": "toa_reflectance",
            "bit_depth": 16,
            "dn_per_unit_reflectance": 10000,
            "offset_dn": 1000,
        },
    }


def ratio_sensor(
    radiance: list[float] | None = None, *, pixels: int = 64, noise: Any = "block", **extra: Any
) -> dict[str, Any]:
    document = sensor_document(pixels=pixels, detector={"bit_depth": 12}, **extra)
    document["optics"] = {}
    if noise == "block":
        document["noise"] = noise_block(radiance)
    elif noise is not None:
        document["noise"] = noise
    return document


def layers(out: Path) -> dict[str, np.ndarray]:
    return {layer.name: layer.load().data for layer in read_zarr(out / "product.zarr").layers}


def run(path: Path, tmp_path: Path, name: str) -> Path:
    out = tmp_path / name
    run_file(path, out)
    return out


def test_ac3_a_flat_scene_rendered_at_the_reference_gives_the_ratio(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """A flat plate under the sun without atmosphere: the radiance of the run is the reference
    radiance of a second run of the same scene, whose DN scatter is then the stated ratio. 4096
    pixels per band: the standard error of the ratio is 1/sqrt(8192) of it (Gaussian), |z| < 5."""
    probe = run(
        write_run(plate_scene(), ratio_sensor(), outputs=OUTPUTS, name="probe"), tmp_path, "p"
    )
    radiance = layers(probe)["radiance"]
    assert np.ptp(radiance, axis=(0, 1)) == pytest.approx(0, abs=1e-6)
    level = [float(v) for v in radiance.mean(axis=(0, 1))]
    out = run(
        write_run(plate_scene(), ratio_sensor(level), outputs=OUTPUTS, name="main"), tmp_path, "m"
    )
    found = layers(out)
    assert found["dn"].dtype == np.uint16
    assert not found["saturated"].any()
    signal = found["dn"].astype(float) - 1000
    # toa reflectance x 10000, and rounding adds 1/12 DN^2
    expected_signal = found["toa_reflectance"][0, 0] * 10000
    assert signal.mean(axis=(0, 1)) == pytest.approx(expected_signal, rel=2e-3, abs=0)
    expected = 1 / np.sqrt(1 / SNR**2 + 1 / 12 / expected_signal**2)
    ratio = signal.mean(axis=(0, 1)) / signal.std(axis=(0, 1), ddof=1)
    z = (ratio - expected) / (expected / np.sqrt(2 * signal[:, :, 0].size))
    assert np.all(np.abs(z) < 5)

    record = pipeline_summary(out)["digital_numbers"]
    back = np.array(record["radiance_w_m2_sr_nm_per_dn"]) * found["dn"] + np.array(
        record["radiance_at_dn_0_w_m2_sr_nm"]
    )
    assert back.mean(axis=(0, 1)) == pytest.approx(level, rel=2e-3, abs=0)


def pipeline_summary(out: Path) -> dict[str, Any]:
    return json.loads((out / pipeline.SUMMARY_NAME).read_text(encoding="utf-8"))


def test_ac6_noise_none_gives_the_bytes_of_no_noise(write_run: RunWriter, tmp_path: Path) -> None:
    """Without 'dn' a sensor with noise, with 'noise: none' or with none gives the same layers
    and the same input hash; 'none' and absent are one document."""
    cases = {
        "absent": ratio_sensor(noise=None),
        "none": ratio_sensor(noise="none"),
        "noise": ratio_sensor(),
    }
    paths = {
        key: write_run(plate_scene(), sensor, name=key, outputs=["radiance"])
        for key, sensor in cases.items()
    }
    plans = {key: plan_run(load_run_bundle(path), path.parent) for key, path in paths.items()}
    assert len({plan.input_hash for plan in plans.values()}) == 1
    made = {key: layers(run(path, tmp_path, f"o-{key}")) for key, path in paths.items()}
    for key in ("none", "noise"):
        assert made[key].keys() == made["absent"].keys()
        for name, values in made[key].items():
            assert values.tobytes() == made["absent"][name].tobytes(), name
    a, b = (files_of(tmp_path / f"o-{k}" / "product.zarr") for k in ("absent", "none"))
    assert a.keys() == b.keys()
    assert all(a[k] == b[k] for k in a if not k.endswith("zarr.json"))


def test_ac1_a_run_asking_for_dn_without_aperture_or_noise_is_refused(
    write_run: RunWriter,
) -> None:
    path = write_run(plate_scene(), ratio_sensor(noise=None), outputs=["radiance", "dn"])
    with pytest.raises(SpecValidationError, match="signal-to-noise"):
        load_run_bundle(path)


@pytest.mark.parametrize("blurred", [False, True], ids=["sharp", "blurred-coarse-band"])
def test_a_streamed_run_has_the_digital_numbers_of_the_whole_image(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blurred: bool
) -> None:
    """150 x 300 pixels, wider than a column group: with and without blur and a band of 2 x 2
    pixels, the run written by blocks has the DN of the run held whole."""
    sensor = ratio_sensor()
    sensor["camera"] = {"type": "gsd", "gsd_m": 0.5, "swath_m": 150, "along_track_m": 75}
    if blurred:
        sensor["optics"] = {
            "blur": {"type": "mtf_at_nyquist", "across_track": 0.2, "along_track": 0.2}
        }
        sensor["bands"]["items"][2]["native_gsd_m"] = 1.0
    path = write_run(
        plate_scene(),
        sensor,
        outputs=OUTPUTS,
        samples_per_pixel=2,
        surroundings={"reflectance": {"type": "constant", "value": 0.3}},
    )
    whole = layers(run(path, tmp_path, "whole"))
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    out = run(path, tmp_path, "blocks")
    assert pipeline_summary(out)["streamed"] is True
    blocks = layers(out)
    for name in ("dn", "saturated"):
        np.testing.assert_array_equal(blocks[name], whole[name], err_msg=name)
    assert len(np.unique(whole["dn"])) > 3
    if blurred:
        coarse = whole["dn"][:, :, 2]
        repeated = np.repeat(np.repeat(coarse[::2, ::2], 2, 0), 2, 1)
        np.testing.assert_array_equal(coarse, repeated)
    assert not np.array_equal(whole["dn"][:, 0:2, 0], whole["dn"][:, 2:4, 0])
