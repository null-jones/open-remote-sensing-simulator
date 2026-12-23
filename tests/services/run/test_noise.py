"""The sampling noise a run reports."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.io import read_zarr
from orss.services.run import run_file
from orss.services.run.accuracy import (
    NOISE_WARNING,
    noise_summary,
    noise_text,
    noise_wavelengths,
)

from .conftest import RunWriter, plate_scene, sensor_document


def _tower_scene() -> dict[str, Any]:
    """A tall box casting a long shadow across a grey ground: much of the image is in shadow."""
    scene = plate_scene(0.3)
    scene["sun"] = {"type": "angles", "solar_zenith_deg": 60.0, "solar_azimuth_deg": 90.0}
    scene["objects"] = {
        "wall": {
            "geometry": {"type": "box", "size_m": [1.0, 40.0, 5.0]},
            "transform": {"translation_m": [3.5, 0, 0]},
            "material": "grey",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    return scene


def _run(write_run: RunWriter, tmp_path: Path, name: str = "out", **run: Any) -> Path:
    path = write_run(
        _tower_scene(),
        sensor_document(pixels=24, gsd_m=0.25),
        atmosphere="midlatitude_summer_clear",
        name=f"case-{name}",
        **run,
    )
    out = tmp_path / name
    run_file(path, out)
    return out


def _read(out: Path, name: str) -> Any:
    product = read_zarr(out / "product.zarr")
    return np.asarray(product[name].read_block(slice(None), slice(None)))


def _summary(out: Path) -> dict[str, Any]:
    return dict(json.loads((out / "summary.json").read_text()))


def test_the_noise_layers_agree_with_the_scatter_of_independent_runs(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Oracle: the standard deviation of the radiance over runs with independent seeds. The
    layer's root mean square over the sunlit and over the shadowed pixels must be above it (an
    upper estimate) by a bounded factor: this fails if the estimates of one pixel are filed
    under another, or if the factors that turn transfer into radiance are not those of the
    assembly."""
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(20261221).spawn(12)]
    radiance, layers, shadow = [], [], []
    for i, seed in enumerate(seeds):
        out = _run(
            write_run,
            tmp_path,
            f"seed{i}",
            seed=seed,
            samples_per_pixel=64,
            outputs=["radiance", "shadow_fraction"],
        )
        radiance.append(np.asarray(_read(out, "radiance"), np.float64))
        shadow.append(_read(out, "shadow_fraction"))
        layers.append(
            np.stack(
                [np.asarray(_read(out, f"radiance_noise_{w}nm"), np.float64) for w in (560, 840)],
                axis=-1,
            )
        )
    bands = np.stack(radiance)[..., [1, 2]]
    scatter = bands.std(axis=0, ddof=1) / bands.mean(axis=0)
    claimed = np.sqrt(np.mean(np.square(layers), axis=0))
    dark = np.min(shadow, axis=0) >= 0.95
    lit = np.max(shadow, axis=0) <= 0.05
    assert dark.sum() > 50
    assert lit.sum() > 50
    for chosen in (dark, lit):
        for band in range(2):
            truth = math.sqrt(np.mean(scatter[chosen, band] ** 2))
            said = math.sqrt(np.mean(claimed[chosen, band] ** 2))
            # An upper estimate: never under the true scatter here (it read 1.6 to 3.1 times
            # it), and not so far over that the factors or the pixels could be wrong.
            assert 1.0 < said / truth < 4.5, (band, said, truth)
    # the case tells the two apart, so that a wrong layout could not pass
    assert claimed[dark].mean() > 3 * claimed[lit].mean()


def test_the_image_does_not_depend_on_the_estimate(write_run: RunWriter, tmp_path: Path) -> None:
    with_it = _run(write_run, tmp_path, "with", samples_per_pixel=8)
    without = _run(write_run, tmp_path, "without", samples_per_pixel=8, noise_estimate=False)
    assert np.array_equal(_read(with_it, "radiance"), _read(without, "radiance"))


def test_the_layers_the_summary_and_the_note(write_run: RunWriter, tmp_path: Path) -> None:
    out = _run(write_run, tmp_path, samples_per_pixel=8)
    product = read_zarr(out / "product.zarr")
    for name in ("radiance_noise_560nm", "radiance_noise_840nm"):
        layer = product[name]
        assert layer.unit == "1"
        assert layer.description.startswith("UPPER ESTIMATE")
        assert "uncertain by about 40 %" in layer.description
        assert _read(out, name).shape == (24, 24)
    summary = _summary(out)
    noise = summary["sampling_noise"]
    assert noise["wavelength_nm"] == [560.0, 840.0]
    assert noise["samples_per_pixel"] == 8
    assert noise["shadowed"]["pixels"] >= 100
    assert max(noise["shadowed"]["median"]) > NOISE_WARNING
    assert max(noise["sunlit"]["median"]) < min(noise["shadowed"]["median"])
    (note,) = [n for n in summary["key_warnings"] if "full shadow are noisy" in n]
    assert "samples per pixel (samples_per_pixel) should bring it to 3%" in note
    settings = product.provenance.to_dict()["extra"]["renderer"]["settings"]
    assert settings["noise_wavelength_nm"] == [560.0, 840.0]


@pytest.mark.parametrize(
    ("run", "said"),
    [({"noise_estimate": False, "samples_per_pixel": 8}, False), ({"samples_per_pixel": 2}, True)],
    ids=["turned off", "too few samples"],
)
def test_without_an_estimate(
    write_run: RunWriter, tmp_path: Path, run: dict[str, Any], said: bool
) -> None:
    out = _run(write_run, tmp_path, **run)
    product = read_zarr(out / "product.zarr")
    assert not [n for n in product.names if "noise" in n]
    summary = _summary(out)
    assert summary["sampling_noise"] is None
    assert any("noise was not estimated" in n for n in summary["key_warnings"]) is said


def test_the_wavelengths_are_the_sensors_nearest() -> None:
    assert noise_wavelengths(np.arange(400.0, 1001.0), 4) == (560.0, 840.0)
    assert noise_wavelengths(np.arange(400.0, 701.0), 64) == (560.0,)
    assert noise_wavelengths(np.arange(1000.0, 1101.0), 64) == (1050.0,)
    assert noise_wavelengths(np.arange(400.0, 1001.0), 3) == ()


def test_the_note_rests_on_many_pixels_and_counts_the_samples_needed() -> None:
    shadow = np.concatenate([np.ones(200), np.zeros(200)]).astype(np.float32)
    noisy = np.where(shadow == 1, 0.12, 0.005).astype(np.float32)
    split = noise_summary([noisy], shadow)
    assert split["shadowed"]["pixels"] == 200
    assert split["shadowed"]["median"] == pytest.approx([0.12], rel=1e-6, abs=0)
    assert split["sunlit"]["rms"] == pytest.approx([0.005], rel=1e-6, abs=0)
    note = noise_text(split, (560.0,), 64)
    # 12 % at 64 samples is four times the level: sixteen times the samples
    assert note is not None
    assert "12% at 560 nm" in note
    assert "1024 samples" in note
    assert "conservative" in note
    assert noise_text(noise_summary([noisy[150:]], shadow[150:]), (560.0,), 64) is None
    quiet = noise_summary([noisy / 5], shadow)
    assert noise_text(quiet, (560.0,), 64) is None
    assert "would not bring it" in str(noise_text(split, (560.0,), 32_768))


def test_independent_noise_is_the_scatter_of_independent_runs(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Oracle: as above, with ``noise_independent``. The median of the layers over the pixels is
    then 0.888 of the true noise (a standard error from four sets has three degrees of freedom),
    and no longer above it. 12 runs give the true figure to about 10 % over some hundred pixels;
    the bounds allow 25 %."""
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(20261222).spawn(12)]
    radiance, layers, shadow = [], [], []
    for i, seed in enumerate(seeds):
        out = _run(
            write_run,
            tmp_path,
            f"seed{i}",
            seed=seed,
            samples_per_pixel=64,
            noise_independent=True,
            outputs=["radiance", "shadow_fraction"],
        )
        radiance.append(np.asarray(_read(out, "radiance"), np.float64))
        shadow.append(_read(out, "shadow_fraction"))
        layers.append(np.asarray(_read(out, "radiance_noise_560nm"), np.float64))
    band = np.stack(radiance)[..., 1]
    scatter = band.std(axis=0, ddof=1) / band.mean(axis=0) / 0.98  # median bias of 12 values
    dark = np.min(shadow, axis=0) >= 0.95
    lit = np.max(shadow, axis=0) <= 0.05
    for chosen in (dark, lit):
        assert chosen.sum() > 50
        said = float(np.median(np.stack(layers)[:, chosen])) / 0.888
        assert 0.75 < said / float(np.median(scatter[chosen])) < 1.25
    # without bias: the mean recorded variance is the true one. Each run's mean square against
    # the variance between the runs, its standard error by leaving one run out at a time
    for chosen in (dark, lit):
        said = np.mean(np.stack(layers)[:, chosen] ** 2, axis=1)
        left_out = [
            float(
                np.mean(
                    (np.delete(band, i, 0).std(axis=0, ddof=1) / band.mean(axis=0))[chosen] ** 2
                )
            )
            for i in range(len(seeds))
        ]
        jackknife = (len(seeds) - 1) / len(seeds) * np.sum((left_out - np.mean(left_out)) ** 2)
        true = np.mean((band.std(axis=0, ddof=1) / band.mean(axis=0))[chosen] ** 2)
        error = math.sqrt(said.var(ddof=1) / len(seeds) + float(jackknife))
        assert abs(float(said.mean() - true)) < 5 * error
    product = read_zarr(out / "product.zarr")
    assert product["radiance_noise_560nm"].description.startswith("Sampling noise")
    assert _summary(out)["sampling_noise"]["upper_estimate"] is False
    notes = [n for n in _summary(out)["key_warnings"] if "full shadow are noisy" in n]
    assert all("measured" in n for n in notes)
