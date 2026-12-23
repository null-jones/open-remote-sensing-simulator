"""WP-2.13e: the Wyvern Dragonette, WorldView Legion and Safran SEEING 230 Ident presets.

Oracles. The numbers typed here are either published (and cited) or were computed from Wyvern's
published curve files with plain numpy, independently of ORSS and of
``scripts/wyvern_presets.py``. ``test_tables_reproduce_the_published_files`` repeats the latter
from the files themselves where they are at hand (``ORSS_WYVERN_RSR_DIR``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from orss.cli.main import app
from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.instrument import (
    analytic_snr,
    band_set_from_spec,
    calibration,
    detector_parameters_from_spec,
    electrons_to_dn,
    radiance_from_dn,
    signal_electrons,
)
from orss.instrument.spec import BandList, SensorSpec
from orss.services.colour import true_colour_bands
from orss.services.specs.documents import load_text
from orss.services.specs.presets import list_presets, load_preset

H_J_S = 6.62607015e-34
C_M_S = 299_792_458.0

DRAGONETTES = tuple(f"wyvern_dragonette_00{n}" for n in range(1, 6))
NEW = (*DRAGONETTES, "worldview_legion", "safran_seeing230_ident")

# Wyvern Data Product Guide, spectral bands: nominal centre wavelengths (nm) and the FWHM (nm) of
# Dragonette-1 and of the extended set of Dragonette-2 to -5 (read 2026-12-22),
# https://guide.wyvern.space/data-product-guide/technical-specifications/spectral-bands/
D1_NM = (503, 510, 519, 535, 549, 570, 584, 600, 614, 635, 649, 660, 669, 679, 690, 699, 711,
         722, 734, 750, 764, 782, 799)  # fmt: skip
D2_NM = (445, 465, 480, 490, 503, 510, 520, 535, 550, 570, 585, 600, 615, 635, 650, 660, 670,
         680, 690, 700, 712, 722, 735, 750, 765, 782, 800, 815, 832, 850, 870)  # fmt: skip
D3_NM = (445, 464, 480, 490, 503, 510, 519, 534, 550, 569, 585, 600, 614, 634, 650, 659, 669,
         679, 689, 700, 712, 722, 734, 749, 764, 781, 799, 814, 832, 849, 869)  # fmt: skip
D4_NM = (444, 464, 480, 490, 503, 510, 520, 535, 549, 569, 584, 600, 615, 634, 650, 659, 669,
         680, 690, 699, 711, 722, 735, 750, 765, 782, 799, 815, 832, 850, 870)  # fmt: skip
D5_NM = (445, 465, 480, 490, 502, 510, 519, 535, 549, 570, 584, 599, 614, 635, 649, 660, 669,
         680, 690, 699, 712, 722, 734, 749, 764, 781, 799, 814, 832, 849, 869)  # fmt: skip
NOMINAL_NM = (D1_NM, D2_NM, D3_NM, D4_NM, D5_NM)
D1_FWHM_NM = (20.1, 20.4, 20.8, 21.4, 22.0, 22.8, 23.4, 24.0, 24.6, 25.4, 26.0, 26.4, 26.8, 27.2,
              27.6, 28.0, 28.4, 28.9, 29.4, 30.0, 30.6, 31.3, 32.0)  # fmt: skip
EXTENDED_FWHM_NM = (15.6, 16.3, 16.8, 17.2, 17.6, 17.9, 18.2, 18.7, 19.3, 20.0, 20.5, 21.0, 21.5,
                    22.2, 22.8, 23.1, 23.5, 23.8, 24.2, 24.5, 24.9, 25.3, 25.7, 26.3, 26.8, 27.4,
                    28.0, 28.5, 29.1, 29.8, 30.5)  # fmt: skip
# Wyvern Data Product Guide, product specifications: mean SNR over all bands.
MEAN_SNR = (91, 97, 109, 165, 133)
ALTITUDE_M = (524_700, 500_200, 514_600, 533_500, 516_000)
REFERENCE_RADIANCE = 0.1  # W m^-2 sr^-1 nm^-1, assumed (see the preset descriptions)

# (half-maximum midpoint nm, FWHM nm) of some curves, numpy on the published files.
CURVES = {
    ("wyvern_dragonette_001", "b503"): (503.2, 12.5),
    ("wyvern_dragonette_001", "b799"): (799.6, 23.6),
    ("wyvern_dragonette_002", "b445"): (445.2, 17.0),
    ("wyvern_dragonette_002", "b870"): (868.9, 31.6),
    ("wyvern_dragonette_003", "b445"): (445.2, 17.0),
    ("wyvern_dragonette_003", "b659"): (658.9, 24.4),
    ("wyvern_dragonette_004", "b600"): (600.1, 22.6),
    ("wyvern_dragonette_005", "b749"): (748.8, 28.1),
}

# Three library-like spectra, smooth analytic shapes of wavelength in nm.
SPECTRA = {
    "vegetation": lambda w: (
        0.05 + 0.04 * np.exp(-(((w - 550) / 30) ** 2)) + 0.45 / (1 + np.exp(-(w - 718) / 12))
    ),
    "soil": lambda w: 0.08 + 0.3 * (w - 400) / 600,
    "water": lambda w: 0.08 * np.exp(-(w - 400) / 180),
}
# sum(R s) / sum(R) on the published 1 nm samples, numpy on the files.
BAND_AVERAGES: dict[tuple[str, str], tuple[float, float, float]] = {
    ("wyvern_dragonette_001", "b503"): (0.053910, 0.131537, 0.045144),
    ("wyvern_dragonette_001", "b669"): (0.059362, 0.214948, 0.017874),
    ("wyvern_dragonette_001", "b782"): (0.497265, 0.270843, 0.009607),
    ("wyvern_dragonette_003", "b445"): (0.050749, 0.103079, 0.062113),
    ("wyvern_dragonette_003", "b659"): (0.054399, 0.209463, 0.019016),
    ("wyvern_dragonette_003", "b869"): (0.499122, 0.313720, 0.006008),
    ("wyvern_dragonette_004", "b600"): (0.053620, 0.180090, 0.026351),
    ("wyvern_dragonette_005", "b749"): (0.459786, 0.254316, 0.011564),
}


def sensor(preset: str) -> SensorSpec:
    spec = load_preset("sensor", preset)
    assert isinstance(spec, SensorSpec)
    return spec


def band(spec: SensorSpec, band_id: str) -> int:
    return [b.id for b in spec.band_table()].index(band_id)


def test_presets_are_listed_and_say_what_is_assumed() -> None:
    """WP-2.13e: every preset is listed, cites URLs with dates and states what is assumed."""
    assert set(NEW) <= set(list_presets("sensor"))
    for preset in NEW:
        spec = sensor(preset)
        text = spec.metadata.description or ""
        assert "ASSUMED" in text
        assert "not an official product of" in " ".join(text.split())
        assert len(spec.metadata.name or "") <= 30
        assert all("http" in ref and "2026-12-2" in ref for ref in spec.metadata.references)
    for preset in ("worldview_legion", "safran_seeing230_ident"):
        assert "NOT the measured response" in (sensor(preset).metadata.description or "").replace(
            "NOT\nthe", "NOT the"
        ).replace("\n", " ")
    assert "theoretical" in (sensor(DRAGONETTES[0]).metadata.description or "")


@pytest.mark.parametrize("number", range(1, 6))
def test_dragonette_bands_match_the_published_table(number: int) -> None:
    """Centres within 1.5 nm of the guide's per-satellite ones (it states +/- 1 nm).

    Widths: the guide and the curves do not agree exactly. For Dragonette-2 to -5 they are within
    2.5 nm; for Dragonette-1 the curves are 25 to 40 % narrower, which the preset says.
    """
    spec = sensor(DRAGONETTES[number - 1])
    table = spec.band_table()
    nominal = NOMINAL_NM[number - 1]
    widths = D1_FWHM_NM if number == 1 else EXTENDED_FWHM_NM
    assert len(table) == len(nominal)
    assert [b.center_nm for b in table] == pytest.approx(nominal, abs=1.5, rel=0)
    ratios = [b.fwhm_nm / w for b, w in zip(table, widths, strict=True)]
    if number == 1:
        assert all(0.6 < r < 0.76 for r in ratios)
    else:
        assert [b.fwhm_nm for b in table] == pytest.approx(widths, abs=2.5, rel=0)
    assert spec.platform.altitude_m == ALTITUDE_M[number - 1]
    assert spec.detector.bit_depth == 10
    assert spec.camera.type == "gsd"
    assert spec.camera.gsd_m == 5.3


@pytest.mark.parametrize(("preset", "band_id"), sorted(CURVES))
def test_dragonette_curve_centre_and_width(preset: str, band_id: str) -> None:
    """Against numpy on the published files. 0.1 nm: the typed numbers have one decimal."""
    spec = sensor(preset)
    found = spec.band_table()[band(spec, band_id)]
    middle, width = CURVES[preset, band_id]
    assert found.center_nm == pytest.approx(middle, abs=0.1, rel=0)
    assert found.fwhm_nm == pytest.approx(width, abs=0.1, rel=0)


@pytest.mark.parametrize("key", sorted(BAND_AVERAGES))
def test_dragonette_band_averages(key: tuple[str, str]) -> None:
    """Band averages of three spectra against numpy on the published files.

    Tolerance 1e-4: the stored points differ by 5e-6 of the peak at most (6e-5 of the integral),
    and ORSS integrates the linear interpolant exactly where the oracle sums the samples.
    """
    preset, band_id = key
    spec = sensor(preset)
    grid = SpectralGrid(np.arange(400.0, 1000.5, 1.0))
    bands = band_set_from_spec(spec, grid)
    w = grid.wavelength_nm
    for spectrum, expected in zip(SPECTRA.values(), BAND_AVERAGES[key], strict=True):
        got = bands.apply(spectrum(w))[band(spec, band_id)]
        assert got == pytest.approx(expected, abs=1e-4, rel=0)


@pytest.mark.parametrize("preset", ["worldview_legion", "safran_seeing230_ident"])
def test_assumed_bands_average_as_their_formula(preset: str) -> None:
    """Order-8 super-Gaussian band averages against a direct sum on a 0.01 nm grid."""
    spec = sensor(preset)
    grid = SpectralGrid(np.arange(350.0, 1000.05, 0.5))
    bands = band_set_from_spec(spec, grid)
    fine = np.arange(350.0, 1000.0, 0.01)
    for spectrum in SPECTRA.values():
        got = bands.apply(spectrum(grid.wavelength_nm))
        for value, item in zip(got, spec.band_table(), strict=True):
            r = np.exp(-math.log(2) * np.abs(2 * (fine - item.center_nm) / item.fwhm_nm) ** 8)
            expected = float((r * spectrum(fine)).sum() / r.sum())
            assert value == pytest.approx(expected, abs=2e-4, rel=0)


# ESA Earth Online, WorldView Legion (read 2026-12-22): band edges, nm.
LEGION_EDGES = {
    "pan": (450, 800),
    "coastal": (400, 450),
    "blue": (450, 510),
    "green": (510, 580),
    "yellow": (585, 625),
    "red": (630, 690),
    "red_edge_1": (695, 715),
    "red_edge_2": (730, 750),
    "nir": (770, 895),
}


def test_legion_published_figures() -> None:
    spec = sensor("worldview_legion")
    assert isinstance(spec.bands, BandList)
    edges = {
        b.id: (b.center_nm - b.fwhm_nm / 2, b.center_nm + b.fwhm_nm / 2) for b in spec.bands.items
    }
    assert edges == LEGION_EDGES
    assert spec.camera.type == "gsd"
    assert spec.camera.gsd_m == 0.34
    assert {b.native_gsd_m for b in spec.bands.items} == {None, 1.36}
    assert spec.platform.altitude_m == 518_000
    assert spec.detector.bit_depth == 11
    assert spec.optics.aperture_diameter_mm is None


def test_seeing_published_figures() -> None:
    """230 mm, 1550 mm and 3.2 um at 500 km give the published 1.03 m."""
    spec = sensor("safran_seeing230_ident")
    assert spec.optics.aperture_diameter_mm == 230
    assert spec.platform.altitude_m == 500_000
    assert spec.camera.type == "gsd"
    assert spec.camera.gsd_m == pytest.approx(500_000 * 3.2e-6 / 1.55, abs=0.005, rel=0)
    table = spec.band_table()
    assert len(table) == 8
    pan = table[band(spec, "pan")]
    assert (pan.center_nm - pan.fwhm_nm / 2, pan.center_nm + pan.fwhm_nm / 2) == (500, 750)
    assert all(b.center_nm - b.fwhm_nm / 2 > 450 for b in table)
    assert all(b.center_nm + b.fwhm_nm / 2 < 900 for b in table)


def _detect(preset: str) -> tuple[SensorSpec, np.ndarray]:
    spec = sensor(preset)
    grid = SpectralGrid(np.arange(400.0, 1000.5, 1.0))
    params = detector_parameters_from_spec(spec)
    flat = np.full((1, grid.wavelength_nm.size), REFERENCE_RADIANCE)
    electrons = signal_electrons(flat, grid, band_set_from_spec(spec, grid), params)
    return spec, electrons


@pytest.mark.parametrize("preset", [*DRAGONETTES, "safran_seeing230_ident"])
def test_radiance_to_dn_and_back(preset: str) -> None:
    """A flat radiance comes back within half a DN of quantisation (noise off), unsaturated."""
    spec, electrons = _detect(preset)
    grid = SpectralGrid(np.arange(400.0, 1000.5, 1.0))
    params = detector_parameters_from_spec(spec)
    found = calibration(grid, band_set_from_spec(spec, grid), params)
    dn = electrons_to_dn(electrons + params.dark_electrons, params)
    assert dn.max() < params.max_dn
    assert dn.min() > params.bias_dn + 10
    per_radiance = electrons / REFERENCE_RADIANCE  # electrons per unit radiance, per band
    half_dn = 0.5 * params.gain_electrons_per_dn / per_radiance
    back = radiance_from_dn(dn, found)
    assert np.all(np.abs(back - REFERENCE_RADIANCE) <= 1.02 * half_dn + 1e-3 * REFERENCE_RADIANCE)


@pytest.mark.parametrize("number", range(1, 6))
def test_dragonette_mean_snr_at_the_assumed_radiance(number: int) -> None:
    """The fitted time reproduces the published mean SNR, within 0.5 (the time has 4 digits).

    The signal is checked against the electron equation written out here, for one band. Per-band
    SNR is not Wyvern's: its file has 55 to 108 for Dragonette-1, this model 65 to 115.
    """
    preset = DRAGONETTES[number - 1]
    spec, electrons = _detect(preset)
    params = detector_parameters_from_spec(spec)
    snr = analytic_snr(electrons, params).snr
    assert snr.mean() == pytest.approx(MEAN_SNR[number - 1], abs=0.5, rel=0)

    item = spec.band_table()[0]
    assert item.response is not None
    w = np.arange(400.0, 1000.0005, 0.01)
    r = np.interp(w, item.response.wavelength_nm, item.response.relative_response, 0, 0)
    area_m2 = math.pi * (0.095 / 2) ** 2
    solid_angle_sr = (5.3 / ALTITUDE_M[number - 1]) ** 2
    photons = REFERENCE_RADIANCE * float((r * w * 1e-9).sum() * 0.01) / (H_J_S * C_M_S)
    expected = spec.detector.integration_time_s * 0.7 * 0.9 * area_m2 * solid_angle_sr * photons
    assert electrons[0, 0] == pytest.approx(expected, rel=1e-4, abs=0)


def test_tables_reproduce_the_published_files() -> None:
    """Every published 1 nm sample within 5e-6 of the peak (plus 6-decimal rounding)."""
    directory = os.environ.get("ORSS_WYVERN_RSR_DIR")
    if not directory:
        pytest.skip("set ORSS_WYVERN_RSR_DIR to the directory of Wyvern's curve files")
    sums = (
        "89cdeb3298c861eb",
        "325979d23db93bb3",
        "9cbf472c2c883eb2",
        "f79a7c7887a1e127",
        "6cdc83ddcf64766b",
    )
    for number, preset in enumerate(DRAGONETTES, start=1):
        data = (Path(directory) / f"drag_00{number}_rsr_curve.csv").read_bytes()
        assert hashlib.sha256(data).hexdigest().startswith(sums[number - 1])
        rows = list(csv.reader(data.decode().splitlines()))
        table = np.array(rows[1:], dtype=float)
        for column, name in enumerate(rows[0][1:], start=1):
            item = sensor(preset).band_table()[band(sensor(preset), f"b{name}")]
            assert item.response is not None
            got = np.interp(
                table[:, 0] * 1000, item.response.wavelength_nm, item.response.relative_response
            )
            assert np.abs(got - table[:, column]).max() <= 6e-6


@pytest.mark.parametrize("preset", ["worldview_legion", "safran_seeing230_ident"])
def test_true_colour_is_not_the_panchromatic_band(preset: str) -> None:
    """The pan band, centred at 625 nm and reaching into the near infrared, is not shown as red."""
    table = sensor(preset).band_table()
    chosen = true_colour_bands([b.center_nm for b in table], [b.fwhm_nm for b in table])
    assert chosen is not None
    assert [table[i].id for i in chosen] == ["red", "green", "blue"]


# WP-2.13e, after review: the validator of tabulated responses, the blur figures and the CLI.
_TABLE = {"wavelength_nm": [500.0, 550.0, 600.0], "relative_response": [0.0, 1.0, 0.0]}


def _document(table: dict[str, object], **band: object) -> dict[str, object]:
    item = {"id": "b", "center_nm": 550.0, "fwhm_nm": 50.0, "response": table, **band}
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {"type": "list", "items": [item]},
        "camera": {"type": "gsd", "gsd_m": 5, "swath_m": 100},
        "platform": {"altitude_m": 500000},
    }


@pytest.mark.parametrize(
    ("table", "band", "field", "message"),
    [
        ({"relative_response": [0.0, 1.0]}, {}, "relative_response", "one value per wavelength"),
        ({"wavelength_nm": [500.0, 500.0, 600.0]}, {}, "wavelength_nm", "strictly increasing"),
        ({"wavelength_nm": [50.0, 550.0, 600.0]}, {}, "wavelength_nm", "between 100 and"),
        ({"relative_response": [0.0, -1.0, 0.0]}, {}, "relative_response", "0 or more"),
        ({"relative_response": [0.0, 0.0, 0.0]}, {}, "relative_response", "somewhere above 0"),
        ({"relative_response": [0.0, 1e308, 0.0]}, {}, "relative_response", "at most 1e+06"),
        ({"relative_response": [1.0, 1.0, 0.0]}, {}, "relative_response", "below half"),
        ({}, {"shape": {"type": "gaussian"}}, "shape", "must be left out"),
        ({}, {"center_nm": 580.0}, "center_nm", "half-maximum midpoint"),
        ({}, {"fwhm_nm": 70.0}, "fwhm_nm", "full width at half maximum"),
    ],
)
def test_tabulated_response_messages(
    table: dict[str, object], band: dict[str, object], field: str, message: str
) -> None:
    with pytest.raises(SpecValidationError) as caught:
        load_text(
            json.dumps(_document({**_TABLE, **table}, **band)).encode(), kind="sensor", source="x"
        )
    found = [i for i in caught.value.issues if message in i.message]
    assert found, [i.message for i in caught.value.issues]
    assert field in found[0].path


@pytest.mark.parametrize("peak", [1e-300, 1.0, 1e6])
def test_scale_of_a_table_does_not_matter(peak: float) -> None:
    """Sizes from tiny to the largest allowed give the same support and coverage."""
    item = load_text(
        json.dumps(_document({**_TABLE, "relative_response": [0.0, peak, 0.0]})).encode(),
        kind="sensor",
        source="x",
    )
    assert isinstance(item, SensorSpec)
    response = item.band_table()[0].response
    assert response is not None
    assert response.coverage(500, 550) == pytest.approx(0.5, abs=1e-12, rel=0)
    assert item.band_table()[0].support_nm() == pytest.approx((500, 600), abs=0.2, rel=0)


@pytest.mark.parametrize("number", range(1, 6))
def test_dragonette_blur_is_a_system_fwhm_of_2_8_pixels(number: int) -> None:
    """The square pixel convolved with the Gaussian, computed with erf, is 2.8 pixels wide."""
    blur = sensor(DRAGONETTES[number - 1]).optics.blur
    assert blur is not None
    assert blur.type == "parts"
    s = blur.gaussian_px * math.sqrt(2)

    def psf(x: float) -> float:
        return math.erf((x + 0.5) / s) - math.erf((x - 0.5) / s)

    assert psf(1.39) > psf(0) / 2 > psf(1.41)


def test_published_and_derived_mtfs() -> None:
    legion, seeing = sensor("worldview_legion").optics, sensor("safran_seeing230_ident").optics
    assert legion.blur is not None
    assert legion.blur.type == "mtf_at_nyquist"
    assert seeing.blur is not None
    assert seeing.blur.type == "mtf_at_nyquist"
    pan = legion.blur.bands["pan"]
    assert pan is not None
    assert pan.across_track == pan.along_track == 0.095
    pixel = 2 / math.pi
    assert legion.blur.across_track == pytest.approx(
        pixel * (0.095 / pixel) ** (1 / 16), abs=0.006, rel=0
    )
    seen = seeing.blur.bands["pan"]
    assert seen is not None
    assert (seen.across_track, seen.along_track) == (0.11, 0.07)


def test_cli_lists_presets_as_text_and_json() -> None:
    text = CliRunner().invoke(app, ["presets"])
    assert text.exit_code == 0
    assert "sensor  wyvern_dragonette_001" in text.output
    assert "atmosphere  none" in text.output
    found = json.loads(CliRunner().invoke(app, ["presets", "--json"]).output)
    assert {"kind": "sensor", "id": "safran_seeing230_ident"} in found
