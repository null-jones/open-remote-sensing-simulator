"""Sensor presets (WP-1.2 AC10).

The band tables below are typed in from the cited primary sources, independently of the preset
files, so a transcription error in either one fails the test.
"""

from importlib import resources

import pytest

from orss.errors import SpecValidationError
from orss.instrument.spec import Band, BandList, SensorSpec
from orss.services.specs.codes import IssueCode
from orss.services.specs.presets import list_presets, load_preset

# ESA SentiWiki, S2 Mission, Spectral Resolution, Table 3 (S2A, S2B) and Table 4 (S2C):
# (equivalent wavelength nm, bandwidth nm) for bands 1, 2, 3, 4, 5, 6, 7, 8, 8a, 9, 10, 11, 12.
SENTINEL2 = {
    "sentinel2a_msi": [
        (442.7, 21),
        (492.7, 65),
        (559.9, 35),
        (664.6, 31),
        (704.1, 15),
        (740.5, 13),
        (782.8, 19),
        (832.8, 118),
        (864.7, 20),
        (945.1, 20),
        (1373.5, 29),
        (1613.7, 89),
        (2202.4, 180),
    ],
    "sentinel2b_msi": [
        (442.3, 20),
        (492.3, 65),
        (559.0, 35),
        (664.9, 31),
        (703.8, 14),
        (739.1, 14),
        (779.7, 20),
        (832.9, 115),
        (864.0, 21),
        (943.2, 19),
        (1376.9, 29),
        (1610.4, 93),
        (2185.7, 181),
    ],
    "sentinel2c_msi": [
        (444.2, 20),
        (489.1, 65),
        (560.6, 35),
        (666.5, 31),
        (707.1, 16),
        (741.1, 16),
        (784.7, 20),
        (834.6, 114),
        (865.6, 20),
        (947.2, 20),
        (1372.2, 33),
        (1612.0, 90),
        (2191.3, 181),
    ],
}
SENTINEL2_IDS = [
    "b01",
    "b02",
    "b03",
    "b04",
    "b05",
    "b06",
    "b07",
    "b08",
    "b8a",
    "b09",
    "b10",
    "b11",
    "b12",
]

# Barsi et al. (2014), Remote Sensing 6(10):10232, Table 4: lower and upper FWHM band edges (nm).
OLI_EDGES = {
    "b01": (435.0, 451.0),
    "b02": (452.0, 512.1),
    "b03": (532.7, 590.1),
    "b04": (635.9, 673.3),
    "b05": (850.5, 878.8),
    "b06": (1566.5, 1651.2),
    "b07": (2107.4, 2294.1),
    "b08": (503.3, 675.7),
    "b09": (1363.2, 1383.6),
}

EXPECTED = {
    "generic_vnir_swir_10nm",
    "landsat8_oli",
    "sentinel2a_msi",
    "sentinel2b_msi",
    "sentinel2c_msi",
}


def preset_text(preset_id: str) -> str:
    """The preset file with comment markers removed and whitespace collapsed."""
    path = resources.files("orss.instrument.spec").joinpath("presets", f"{preset_id}.yaml")
    return " ".join(path.read_text("utf-8").replace("#", " ").split())


def test_required_presets_exist() -> None:
    """WP-1.2 AC10: Sentinel-2 MSI, Landsat 8/9 OLI and a generic 10 nm VNIR-SWIR spectrometer."""
    assert set(list_presets("sensor")) == EXPECTED


@pytest.mark.parametrize("preset_id", sorted(EXPECTED))
def test_preset_validates_and_cites_its_source(preset_id: str) -> None:
    """WP-1.2 AC10: every preset is a valid sensor document that cites its source in the file."""
    spec = load_preset("sensor", preset_id)
    assert isinstance(spec, SensorSpec)
    assert spec.metadata.name
    assert spec.metadata.references
    text = preset_text(preset_id)
    if preset_id.startswith("generic"):
        assert "no external source" in text
    else:
        assert all("http" in ref for ref in spec.metadata.references)
        assert "NOT the measured spectral response functions" in text
        assert "approximat" in (spec.metadata.description or "")


@pytest.mark.parametrize("preset_id", sorted(SENTINEL2))
def test_sentinel2_bands_match_esa_table(preset_id: str) -> None:
    """WP-1.2 AC10: Sentinel-2 centres and widths equal ESA's published values."""
    spec = load_preset("sensor", preset_id)
    assert isinstance(spec, SensorSpec)
    assert isinstance(spec.bands, BandList)
    got = [(b.id, b.center_nm, b.fwhm_nm) for b in spec.bands.items]
    expected = [(i, c, w) for i, (c, w) in zip(SENTINEL2_IDS, SENTINEL2[preset_id], strict=True)]
    assert got == expected
    assert spec.detector.bit_depth == 12
    assert spec.platform.altitude_m == 786_000


def test_landsat_bands_match_barsi_edges() -> None:
    """WP-1.2 AC10: Landsat 8 OLI Gaussian centre = FWHM-edge midpoint, FWHM = edge width."""
    spec = load_preset("sensor", "landsat8_oli")
    assert isinstance(spec, SensorSpec)
    assert isinstance(spec.bands, BandList)
    assert [b.id for b in spec.bands.items] == list(OLI_EDGES)
    for band in spec.bands.items:
        low, high = OLI_EDGES[band.id]
        assert band.center_nm == pytest.approx((low + high) / 2, abs=1e-9)
        assert band.fwhm_nm == pytest.approx(high - low, abs=1e-9)
    assert spec.platform.altitude_m == 705_000


def test_generic_spectrometer() -> None:
    """WP-1.2 AC10: 10 nm bands with 10 nm FWHM covering 400 to 2500 nm."""
    spec = load_preset("sensor", "generic_vnir_swir_10nm")
    assert isinstance(spec, SensorSpec)
    table = spec.band_table()
    assert table is not None
    assert len(table) == 211
    assert (table[0], table[-1]) == (Band("b001", 400.0, 10.0), Band("b211", 2500.0, 10.0))


def test_unknown_preset() -> None:
    """WP-1.2: an unknown or malformed preset id is reference_not_found, listing what exists."""
    for bad in ("sentinel3_olci", "../sentinel2a_msi", "Sentinel2A_MSI", "x" * 500):
        with pytest.raises(SpecValidationError) as caught:
            load_preset("sensor", bad)
        (issue,) = caught.value.issues
        assert issue.code == IssueCode.REFERENCE_NOT_FOUND
        assert "'landsat8_oli'" in issue.message
    with pytest.raises(ValueError, match="preset kind"):
        list_presets("scene")  # type: ignore[arg-type]
