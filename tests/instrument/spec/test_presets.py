"""Sensor presets (WP-1.2 AC10).

The band tables below are typed in from the cited primary sources, independently of the preset
files, so a transcription error in either one fails the test.
"""

from importlib import resources

import pytest

from orss.errors import SpecValidationError
from orss.instrument.spec import BandList, SensorSpec, SuperGaussianShape
from orss.services.specs.presets import list_presets, load_preset
from orss.specs.codes import IssueCode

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

# Barsi et al. (2014), Remote Sensing 6(10):10232, Table 4: "Center Wavelength (nm)" and
# "Bandwidth (nm)" columns, read from the paper, not derived from the band edges.
OLI_TABLE4 = {
    "b01": (443.0, 16.0),
    "b02": (482.0, 60.0),
    "b03": (561.4, 57.3),
    "b04": (654.6, 37.5),
    "b05": (864.7, 28.3),
    "b06": (1608.9, 84.7),
    "b07": (2200.7, 186.7),
    "b08": (589.5, 172.4),
    "b09": (1373.4, 20.4),
}

EXPECTED = {
    "generic_vnir_swir_10nm",
    "landsat8_oli",
    "safran_seeing230_ident",
    "sentinel2a_msi",
    "sentinel2b_msi",
    "sentinel2c_msi",
    "worldview_legion",
    *(f"wyvern_dragonette_00{n}" for n in range(1, 6)),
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
    if preset_id.startswith(("wyvern", "safran", "worldview")):
        return  # test_public_presets.py says what these must say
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
    assert spec.bands.shape == SuperGaussianShape(type="super_gaussian", order=8)
    assert spec.detector.bit_depth == 12
    assert spec.platform.altitude_m == 786_000
    assert spec.optics.aperture_diameter_mm is None


def test_landsat_bands_match_barsi_table_4() -> None:
    """WP-1.2 AC10: Landsat 8 OLI centres and bandwidths are Barsi et al. Table 4's columns."""
    spec = load_preset("sensor", "landsat8_oli")
    assert isinstance(spec, SensorSpec)
    assert isinstance(spec.bands, BandList)
    assert {b.id: (b.center_nm, b.fwhm_nm) for b in spec.bands.items} == OLI_TABLE4
    assert spec.bands.shape == SuperGaussianShape(type="super_gaussian", order=8)
    assert spec.detector.bit_depth == 12
    assert spec.platform.altitude_m == 705_000


def test_presets_state_the_gaussian_bias() -> None:
    """WP-1.2 AC10: each real-sensor preset quantifies the bias of the Gaussian alternative."""
    for preset_id in ("sentinel2a_msi", "landsat8_oli"):
        spec = load_preset("sensor", preset_id)
        assert "%" in (spec.metadata.description or "")
    assert "+17%" in (load_preset("sensor", "landsat8_oli").metadata.description or "")
    assert "COPE-GSEG-EOPG-TN-15-0007" in preset_text("sentinel2a_msi")
    assert "118, 105 or 106" in preset_text("sentinel2b_msi")


def test_generic_spectrometer() -> None:
    """WP-1.2 AC10: 10 nm Gaussian bands from 400 to 2500 nm; a detector that does not saturate."""
    spec = load_preset("sensor", "generic_vnir_swir_10nm")
    assert isinstance(spec, SensorSpec)
    table = spec.band_table()
    assert len(table) == 211
    assert (table[0].id, table[0].center_nm, table[-1].center_nm, table[0].order) == (
        "b001",
        400.0,
        2500.0,
        2.0,
    )
    assert spec.detector.full_well_electrons >= 1e6
    assert "illustrative" in (spec.metadata.description or "")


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
