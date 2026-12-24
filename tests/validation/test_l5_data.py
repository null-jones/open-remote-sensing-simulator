"""WP-2.16a: the data of the comparison with Sentinel-2. Made-up files and a local server only,
except the one test marked ``external`` on a real Gobabeb band."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from validation.l5 import crops, fetch, jp2, metadata, prepare

from orss._net import LOCAL_ONLY
from orss.geo.frames import to_utm

ROOT = Path(__file__).resolve().parents[2]
SIZE = {10: 120, 20: 60, 60: 20}


def jp2_bytes(values: np.ndarray, depth: int) -> bytes:
    """A lossless JPEG 2000 that says it holds ``depth`` bits and decodes to ``values``.

    Pillow writes only 8 or 16 bits. A 16-bit file of ``values + 2**15 - 2**(depth - 1)`` codes
    ``values - 2**(depth - 1)`` after the DC level shift of 16 bits (ISO/IEC 15444-1 G.1), which
    a header saying ``depth`` shifts back to ``values``.
    """
    stored = values.astype(np.int64) + (1 << 15) - (1 << (depth - 1))
    buffer = io.BytesIO()
    Image.fromarray(stored.astype(np.uint16)).save(buffer, "JPEG2000", irreversible=False)
    data = bytearray(buffer.getvalue())
    siz = data.index(b"\xff\x4f\xff\x51")
    data[siz + 42] = depth - 1  # Ssiz of the one component
    ihdr = data.index(b"ihdr")
    data[ihdr + 14] = depth - 1  # BPC
    return bytes(data)


def ramp(shape: tuple[int, int], top: int) -> np.ndarray:
    n = shape[0] * shape[1]
    values = np.rint(np.linspace(0, top, n)).astype(np.uint16).reshape(shape)
    values.flat[[1, -2]] = [1, top - 1]
    return values


# ---------------------------------------------------------------- the reader


@pytest.mark.parametrize("depth", [12, 15, 16])
def test_a_band_of_any_depth_reads_exactly(tmp_path: Path, depth: int) -> None:
    """WP-2.16a 1: a made-up 15-bit file reads exactly, 0 to 32767, ends and a ramp."""
    values = ramp((64, 96), (1 << depth) - 1)
    path = tmp_path / "band.jp2"
    path.write_bytes(jp2_bytes(values, depth))
    assert jp2.read_header(path) == jp2.Header(96, 64, depth)
    np.testing.assert_array_equal(jp2.read_digital_numbers(path), values)
    assert values.min() == 0
    assert values.max() == (1 << depth) - 1


def test_pillow_stretches_a_15_bit_file(tmp_path: Path) -> None:
    """WP-2.16a 1: the trap the reader undoes. If this fails, Pillow changed."""
    path = tmp_path / "band.jp2"
    path.write_bytes(jp2_bytes(ramp((64, 64), 32767), 15))
    with Image.open(path) as image:
        assert np.asarray(image).max() == 65534


def test_a_decoder_that_stopped_stretching_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.16a 1: values with the low bit set mean the shift assumption no longer holds."""
    path = tmp_path / "band.jp2"
    path.write_bytes(jp2_bytes(ramp((64, 64), 32767), 15))

    class Unstretched:
        def __init__(self, _: Path) -> None: ...

        def __enter__(self) -> np.ndarray:
            return ramp((64, 64), 32767)

        def __exit__(self, *_: object) -> None: ...

    monkeypatch.setattr(jp2.Jpeg2KImagePlugin, "Jpeg2KImageFile", Unstretched)
    with pytest.raises(jp2.Jp2Error, match="no longer stretches"):
        jp2.read_digital_numbers(path)


def test_offset_quantification_and_no_data(tmp_path: Path) -> None:
    """WP-2.16a 1: (DN + offset) / quantification with the metadata's values; DN 0 is NaN."""
    dn = np.array([0, 1, 1000, 3500, 32767], dtype=np.uint16)
    got = jp2.to_reflectance(dn, offset=-1000, quantification=10000)
    assert np.isnan(got[0])
    np.testing.assert_allclose(got[1:], [-0.0999, 0.0, 0.25, 3.1767], rtol=1e-15, atol=1e-15)
    with pytest.raises(ValueError, match="quantification"):
        jp2.to_reflectance(dn, offset=0, quantification=0)


def test_files_that_are_not_bands_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.jp2"
    path.write_bytes(b"not a codestream")
    with pytest.raises(jp2.Jp2Error, match="header"):
        jp2.read_header(path)
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, "JPEG2000")
    path.write_bytes(buffer.getvalue())
    with pytest.raises(jp2.Jp2Error, match="components"):
        jp2.read_header(path)
    big = bytearray(jp2_bytes(ramp((64, 64), 32767), 15))
    siz = big.index(b"\xff\x4f\xff\x51")
    struct.pack_into(">II", big, siz + 8, 20000, 20000)
    path.write_bytes(bytes(big))
    with pytest.raises(jp2.Jp2Error, match="at most"):
        jp2.read_digital_numbers(path)


def test_the_utrecht_bands_are_sealed(tmp_path: Path) -> None:
    """WP-2.16a 4: nobody reads a band of the Utrecht picture."""
    path = tmp_path / "T31UFT_20250612T103701_B04.jp2"
    path.write_bytes(jp2_bytes(ramp((64, 64), 32767), 15))
    with pytest.raises(jp2.SealedImageError):
        jp2.read_digital_numbers(path)


# ---------------------------------------------------------------- the metadata


def _grid(rows: list[list[str]]) -> str:
    return "".join(f"<VALUES>{' '.join(row)}</VALUES>" for row in rows)


def _angles(zenith: list[list[str]], azimuth: list[list[str]]) -> str:
    step = '<COL_STEP unit="m">5000</COL_STEP><ROW_STEP unit="m">5000</ROW_STEP>'
    return (
        f"<Zenith>{step}<Values_List>{_grid(zenith)}</Values_List></Zenith>"
        f"<Azimuth>{step}<Values_List>{_grid(azimuth)}</Values_List></Azimuth>"
    )


def tile_xml(ulx: float, uly: float, epsg: int = 32733) -> str:
    sizes = "".join(
        f'<Size resolution="{r}"><NROWS>{SIZE[r]}</NROWS><NCOLS>{SIZE[r]}</NCOLS></Size>'
        for r in SIZE
    )
    positions = "".join(
        f'<Geoposition resolution="{r}"><ULX>{ulx}</ULX><ULY>{uly}</ULY>'
        f"<XDIM>{r}</XDIM><YDIM>-{r}</YDIM></Geoposition>"
        for r in SIZE
    )
    sun = _angles([["50", "52"], ["54", "56"]], [["358", "2"], ["358", "2"]])
    view = _angles([["3", "5"], ["7", "NaN"]], [["100", "100"], ["100", "NaN"]])
    detectors = f'<Viewing_Incidence_Angles_Grids bandId="1" detectorId="7">{view}'
    detectors += "</Viewing_Incidence_Angles_Grids>"
    return (
        '<?xml version="1.0"?><n1:T xmlns:n1="urn:x"><SENSING_TIME>2022-06-08T09:17:12Z'
        f"</SENSING_TIME><HORIZONTAL_CS_CODE>EPSG:{epsg}</HORIZONTAL_CS_CODE>"
        f"<Tile_Geocoding>{sizes}{positions}</Tile_Geocoding>"
        f"<Sun_Angles_Grid>{sun}</Sun_Angles_Grid>{detectors}</n1:T>"
    )


def product_xml() -> str:
    entries = ""
    for i, band in ((1, "B2"), (3, "B4")):
        entries += (
            f'<Spectral_Information bandId="{i}" physicalBand="{band}"><RESOLUTION>10'
            "</RESOLUTION><Wavelength><MIN>460</MIN><MAX>463</MAX></Wavelength>"
            "<Spectral_Response><STEP>1</STEP><VALUES>0.1 0.9 1.0 0.2</VALUES>"
            "</Spectral_Response></Spectral_Information>"
        )
    offsets = "".join(f'<RADIO_ADD_OFFSET band_id="{i}">-1000</RADIO_ADD_OFFSET>' for i in (1, 3))
    solar = '<SOLAR_IRRADIANCE bandId="1">1959.75</SOLAR_IRRADIANCE>'
    return (
        '<?xml version="1.0"?><P><QUANTIFICATION_VALUE>10000</QUANTIFICATION_VALUE>'
        f"<SPACECRAFT_NAME>Sentinel-2X</SPACECRAFT_NAME>"
        f"{offsets}<U>0.97</U>{solar}{entries}</P>"
    )


def test_metadata_give_georeference_angles_and_responses(tmp_path: Path) -> None:
    """WP-2.16a 2: grid, angles per band and detector on 5 km, responses at 1 nm."""
    (tmp_path / "MTD_TL.xml").write_text(tile_xml(600000, 5800020), "utf-8")
    (tmp_path / "MTD_MSIL1C.xml").write_text(product_xml(), "utf-8")
    tile = metadata.read_tile(tmp_path / "MTD_TL.xml")
    assert tile.epsg == 32733
    assert tile.grids[20] == metadata.TileGrid(600000, 5800020, 20, 60, 60)
    assert list(tile.view) == ["B02"]
    assert list(tile.view["B02"]) == [7]
    zenith, azimuth = tile.sun.at(2500.0, 2500.0)
    assert zenith == pytest.approx(53.0, abs=1e-9)
    assert azimuth == pytest.approx(0.0, abs=1e-6)  # 358 and 2 average to north, not to 180
    # one node of the view grid is NaN: the other three are weighted alone
    zenith, azimuth = tile.view["B02"][7].at(2500.0, 2500.0)
    assert (zenith, azimuth) == pytest.approx((5.0, 100.0), abs=1e-9)
    with pytest.raises(metadata.MetadataError, match="outside"):
        tile.sun.at(6000.0, 0.0)
    product = metadata.read_product(tmp_path / "MTD_MSIL1C.xml")
    assert product.quantification == 10000
    assert product.offsets == {"B02": -1000, "B04": -1000}
    response = product.responses["B02"]
    np.testing.assert_array_equal(response.wavelength_nm, [460, 461, 462, 463])
    np.testing.assert_array_equal(response.response, [0.1, 0.9, 1.0, 0.2])
    assert product.earth_sun_distance_au == pytest.approx(0.97**-0.5, rel=1e-12)


@pytest.mark.parametrize(
    "text",
    [
        '<!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>',
        '<?xml version="1.0"?><!DOCTYPE x SYSTEM "file:///etc/hosts"><x/>',
        "<x><y></x>",
    ],
)
def test_xml_with_entities_or_broken_is_refused(text: str) -> None:
    """WP-2.16a 2: a safe XML reader, no entities."""
    with pytest.raises(metadata.MetadataError):
        metadata.parse_xml(text.encode())


# ---------------------------------------------------------------- windows and crops


def _made_up_tile(tmp_path: Path) -> tuple[metadata.Tile, float, float]:
    east, north, _, _ = to_utm(
        crops.MAST_LATITUDE_DEG, crops.MAST_LONGITUDE_DEG, zone=33, south=True
    )
    ulx, uly = float(east) // 60 * 60 - 600, float(north) // 60 * 60 + 660
    path = tmp_path / "tile.xml"
    path.write_text(tile_xml(ulx, uly), "utf-8")
    return metadata.read_tile(path), ulx, uly


def test_the_gobabeb_window_is_centred_on_the_mast(tmp_path: Path) -> None:
    """WP-2.16a 4: whole 60 m pixels of the product's grid, nine a side round the mast."""
    tile, ulx, uly = _made_up_tile(tmp_path)
    window = crops.gobabeb_window(tile)
    east, north = crops.mast_position_m(tile)
    assert (window.rows, window.cols) == (9, 9)
    # the mast is inside the middle pixel
    assert window.west_m + 4 * 60 <= east < window.west_m + 5 * 60
    assert window.north_m - 5 * 60 < north <= window.north_m - 4 * 60
    rows, cols = window.offsets(tile, 10)
    assert rows.stop - rows.start == cols.stop - cols.start == 54
    with pytest.raises(crops.CropError, match="leaves"):
        crops.Window(ulx, uly, 100, 1).offsets(tile, 10)
    with pytest.raises(crops.CropError, match="fall"):
        crops.Window(ulx + 10, uly, 1, 1).offsets(tile, 60)


def test_crops_and_detector_footprints_are_cut_from_made_up_files(tmp_path: Path) -> None:
    """WP-2.16a 2 and 4: the digital numbers and the detector numbers of the window."""
    tile, _, _ = _made_up_tile(tmp_path)
    window = crops.gobabeb_window(tile)
    values = ramp((120, 120), 32767)
    mask = np.full((120, 120), 7, dtype=np.uint16)
    mask[:, 60:] = 8
    (tmp_path / "B02.jp2").write_bytes(jp2_bytes(values, 15))
    (tmp_path / "MSK.jp2").write_bytes(jp2_bytes(mask, 8))
    cutter = crops.Cutter(tile, {"gobabeb": window})
    cutter.add(tmp_path / "B02.jp2", band="B02", resolution_m=10, mask=False)
    cutter.add(tmp_path / "MSK.jp2", band="B02", resolution_m=10, mask=True)
    sums = cutter.write(tmp_path / "out")
    path = tmp_path / "out" / "gobabeb.json"
    assert sums == {"gobabeb": hashlib.sha256(path.read_bytes()).hexdigest()}
    crop = crops.read_crop(path)
    rows, cols = window.offsets(tile, 10)
    np.testing.assert_array_equal(crop["bands"]["B02"]["values"], values[rows, cols])
    np.testing.assert_array_equal(crop["detectors"]["B02"]["values"], mask[rows, cols])
    assert "contains modified Copernicus Sentinel data 2022" in crop["credit"]


def test_the_nine_pixels_round_a_point(tmp_path: Path) -> None:
    values = np.arange(54 * 54, dtype=np.float64).reshape(54, 54)
    mean, spread = crops.block_mean_60m(values, 10, 4, 4)
    part = values[18:36, 18:36]
    assert mean == pytest.approx(part.mean(), rel=1e-12)
    assert spread == pytest.approx(part.reshape(3, 6, 3, 6).mean((1, 3)).std(ddof=1), rel=1e-12)
    with pytest.raises(crops.CropError):
        crops.block_mean_60m(values, 10, 0, 4)


@pytest.mark.parametrize("name", ["utrecht_study", "utrecht_water"])
def test_a_utrecht_crop_is_written_but_never_read(tmp_path: Path, name: str) -> None:
    """WP-2.16a 4: sealed; decided by the content, not by the file's name."""
    tile, _, _ = _made_up_tile(tmp_path)
    (tmp_path / "B02.jp2").write_bytes(jp2_bytes(ramp((120, 120), 32767), 15))
    cutter = crops.Cutter(tile, {name: crops.gobabeb_window(tile)})
    cutter.add(tmp_path / "B02.jp2", band="B02", resolution_m=10, mask=False)
    cutter.write(tmp_path)
    renamed = tmp_path / "renamed.json"
    (tmp_path / f"{name}.json").rename(renamed)
    with pytest.raises(jp2.SealedImageError):
        crops.read_crop(renamed)


def test_the_utrecht_windows_are_whole_pixels_that_hold_the_areas(tmp_path: Path) -> None:
    """WP-2.16a 4: the study area of step B and the box of the dark water."""
    path = tmp_path / "tile.xml"
    ulx, uly = 600000.0, 5900040.0
    path.write_text(tile_xml(ulx, uly, 32631), "utf-8")
    windows = crops.utrecht_windows(metadata.read_tile(path))
    study = windows["utrecht_study"]
    assert (study.rows, study.cols) == (42, 42)
    assert (study.west_m, study.north_m) == (644760, 5777520)
    water = windows["utrecht_water"]
    assert (water.west_m - ulx) % 60 == (uly - water.north_m) % 60 == 0
    east, north, _, _ = to_utm(52.144, 5.084, zone=31, south=False)
    assert water.west_m < east < water.west_m + water.cols * 60
    assert water.north_m - water.rows * 60 < north < water.north_m


# ---------------------------------------------------------------- the fetch script


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None: ...


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    folder = tmp_path / "served"
    folder.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(folder)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", folder
    finally:
        server.shutdown()
        server.server_close()


def _listed(base: str, folder: Path, name: str, data: bytes, kind: str) -> dict[str, object]:
    (folder / name).write_bytes(data)
    return {
        "site": "gobabeb",
        "name": name,
        "kind": kind,
        "url": f"{base}/{name}",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _list(tmp_path: Path, base: str, folder: Path) -> list[fetch.Entry]:
    east, north, _, _ = to_utm(
        crops.MAST_LATITUDE_DEG, crops.MAST_LONGITUDE_DEG, zone=33, south=True
    )
    tile = tile_xml(float(east) // 60 * 60 - 600, float(north) // 60 * 60 + 660)
    band = jp2_bytes(ramp((120, 120), 32767), 15)
    mask = jp2_bytes(np.full((120, 120), 7, dtype=np.uint16), 8)
    items = [
        _listed(base, folder, "MTD_TL.xml", tile.encode(), "metadata"),
        _listed(base, folder, "MTD_MSIL1C.xml", product_xml().encode(), "metadata"),
        _listed(base, folder, "T33_B02.jp2", band, "band"),
        _listed(base, folder, "MSK_DETFOO_B02.jp2", mask, "mask"),
        _listed(base, folder, "x.nc", b"mast data", "mast"),
    ]
    path = tmp_path / "list.json"
    path.write_text(json.dumps(items), "utf-8")
    return fetch.read_list(path)


def test_the_script_fetches_cuts_and_deletes_band_by_band(
    tmp_path: Path, served: tuple[str, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """WP-2.16a 3: by list, checked, cropped, band deleted; a local server only."""
    monkeypatch.setenv(LOCAL_ONLY, "1")
    base, folder = served
    entries = _list(tmp_path, base, folder)
    out = tmp_path / "out"
    sums = fetch.fetch(out, entries)
    assert list(sums) == ["gobabeb"]
    kept = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert kept == [
        "crops/gobabeb.json",
        "gobabeb/MTD_MSIL1C.xml",
        "gobabeb/MTD_TL.xml",
        "hypernets/x.nc",
    ]
    crops.read_crop(out / "crops" / "gobabeb.json")
    said = capsys.readouterr().out
    assert "T33_B02.jp2: checked, cut, deleted" in said
    # nothing said but names, checks and checksums
    assert all(line.split(":")[0].endswith((".xml", ".jp2", ".nc", ".json"))
               for line in said.splitlines())  # fmt: skip


def test_files_already_there_are_used_and_never_deleted(
    tmp_path: Path, served: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.16a 3: a checked copy is used; only what was downloaded is deleted."""
    monkeypatch.setenv(LOCAL_ONLY, "1")
    base, folder = served
    entries = _list(tmp_path, base, folder)
    have = tmp_path / "have"
    for e in entries:
        target = have / fetch._folder(e)
        target.mkdir(parents=True, exist_ok=True)
        (target / e.name).write_bytes((folder / e.name).read_bytes())
    for path in folder.iterdir():
        path.unlink()  # nothing left to download
    fetch.fetch(tmp_path / "out", entries, have=have)
    assert len(list(have.rglob("*.*"))) == len(entries)
    (have / "gobabeb" / "T33_B02.jp2").write_bytes(b"changed")
    with pytest.raises(fetch.FetchError, match="not the file"):
        fetch.fetch(tmp_path / "again", entries, have=have)


@pytest.mark.parametrize("change", ["checksum", "longer", "shorter", "gone"])
def test_a_wrong_checksum_is_refused(
    tmp_path: Path,
    served: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """WP-2.16a 3: a file that is not the listed one is deleted and not used."""
    monkeypatch.setenv(LOCAL_ONLY, "1")
    base, folder = served
    entry = fetch.Entry(**_listed(base, folder, "x.nc", b"mast data", "mast"))
    if change == "gone":
        (folder / "x.nc").unlink()
    else:
        (folder / "x.nc").write_bytes(
            {"checksum": b"mast dat!", "longer": b"mast data and more", "shorter": b"mast"}[change]
        )
    target = tmp_path / "x.nc"
    with pytest.raises(fetch.FetchError):
        fetch.download(entry, target)
    assert not target.exists()


def test_names_that_climb_out_are_refused(tmp_path: Path) -> None:
    item = {"site": "gobabeb", "name": "../x", "kind": "mast", "url": "u", "bytes": 1,
            "sha256": "0"}  # fmt: skip
    path = tmp_path / "list.json"
    path.write_text(json.dumps([item]), "utf-8")
    with pytest.raises(fetch.FetchError):
        fetch.read_list(path)


def test_the_committed_list_is_the_design_list() -> None:
    """WP-2.16a 3: the Copernicus files, the Zenodo record and the AERONET queries."""
    entries = fetch.read_list()
    bands = [e for e in entries if e.kind == "band"]
    assert len(bands) == 26
    assert len([e for e in entries if e.kind == "mask"]) == 26
    assert sum(e.kind == "metadata" for e in entries) == 4
    assert sum(e.kind == "mast" for e in entries) == 2
    assert sum(e.kind == "air" for e in entries) == 2
    for e in entries:
        assert e.url.startswith("https://")
        assert len(e.sha256) == 64
        assert e.bytes > 0
    assert all("year2=" in e.url for e in entries if e.kind == "air")
    total = sum(e.bytes for e in entries)
    assert total == pytest.approx(1.15e9, rel=0.01)


def test_the_committed_crop_list_matches_the_committed_crop() -> None:
    """WP-2.16a 4: the Utrecht crops are listed by checksum and not committed, and neither are
    the mast's band values (their licence is not settled)."""
    listed = json.loads((ROOT / "validation/l5/stored/crops.json").read_text("utf-8"))
    crop = ROOT / "validation/l5/stored/gobabeb_crop.json"
    assert hashlib.sha256(crop.read_bytes()).hexdigest() == listed["gobabeb"]
    assert set(listed) == {"gobabeb", "utrecht_study", "utrecht_water", "gobabeb_ground"}
    assert not list((ROOT / "validation").rglob("gobabeb_ground.json"))
    assert not list((ROOT / "validation/l5/stored").glob("utrecht_study*"))
    assert not list((ROOT / "validation/l5/stored").glob("utrecht_water*"))
    crops.read_crop(crop)


@pytest.mark.external
def test_a_real_gobabeb_band_reads_as_whole_plausible_numbers() -> None:
    """WP-2.16a 1: checked once on a real band. Needs data/sentinel2."""
    path = ROOT / "data/sentinel2/gobabeb/T33KWP_20220608T084559_B04.jp2"
    if not path.is_file():
        common = Path(__file__).resolve().parents[5]  # a worktree has no data of its own
        path = common / "data/sentinel2/gobabeb" / path.name
    if not path.is_file():
        pytest.skip("no Gobabeb bands")
    header = jp2.read_header(path)
    assert (header.width, header.height, header.depth) == (10980, 10980, 15)
    values = jp2.read_digital_numbers(path)  # refuses values that are not whole after the shift
    data = values[values > 0]
    assert data.max() <= 32767
    reflectance = jp2.to_reflectance(data, offset=-1000, quantification=10000)
    assert 0.05 < float(np.median(reflectance)) < 0.6


# ---------------------------------------------------------------- the one-time conversion


def _made_up_sequence() -> dict[str, object]:
    wavelength = np.arange(400.0, 500.0, 0.5)
    n = wavelength.size
    reflectance = np.stack([0.2 + 0.001 * (wavelength - 400), np.full(n, 0.3)], axis=1)
    reflectance[:, 1] = np.nan  # a flagged series
    return {
        "wavelength_nm": wavelength,
        "reflectance": reflectance,
        "u_random": np.full((n, 2), 0.02),
        "u_systematic": np.full((n, 2), 0.03),
        "correlation": np.ones((n, n)),
        "view_zenith_deg": np.array([5.0, 5.0]),
        "view_azimuth_deg": np.array([100.0, 280.0]),
    }


def test_band_values_and_uncertainties_from_a_spectrum() -> None:
    """WP-2.16a 4: the few band values with their uncertainties."""
    sequence = _made_up_sequence()
    response = np.ones(21)  # 440 to 460 nm
    got = prepare.band_of_spectrum(sequence, 0, 440.0, response)
    assert got is not None
    assert got["reflectance"] == pytest.approx(0.25, rel=1e-9)  # the line at 450 nm
    # fully correlated systematic errors do not average; independent random ones do
    assert got["u_systematic"] == pytest.approx(0.03, rel=1e-9)
    assert got["u_random"] < 0.02 / 5
    assert got["response_covered"] == pytest.approx(1.0, rel=0.03)  # a box, sampled
    assert prepare.band_of_spectrum(sequence, 0, 495.0, np.ones(21)) is None  # runs off the end


def test_the_nearest_view_skips_values_that_are_missing() -> None:
    """WP-2.16a 4: the view nearest the satellite's, by the stated azimuth or the other."""
    sequence = _made_up_sequence()
    west = prepare._vector(5.0, 275.0)
    assert prepare.nearest_series(sequence, west, pointing=False) == 0  # series 1 has no value
    reflectance = np.asarray(sequence["reflectance"]).copy()
    reflectance[:, 1] = 0.3
    sequence["reflectance"] = reflectance
    assert prepare.nearest_series(sequence, west, pointing=False) == 1
    assert prepare.nearest_series(sequence, west, pointing=True) == 0


def test_a_made_up_netcdf_and_aeronet_file_are_read(tmp_path: Path) -> None:
    """WP-2.16a 4: HDF5 scale factors and fill values; AERONET's exact wavelengths."""
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "a.nc"
    with h5py.File(path, "w") as f:
        f["wavelength"] = np.array([400.0, 401.0])
        f["reflectance"] = np.array([[0.2], [0.3]], dtype=np.float32)
        for name, value, scale in (
            ("u_rel_random_reflectance", 150, 0.01),
            ("u_rel_systematic_reflectance", 65535, 0.01),
            ("err_corr_systematic_reflectance", 100, 0.01),
            ("viewing_zenith_angle", 1785, 0.0028),
            ("viewing_azimuth_angle", 50545, 0.0055),
            ("solar_zenith_angle", 19000, 0.0028),
        ):
            shape = (2, 2) if name.startswith("err") else (2, 1) if name.startswith("u_") else (1,)
            data = f.create_dataset(name, data=np.full(shape, value))
            data.attrs["scale_factor"] = [scale]
            if name.startswith("u_"):
                data.attrs["_FillValue"] = [65535]
        f["acquisition_time"] = np.array([1.6e9])
    got = prepare.read_sequence(path)
    assert got["u_random"][0, 0] == pytest.approx(0.015, rel=1e-9)
    assert np.isnan(got["u_systematic"]).all()
    assert got["view_zenith_deg"][0] == pytest.approx(4.998, rel=1e-9)
    csv = tmp_path / "a.csv"
    names = [f"AOD_{n}nm" for n in prepare.AOD_NOMINAL]
    names += [f"Exact_Wavelengths_of_AOD(um)_{n}nm" for n in prepare.AOD_NOMINAL]
    header = ["AERONET_Site", "Time(hh:mm:ss)", *names, "440-870_Angstrom_Exponent",
              "Precipitable_Water(cm)", "Ozone(Dobson)", "Site_Elevation(m)"]  # fmt: skip
    row = ["S", "09:19:57", *["0.05"] * 7, "-999.000000", *["0.5"] * 8, "0.9", "0.93", "257",
           "405"]  # fmt: skip
    csv.write_text(
        "title\nversion\nVersion 3: AOD Level 2.0\n" + ",".join(header) + "\n" + ",".join(row),
        "utf-8",
    )
    (one,) = prepare.read_aeronet(csv, ["09:19:57"])
    assert len(one["aod"]) == 7  # a missing depth is left out
    assert one["aod"][0] == [500.0, 0.05]
    assert one["water_vapour_cm"] == 0.93
    assert one["level"] == "AOD Level 2.0"
