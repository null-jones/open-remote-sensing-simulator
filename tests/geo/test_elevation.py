"""orss.geo.read_elevation against files written by hand (tiff_writer) and by libtiff."""

import hashlib
import struct
import tracemalloc
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from orss.errors import (
    ElevationFileError,
    ElevationHashError,
    ElevationLimitError,
    InvalidGeoValueError,
    OrssError,
    ProductNotFoundError,
    UnsafePathError,
)
from orss.geo import ElevationGrid, ElevationLimits, GeographicBox, from_utm, read_elevation

from .tiff_writer import ASCII, DOUBLE, LONG, SHORT, GeoTiff, encode_block, lzw


def field(dtype: str, rows: int = 23, cols: int = 37) -> np.ndarray:
    """Heights that differ at every sample, negative ones included, exact in every type."""
    rng = np.random.default_rng(29)
    values = rng.integers(-400, 3000, (rows, cols)).astype(dtype)
    if values.dtype.kind == "f":
        values += rng.integers(0, 8, (rows, cols)).astype(dtype) / 8
    return values


def read(tmp_path: Path, spec: GeoTiff | bytes, **options: object) -> ElevationGrid:
    path = tmp_path / "dem.tif"
    path.write_bytes(spec if isinstance(spec, bytes) else spec.bytes())
    options.setdefault("elevation_unit", "m")
    return read_elevation(path, **options)  # type: ignore[arg-type]


LAYOUTS = [
    {"tile": (16, 16)},
    {"tile": (16, 32), "overviews": 2},
    {"rows_per_strip": 5},
    {"rows_per_strip": 23},
]


@pytest.mark.parametrize("layout", LAYOUTS, ids=["tiles", "overviews", "strips", "one-strip"])
@pytest.mark.parametrize("order", ["<", ">"], ids=["little", "big"])
@pytest.mark.parametrize("compression", [1, 5, 8], ids=["none", "lzw", "deflate"])
@pytest.mark.parametrize(
    ("dtype", "predictor"),
    [(d, p) for d in ("int16", "float32", "float64") for p in (1, 2, 3) if p < 3 or d != "int16"],
)
def test_every_encoding_reads_exactly(
    tmp_path: Path, dtype: str, predictor: int, compression: int, order: str, layout: dict
) -> None:
    """All sample types, predictors, compressions, byte orders and layouts, edge tiles and a
    short last strip included (the image is 23 by 37), whole and cropped. Exact equality."""
    values = field(dtype)
    spec = GeoTiff(values, order=order, compression=compression, predictor=predictor, **layout)
    grid = read(tmp_path, spec)
    assert grid.elevation_m.dtype == (np.float64 if dtype == "float64" else np.float32)
    np.testing.assert_array_equal(grid.elevation_m, values)
    # a crop of raster cells [30, 37) x [15, 23): the far corner, across block edges
    box = GeographicBox(10.0 + 30.5e-3, 50.0 - 22.5e-3, 10.0 + 36.5e-3, 50.0 - 15.5e-3)
    part = read(tmp_path, spec, crop=box)
    assert part.window == (15, 30)
    np.testing.assert_array_equal(part.elevation_m, values[15:23, 30:37])


def test_lzw_across_every_code_width_and_a_table_reset(tmp_path: Path) -> None:
    """Noise fills the 4096-entry table several times over, so codes of 9 to 12 bits and
    ClearCode in mid-stream are all met."""
    values = np.random.default_rng(3).integers(-11000, 9000, (200, 300)).astype("int16")
    grid = read(tmp_path, GeoTiff(values, compression=5, tile=(128, 128)))
    np.testing.assert_array_equal(grid.elevation_m, values)


@pytest.mark.parametrize("compression", ["tiff_lzw", "tiff_adobe_deflate"])
@pytest.mark.parametrize(("dtype", "predictor"), [("int16", 2), ("float32", 2), ("float32", 3)])
def test_files_written_by_libtiff(
    tmp_path: Path, compression: str, dtype: str, predictor: int
) -> None:
    """A second, independent writer: libtiff through Pillow, with the GeoTIFF tags added.
    Pillow has no signed 16-bit mode, so those bits are written as unsigned and the
    SampleFormat tag says signed."""
    values = field(dtype, 64, 80)
    directory = ImageFileDirectory_v2()
    for code, (type_, value) in GeoTiff(values)._geo_tags().items():
        directory.tagtype[code] = type_
        directory[code] = tuple(value)  # type: ignore[arg-type]
    directory[317] = predictor
    stored = values
    if dtype == "int16":
        stored = values.view("uint16")
        directory[339] = 2
    path = tmp_path / "libtiff.tif"
    Image.fromarray(stored).save(path, format="TIFF", compression=compression, tiffinfo=directory)
    with Image.open(path) as image:
        assert image.tag_v2.get(317, 1) == predictor  # libtiff did apply it
    grid = read_elevation(path, elevation_unit="m")
    np.testing.assert_array_equal(grid.elevation_m, values)


def test_bigtiff(tmp_path: Path) -> None:
    values = field("float32")
    grid = read(tmp_path, GeoTiff(values, big=True, compression=8, tile=(16, 16), overviews=1))
    np.testing.assert_array_equal(grid.elevation_m, values)


@pytest.mark.parametrize(("raster_type", "shift"), [(1, 0.5), (2, 0.0), (None, 0.5)])
def test_registration(tmp_path: Path, raster_type: int | None, shift: float) -> None:
    """OGC 19-008r4: PixelIsPoint puts sample (0, 0) on the tie point; PixelIsArea, the
    default, half a cell in from it."""
    spec = GeoTiff(field("int16"), raster_type=raster_type, scale=(0.002, 0.001))
    grid = read(tmp_path, spec)
    assert grid.registration == ("point" if raster_type == 2 else "area")
    assert grid.x[0] == pytest.approx(10.0 + 0.002 * shift, abs=1e-12)
    assert grid.y[0] == pytest.approx(50.0 - 0.001 * shift, abs=1e-12)
    assert grid.x[-1] == pytest.approx(10.0 + 0.002 * (36 + shift), abs=1e-12)
    assert grid.y[-1] == pytest.approx(50.0 - 0.001 * (22 + shift), abs=1e-12)


def test_tie_point_away_from_the_corner_and_model_transformation(tmp_path: Path) -> None:
    values = field("int16")
    tied = GeoTiff(values, raster_type=2, tags={33922: (DOUBLE, [3.0, 4.0, 0, 20.0, 40.0, 0])})
    grid = read(tmp_path, tied)
    assert (grid.x[3], grid.y[4]) == pytest.approx((20.0, 40.0), abs=1e-12)
    matrix = [0.001, 0, 0, 20.0, 0, -0.001, 0, 40.0, 0, 0, 0, 0, 0, 0, 0, 1]
    spec = GeoTiff(values, raster_type=2, tags={33922: None, 33550: None, 34264: (DOUBLE, matrix)})
    grid = read(tmp_path, spec)
    assert (grid.x[0], grid.y[0]) == pytest.approx((20.0, 40.0), abs=1e-12)


def test_crop_includes_one_sample_beyond_each_side(tmp_path: Path) -> None:
    """Point samples every 0.001 degrees from (10, 50): a box from x 10.0035 to 10.0062
    needs columns 3 to 7, and from y 49.9958 to 49.9971 rows 2 to 5."""
    values = field("float32")
    spec = GeoTiff(values, raster_type=2, tile=(16, 16))
    grid = read(tmp_path, spec, crop=GeographicBox(10.0035, 49.9958, 10.0062, 49.9971))
    assert grid.window == (2, 3)
    np.testing.assert_array_equal(grid.elevation_m, values[2:6, 3:8])
    # bounds exactly on samples need nothing beyond them
    exact = read(tmp_path, spec, crop=GeographicBox(10.003, 49.996, 10.006, 49.998))
    np.testing.assert_array_equal(exact.elevation_m, values[2:5, 3:7])


def test_crop_outside_the_file(tmp_path: Path) -> None:
    values = field("int16")
    spec = GeoTiff(values, raster_type=2)
    box = GeographicBox(9.99, 49.99, 10.005, 50.01)
    with pytest.raises(ElevationFileError, match="not covered"):
        read(tmp_path, spec, crop=box)
    part = read(tmp_path, spec, crop=box, require_cover=False)
    np.testing.assert_array_equal(part.elevation_m, values[:11, :6])
    with pytest.raises(ElevationFileError, match="does not overlap"):
        read(tmp_path, spec, crop=GeographicBox(30.0, 1.0, 31.0, 2.0), require_cover=False)


def test_crop_across_the_date_line(tmp_path: Path) -> None:
    values = field("int16")
    spec = GeoTiff(values, raster_type=2, origin=(179.99, 1.0))
    grid = read(tmp_path, spec, crop=GeographicBox(179.999, 0.99, -179.995, 0.995))
    np.testing.assert_array_equal(grid.elevation_m, values[5:11, 9:16])
    latitude, longitude = grid.latitude_longitude()
    assert longitude[0, 0] == pytest.approx(179.999, abs=1e-9)
    assert longitude[0, -1] == pytest.approx(-179.995, abs=1e-9)
    assert latitude[0, 0] == pytest.approx(0.995, abs=1e-12)


@pytest.mark.parametrize(
    ("code", "zone", "south", "datum"),
    [
        (32633, 33, False, "WGS 84"),
        (32755, 55, True, "WGS 84"),
        (26910, 10, False, "NAD83"),
        (6339, 10, False, "NAD83(2011)"),
        (25832, 32, False, "ETRS89"),
    ],
)
def test_utm_files(tmp_path: Path, code: int, zone: int, south: bool, datum: str) -> None:
    """A 30 m grid in UTM, cropped by a latitude and longitude box: the window holds the box
    with no more than the bulge of its edges and a sample to spare."""
    values = field("float32", 200, 200)
    north = 6_000_000.0
    spec = GeoTiff(
        values, model=1, crs=code, scale=(30.0, 30.0), origin=(497_000.0, north), raster_type=1
    )
    lat0, lon0 = from_utm(498_500.0, north - 3000.0, zone=zone, south=south)
    lat1, lon1 = from_utm(500_600.0, north - 1500.0, zone=zone, south=south)
    box = GeographicBox(float(lon0), float(lat0), float(lon1), float(lat1))
    grid = read(tmp_path, spec, crop=box)
    assert (grid.crs.zone, grid.crs.south, grid.crs.datum) == (zone, south, datum)
    assert 498_440 < grid.x[0] <= 498_500
    assert 500_600 <= grid.x[-1] < 500_660
    assert north - 3060 < grid.y[-1] <= north - 3000
    assert north - 1500 <= grid.y[0] < north - 1440
    row, col = grid.window
    rows, cols = grid.elevation_m.shape
    np.testing.assert_array_equal(grid.elevation_m, values[row : row + rows, col : col + cols])
    latitude, _ = grid.latitude_longitude()
    assert latitude[0, 0] > latitude[-1, 0]


@pytest.mark.parametrize(
    ("dtype", "nodata", "written"),
    [
        ("int16", "-32767", -32767),
        ("float32", "-9999.9", np.float32(-9999.9)),
        ("float64", "-9999.9", -9999.9),
        ("float32", "-3.4028234663852886e+38", np.finfo(np.float32).min),
        ("float32", "nan", np.nan),
        ("float32", None, np.nan),
        ("float32", "-inf", -np.inf),
        ("float32", "-1.7976931348623157e+308", -np.inf),
    ],
)
def test_missing_samples_are_nan_never_zero(
    tmp_path: Path, dtype: str, nodata: str | None, written: float
) -> None:
    values = field(dtype)
    values[4, 5] = values[-1, -1] = written
    grid = read(tmp_path, GeoTiff(values, nodata=nodata, compression=8))
    missing = np.zeros(values.shape, bool)
    missing[4, 5] = missing[-1, -1] = True
    np.testing.assert_array_equal(np.isnan(grid.elevation_m), missing)
    np.testing.assert_array_equal(grid.elevation_m[~missing], values[~missing])


def test_absent_tiles_of_a_sparse_file_are_missing(tmp_path: Path) -> None:
    values = field("float32")
    grid = read(tmp_path, GeoTiff(values, tile=(16, 16), absent_blocks=(1,)))
    assert np.isnan(grid.elevation_m[:16, 16:32]).all()
    assert np.isfinite(grid.elevation_m[16:]).all()


@pytest.mark.parametrize("bad", [np.inf, -np.inf, 1e30, -3.4e38, -32768.0, 10_001.0])
def test_impossible_elevations_are_refused(tmp_path: Path, bad: float) -> None:
    values = field("float32")
    values[0, 0] = bad
    with pytest.raises(ElevationFileError, match="outside -12000 to 10000"):
        read(tmp_path, GeoTiff(values))


def test_units_and_vertical_datum(tmp_path: Path) -> None:
    values = field("float32")
    bare = GeoTiff(values)
    with pytest.raises(ElevationFileError, match="elevation_unit"):
        read(tmp_path, bare, elevation_unit=None)
    grid = read(tmp_path, bare)
    assert (grid.vertical_datum, grid.vertical_datum_from_file) == (None, False)
    grid = read(tmp_path, bare, vertical_datum="EGM2008")
    assert (grid.vertical_datum, grid.vertical_datum_from_file) == ("EGM2008", False)
    for keys, name in (
        ({4096: 5703, 4099: 9001}, "NAVD88"),
        ({4096: 3855, 4099: 9001}, "EGM2008"),
        ({4096: 5714, 4099: 9001}, "EPSG:5714"),
        ({4097: "Local height datum", 4099: 9001}, "Local height datum"),
    ):
        grid = read(tmp_path, GeoTiff(values, keys=keys), elevation_unit=None)
        assert (grid.vertical_datum, grid.vertical_datum_from_file) == (name, True)
    item = '<GDALMetadata><Item name="UNITTYPE" sample="0" role="unittype">m</Item></GDALMetadata>'
    read(tmp_path, GeoTiff(values, tags={42112: (ASCII, item)}), elevation_unit=None)


@pytest.mark.parametrize(
    ("spec", "options", "field_name"),
    [
        ({"keys": {4099: 9002}}, {}, "VerticalUnitsGeoKey"),
        ({"keys": {4096: 6360}}, {}, "VerticalGeoKey"),
        ({"keys": {4096: 4979}}, {}, "VerticalGeoKey"),
        ({"keys": {4096: 5703}}, {"vertical_datum": "EGM2008"}, "vertical_datum"),
        ({"tags": {42112: (ASCII, '<Item role="scale">0.1</Item>')}}, {}, "GDAL_METADATA"),
        ({"tags": {42112: (ASCII, '<Item role="offset">x</Item>')}}, {}, "GDAL_METADATA"),
        ({"tags": {42112: (ASCII, '<Item role="unittype">ft</Item>')}}, {}, "GDAL_METADATA"),
        ({"crs": 27700}, {}, "GeographicTypeGeoKey"),
        ({"model": 1, "crs": 27700}, {}, "ProjectedCSTypeGeoKey"),
        ({"model": 1, "crs": 32633, "keys": {3076: 9002}}, {}, "ProjLinearUnitsGeoKey"),
        ({"keys": {2054: 9101}}, {}, "GeogAngularUnitsGeoKey"),
        ({"model": 3}, {}, "GTModelTypeGeoKey"),
        ({"raster_type": 3}, {}, "GTRasterTypeGeoKey"),
        ({"tags": {34735: None}}, {}, "GeoKeyDirectory"),
        ({"tags": {34735: (SHORT, [1, 1, 0, 9])}}, {}, "GeoKeyDirectory"),
        ({"tags": {33550: None}}, {}, "ModelTiepoint"),
        ({"tags": {33550: (DOUBLE, [0.001, -0.001, 0])}}, {}, "ModelPixelScale"),
        ({"tags": {33550: (DOUBLE, [0.001, 0.001, 2.0])}}, {}, "ModelPixelScale"),
        ({"tags": {33550: (DOUBLE, [50.0, 0.001, 0])}}, {}, "ModelPixelScale"),
        ({"tags": {33550: (DOUBLE, [1e-12, 1e-12, 0])}}, {}, "ModelPixelScale"),
        ({"tags": {33550: (DOUBLE, [float("nan"), 0.001, 0])}}, {}, "ModelTiepoint"),
        ({"origin": (1e300, 50.0)}, {}, "ModelTiepoint"),
        ({"origin": (10.0, 95.0)}, {}, "ModelTiepoint"),
        ({"model": 1, "crs": 32633, "scale": (30, 30), "origin": (9e8, 0)}, {}, "ModelTiepoint"),
        (
            {"tags": {33922: None, 33550: None, 34264: (DOUBLE, [1, 0.5] + [0] * 14)}},
            {},
            "ModelTransformation",
        ),
        ({"tags": {33922: (DOUBLE, [0.0] * 12)}}, {}, "ModelTiepoint"),
        ({"nodata": "none"}, {}, "GDAL_NODATA"),
        ({"compression": 1, "tags": {259: (SHORT, [50000])}}, {}, "Compression"),
        ({"tags": {317: (SHORT, [3])}}, {}, "Predictor"),
        ({"tags": {277: (SHORT, [3])}}, {}, "SamplesPerPixel"),
        ({"tags": {274: (SHORT, [3])}}, {}, "Orientation"),
        ({"tags": {258: (SHORT, [8])}}, {}, "BitsPerSample"),
        ({"tags": {254: (LONG, [1])}}, {}, "NewSubfileType"),
        ({"tags": {256: None}}, {}, "ImageWidth"),
        ({"tags": {256: (LONG, [0])}}, {}, "ImageWidth"),
        ({"tags": {256: (LONG, [1, 2])}}, {}, "ImageWidth"),
        ({"tags": {278: (LONG, [0])}}, {}, "TileWidth"),
        ({"tags": {273: (LONG, [8, 8])}}, {}, "file"),
    ],
)
def test_unsupported_and_absurd_files_are_refused(
    tmp_path: Path, spec: dict, options: dict, field_name: str
) -> None:
    with pytest.raises(ElevationFileError) as caught:
        read(tmp_path, GeoTiff(field("int16"), **spec), **options)
    assert caught.value.field == field_name, str(caught.value)


def test_bad_unit_argument(tmp_path: Path) -> None:
    with pytest.raises(InvalidGeoValueError, match="elevation_unit"):
        read(tmp_path, GeoTiff(field("int16")), elevation_unit="ft")


@pytest.mark.parametrize("box", [(10, 1, 11, 1), (10, 2, 11, 1), (181, 0, 11, 1), (10, -91, 11, 1)])
def test_bad_boxes(box: tuple[float, float, float, float]) -> None:
    with pytest.raises(InvalidGeoValueError):
        GeographicBox(*box)


def test_hash_is_recorded_and_checked_before_parsing(tmp_path: Path) -> None:
    data = GeoTiff(field("int16")).bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert read(tmp_path, data).sha256 == digest
    assert read(tmp_path, data, expected_sha256=digest.upper()).sha256 == digest
    with pytest.raises(ElevationHashError):
        read(tmp_path, b"not a tiff at all", expected_sha256=digest)


def test_grid_is_read_only(tmp_path: Path) -> None:
    grid = read(tmp_path, GeoTiff(field("int16")))
    with pytest.raises(ValueError, match="read-only"):
        grid.elevation_m[0, 0] = 1.0


def test_missing_files_and_symlinks(tmp_path: Path) -> None:
    with pytest.raises(ProductNotFoundError):
        read_elevation(tmp_path / "absent.tif")
    (tmp_path / "real.tif").write_bytes(GeoTiff(field("int16")).bytes())
    (tmp_path / "link.tif").symlink_to(tmp_path / "real.tif")
    with pytest.raises(UnsafePathError):
        read_elevation(tmp_path / "link.tif")


# -- hostile files ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"II*\0",
        b"II*\0\0\0\0\0",  # no image
        b"PK\x03\x04 a zip",
        b"II+\0\x04\0\0\0" + bytes(8),  # a BigTIFF with 4-byte offsets
        b"II*\0\xff\xff\xff\x7f",  # the directory is outside the file
        b"II*\0\x08\0\0\0\x05\0",  # the directory is cut short
        b"II*\0\x08\0\0\0\x01\0" + struct.pack("<HHII", 256, 99, 1, 1) + bytes(4),
    ],
)
def test_broken_files(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(ElevationFileError):
        read(tmp_path, data)


def _directory(entries: list[tuple[int, int, int, int]], next_offset: int) -> bytes:
    table = b"".join(struct.pack("<HHII", *entry) for entry in entries)
    return struct.pack("<H", len(entries)) + table + struct.pack("<I", next_offset)


def test_loops_of_directories_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ElevationFileError, match="loop"):
        read(tmp_path, b"II*\0\x08\0\0\0" + _directory([(256, 3, 1, 4)], 8))
    first = _directory([(256, 3, 1, 4)], 26)
    with pytest.raises(ElevationFileError, match="loop"):
        read(tmp_path, b"II*\0\x08\0\0\0" + first + _directory([], 8))


@pytest.mark.parametrize(
    ("body", "error", "words"),
    [
        (_directory([(256, 3, 1, 4)] * 2, 0), ElevationFileError, "twice"),
        (_directory([(270, 2, 2**31, 8)], 0), ElevationLimitError, "declares"),
        (_directory([(270, 2, 5000, 8)], 0), ElevationFileError, "outside"),
        (struct.pack("<H", 60000), ElevationLimitError, "60000 tags"),
    ],
)
def test_hostile_directories(tmp_path: Path, body: bytes, error: type, words: str) -> None:
    with pytest.raises(error, match=words):
        read(tmp_path, b"II*\0\x08\0\0\0" + body)


def test_tags_that_share_one_large_value_are_refused(tmp_path: Path) -> None:
    """300 tags pointing at the same 1 MiB: 300 MiB declared by a file of 1 MiB."""
    entries = [(40000 + i, 1, 2**20, 8) for i in range(300)]
    body = _directory(entries, 0)
    data = b"II*\0" + struct.pack("<I", 8) + body + bytes(2**20)
    with pytest.raises(ElevationLimitError, match="bringing the tags to"):
        read(tmp_path, data)


def test_too_many_images(tmp_path: Path) -> None:
    data = bytearray(b"II*\0\x08\0\0\0")
    for _ in range(70):
        data += _directory([], len(data) + 6)
    with pytest.raises(ElevationLimitError, match="more than 64"):
        read(tmp_path, bytes(data) + _directory([], 0))


def test_internal_mask_is_refused_not_ignored(tmp_path: Path) -> None:
    data = bytearray(GeoTiff(field("int16")).bytes())
    # chain a second directory marked as a transparency mask (NewSubfileType 4)
    start = struct.unpack_from("<I", data, 4)[0]
    end = start + 2 + 12 * struct.unpack_from("<H", data, start)[0]
    struct.pack_into("<I", data, end, len(data))
    data += _directory([(254, 4, 1, 4)], 0)
    with pytest.raises(ElevationFileError, match="mask"):
        read(tmp_path, bytes(data))


@pytest.mark.parametrize(
    ("tags", "error"),
    [
        # offsets and counts outside the file
        ({273: (LONG, [2**31]), 279: (LONG, [100])}, ElevationFileError),
        ({273: (LONG, [8]), 279: (LONG, [2**31])}, ElevationFileError),
        # a block larger than any sensible encoding of its samples
        ({279: (LONG, [5000])}, ElevationFileError),
        # declared sizes beyond the limits
        ({256: (LONG, [2**30]), 257: (LONG, [2**30])}, ElevationLimitError),
        (
            {322: (LONG, [2**16]), 323: (LONG, [2**16]), 324: (LONG, [8]), 325: (LONG, [8])},
            ElevationLimitError,
        ),
    ],
)
def test_declared_sizes_and_offsets(tmp_path: Path, tags: dict, error: type) -> None:
    with pytest.raises(error):
        read(tmp_path, GeoTiff(field("int16"), tags=tags))


def test_limits_are_checked_before_decoding(tmp_path: Path) -> None:
    spec = GeoTiff(field("float32"), tile=(16, 16), compression=8)
    with pytest.raises(ElevationLimitError, match="smaller area"):
        read(tmp_path, spec, limits=ElevationLimits(max_grid_bytes=100))
    with pytest.raises(ElevationLimitError, match="blocks"):
        read(tmp_path, spec, limits=ElevationLimits(max_block_bytes=100))
    with pytest.raises(ElevationLimitError, match="strips or tiles"):
        read(tmp_path, spec, limits=ElevationLimits(max_blocks=2))
    with pytest.raises(ElevationLimitError, match="the limit is"):
        read(tmp_path, spec, limits=ElevationLimits(max_file_bytes=100))


def test_oversized_block_count(tmp_path: Path) -> None:
    values = field("int16", 4, 4)
    spec = GeoTiff(values, compression=8, tags={279: (LONG, [1100])})
    with pytest.raises(ElevationLimitError, match="1100 bytes"):
        read(tmp_path, spec.bytes() + bytes(1100))


def with_one_strip(values: np.ndarray, compression: int, data: bytes) -> bytes:
    """A one-strip file whose strip is ``data``, whatever it holds."""
    tags = {273: (LONG, [0]), 279: (LONG, [len(data)])}
    spec = GeoTiff(values, compression=compression, tags=dict(tags))
    size = len(spec.bytes())
    spec.tags[273] = (LONG, [size])
    return spec.bytes() + data


@pytest.mark.parametrize("compression", [5, 8])
def test_compression_bombs_stop_at_the_declared_size(tmp_path: Path, compression: int) -> None:
    """A stream that would inflate to 4 MB or more in a strip declared as 512 bytes."""
    bomb = zlib.compress(bytes(40 * 2**20), 9) if compression == 8 else lzw(bytes(4 * 2**20))
    values = field("int16", 16, 16)
    path = tmp_path / "bomb.tif"
    path.write_bytes(with_one_strip(values, compression, bomb))
    tracemalloc.start()
    try:
        # the byte count is over twice the strip's size, so it is not even read
        with pytest.raises(ElevationLimitError):
            read_elevation(path, elevation_unit="m")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * 2**20


def test_bomb_within_the_allowed_byte_count(tmp_path: Path) -> None:
    """1 KB of deflate that holds 800 KB, in a 512-byte strip: nothing past 513 bytes is made."""
    bomb = zlib.compress(bytes(800_000), 9)
    assert len(bomb) <= 2 * 512 + 1024
    path = tmp_path / "bomb.tif"
    path.write_bytes(with_one_strip(field("int16", 16, 16), 8, bomb))
    tracemalloc.start()
    try:
        with pytest.raises(ElevationFileError, match="declared"):
            read_elevation(path, elevation_unit="m")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 400_000


@pytest.mark.parametrize("compression", [5, 8])
def test_stream_longer_than_declared(tmp_path: Path, compression: int) -> None:
    """A stream holding one row more than the strip declares: deflate is refused; LZW gives
    exactly the declared rows or is refused, never a different image."""
    values = field("int16", 8, 8)
    longer = np.concatenate([values, values[:1]])
    data = encode_block(longer, "<", 1, compression)
    path = tmp_path / "long.tif"
    path.write_bytes(with_one_strip(values, compression, data))
    if compression == 8:
        with pytest.raises(ElevationFileError, match="declared"):
            read_elevation(path, elevation_unit="m")
        return
    try:
        grid = read_elevation(path, elevation_unit="m")
    except ElevationFileError:
        return
    np.testing.assert_array_equal(grid.elevation_m, values)


@pytest.mark.parametrize("compression", [5, 8])
def test_stream_shorter_than_declared(tmp_path: Path, compression: int) -> None:
    """A complete stream of too few rows is refused, not padded with zeros."""
    values = field("int16", 8, 8)
    data = encode_block(values[:5], "<", 1, compression)
    path = tmp_path / "short.tif"
    path.write_bytes(with_one_strip(values, compression, data))
    with pytest.raises(ElevationFileError):
        read_elevation(path, elevation_unit="m")


@pytest.mark.parametrize(
    ("compression", "damage"),
    [(c, d) for c in (1, 5, 8) for d in ("half", "garbage", "short") if (c, d) != (1, "garbage")],
)
def test_truncated_and_damaged_blocks(tmp_path: Path, compression: int, damage: str) -> None:
    """(Uncompressed garbage is left out: any bytes of the right number are samples.)"""
    values = field("float32")
    block = encode_block(values, "<", 1, compression)
    if damage == "garbage":
        data = (bytes([0x5A, 0xC3]) * len(block))[: len(block)]
    else:
        data = block[: len(block) // 2 if damage == "half" else len(block) - 9]
    with pytest.raises(ElevationFileError):
        read(tmp_path, with_one_strip(values, compression, data))


def test_file_cut_off_in_mid_block(tmp_path: Path) -> None:
    content = with_one_strip(field("float32"), 1, field("float32").astype("<f4").tobytes())
    with pytest.raises(ElevationFileError, match="outside the file"):
        read(tmp_path, content[:-100])


def test_only_the_blocks_of_the_crop_are_read(tmp_path: Path) -> None:
    """Every tile but one is damaged: a crop inside that one still reads."""
    values = field("float32", 64, 64)
    spec = GeoTiff(values, compression=8, tile=(16, 16), raster_type=2)
    data = bytearray(spec.bytes())
    for index, block in enumerate(spec.blocks(values)):
        if index != 5:
            encoded = encode_block(block, "<", 1, 8)
            at = bytes(data).index(encoded)
            data[at : at + len(encoded)] = bytes(len(encoded))
    box = GeographicBox(10.018, 49.971, 10.029, 49.982)
    grid = read(tmp_path, bytes(data), crop=box)
    np.testing.assert_array_equal(grid.elevation_m, values[18:30, 18:30])


def damaged(seed: int, count: int) -> list[bytes]:
    """Valid files with a few bytes changed, mostly in the directory and its values."""
    rng = np.random.default_rng(seed)
    bases = [
        GeoTiff(field("float32"), compression=8, tile=(16, 16), predictor=3).bytes(),
        GeoTiff(field("int16"), compression=5, rows_per_strip=5, order=">").bytes(),
        GeoTiff(field("float64"), big=True, overviews=1, nodata="-9999").bytes(),
    ]
    out = []
    for number in range(count):
        data = bytearray(bases[number % len(bases)])
        for _ in range(int(rng.integers(1, 6))):
            low = 0 if rng.random() < 0.2 else max(0, len(data) - 600)
            at = int(rng.integers(low, len(data)))
            if rng.random() < 0.5:
                data[at] = int(rng.integers(0, 256))
            else:
                extreme = [b"\xff" * 4, bytes(4), b"\xff\xff\xff\x7f"][int(rng.integers(3))]
                data[at : at + 4] = extreme
        out.append(bytes(data))
    return out


def read_damaged(tmp_path: Path, seed: int, count: int) -> None:
    """Every damaged file reads or is refused with an ORSS error; nothing else escapes."""
    refused = 0
    for data in damaged(seed, count):
        try:
            read(tmp_path, data, limits=ElevationLimits(max_grid_bytes=2**20))
        except OrssError:
            refused += 1
    assert 0 < refused < count


def test_damaged_files_raise_only_orss_errors(tmp_path: Path) -> None:
    read_damaged(tmp_path, 1, 300)


@pytest.mark.exhaustive
def test_damaged_files_long_fuzz(tmp_path: Path) -> None:
    read_damaged(tmp_path, 2, 60_000)
