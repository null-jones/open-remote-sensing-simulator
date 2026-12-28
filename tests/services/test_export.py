"""WP-2.18a: a product as GeoTIFF, ENVI, labels and picture. The files are read back with
tifffile and a small ENVI reader of this test's own, and compared with the arrays written."""

import errno
import hashlib
import io
import json
import re
import tracemalloc
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from numpy.typing import NDArray
from PIL import Image

import orss.services.export as export
from orss.errors import (
    DiskSpaceError,
    InvalidProductError,
    ProductNotFoundError,
    ProductWriteError,
    UnsafePathError,
)
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    Provenance,
    ZarrLayer,
    read_zarr,
    write_zarr,
)
from orss.io.geotiff import geotiff_tags
from orss.services.export import (
    ExportRequest,
    PictureLook,
    export_download,
    export_options,
    export_product,
    export_run,
    export_size,
    show_export,
)
from orss.services.projects import Workspace

GEO_TAGS = (33550, 33922, 34264, 34735)
RADIANCE_UNIT = "W m-2 sr-1 nm-1"
PLACED = {
    "map": {
        "crs": {"epsg": 32631, "name": "WGS 84 / UTM zone 31N", "wkt": 'PROJCS["x"]'},
        "transform": [500000.0, 0.25, 0.0, 5700000.0, 0.0, -0.25],
    }
}


def cube(rows: int, cols: int, bands: int, dtype: str = "float32") -> NDArray[Any]:
    rng = np.random.default_rng(rows * 7 + cols * 5 + bands)
    if dtype == "float32":
        return rng.uniform(0.0, 1.0, (rows, cols, bands)).astype(np.float32)
    return rng.integers(0, 255, (rows, cols, bands), dtype=dtype)  # type: ignore[call-overload,no-any-return]


def centres(bands: int) -> tuple[float, ...]:
    return tuple(float(w) for w in np.linspace(400.0, 1000.0, bands))


def make_run(
    folder: Path,
    *,
    values: NDArray[Any] | None = None,
    georeference: dict[str, Any] | None = None,
    sensor: str = "Drone camera, 5 bands",
    names: tuple[str, ...] | None = None,
    nan: bool = False,
) -> tuple[Path, NDArray[Any]]:
    """A run's folder: product, quicklook and credits, written without rendering."""
    data = cube(30, 40, 5) if values is None else values
    bands = data.shape[2]
    table = BandTable(centres(bands), tuple(10.0 for _ in range(bands)), names)
    floating = data.dtype.kind == "f"
    if nan:
        data = data.copy()
        data[0, 0] = np.nan
    mask = np.zeros(data.shape[:2], dtype=np.int16)
    mask[5:9, 3:30] = 2
    mask[0, 0] = -1
    layers = (
        Layer(
            "radiance" if floating else "dn",
            data,
            LayerKind.RADIANCE if floating else LayerKind.DIGITAL_NUMBER,
            RADIANCE_UNIT if floating else "DN",
            table,
            np.nan if nan else None,
        ),
        Layer("class_mask", mask, LayerKind.MASK, "1", nodata=-1),
    )
    provenance = Provenance(
        renderer_name="test",
        renderer_version="1",
        input_documents_hash="sha256:" + "0" * 64,
        seed=1,
        extra={
            "settings": {"sensor": sensor},
            "acquisition": {"time_utc": None, "solar_zenith_deg": 50.0, "view_zenith_deg": 0.0},
            "camera": {"nadir_gsd_m": 0.25},
            "class_names": {"class_mask": {"2": "vehicle"}},
        },
    )
    folder.mkdir(parents=True, exist_ok=True)
    write_zarr(Product(layers, provenance, georeference), folder, "product.zarr")
    Image.fromarray(np.full((data.shape[0], data.shape[1], 3), 90, np.uint8)).save(
        folder / "quicklook.png"
    )
    (folder / "ATTRIBUTION.md").write_text("Credit: someone\n")
    return folder, data


def read_tiff(path: Path) -> tuple[NDArray[Any], dict[int, Any]]:
    with tifffile.TiffFile(path) as file:
        page = file.pages.first
        return page.asarray(), {tag.code: tag.value for tag in page.tags.values()}


def band_tags(xml: str) -> dict[int, dict[str, str]]:
    found: dict[int, dict[str, str]] = {}
    for item in ElementTree.fromstring(xml):  # noqa: S314 - this test's own file
        if "sample" in item.attrib:
            found.setdefault(int(item.attrib["sample"]), {})[item.attrib["name"]] = item.text or ""
    return found


def read_envi_by_hand(header: Path) -> tuple[dict[str, str], NDArray[Any]]:
    """The header's fields and the cube as (rows, cols, bands): a reader that shares nothing
    with the writer."""
    text = header.read_text()
    assert text.startswith("ENVI\n")
    fields = {
        key.strip(): value.strip()
        for key, value in re.findall(r"^([^=\n]+?) = (\{[^}]*\}|[^\n]*)", text, re.M)
    }
    rows, cols, bands = (int(fields[k]) for k in ("lines", "samples", "bands"))
    dtype = {"1": "u1", "4": "<f4", "12": "<u2"}[fields["data type"]]
    raw = np.fromfile(header.with_suffix(".img"), dtype)
    if fields["interleave"] == "bsq":
        return fields, raw.reshape(bands, rows, cols).transpose(1, 2, 0)
    assert fields["interleave"] == "bil"
    return fields, raw.reshape(rows, bands, cols).transpose(0, 2, 1)


def numbers(field: str) -> list[float]:
    return [float(v) for v in field.strip("{}").split(",")]


def test_a_geotiff_holds_the_products_values_bands_and_ground_pixel_but_no_position(
    tmp_path: Path,
) -> None:
    run, data = make_run(tmp_path / "vehicles", names=("blue", "green", "red", "edge", "nir"))
    folder, result = export_run(run, ExportRequest(), tmp_path / "out")
    assert re.fullmatch(r"vehicles_drone-camera-5-bands_sun40deg_[0-9a-f]{6}", folder.name)
    assert [f.name for f in result.files] == [f"{folder.name}_radiance.tif", "ATTRIBUTION.md"]
    values, tags = read_tiff(folder / f"{folder.name}_radiance.tif")
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, data)
    assert not set(GEO_TAGS) & set(tags), "a position was made up"
    assert "no place on the map" in tags[270]
    assert "about 25 cm of ground" in tags[270]
    bands = band_tags(tags[42112])
    assert [bands[i]["DESCRIPTION"] for i in range(5)] == ["blue", "green", "red", "edge", "nir"]
    assert [float(bands[i]["wavelength"]) for i in range(5)] == list(centres(5))
    assert {bands[i]["fwhm"] for i in range(5)} == {"10.0"}
    assert bands[0]["UNITTYPE"] == RADIANCE_UNIT
    assert any("No place on the map" in note for note in result.notes)


def test_a_placed_scene_is_placed_as_its_georeference_says(tmp_path: Path) -> None:
    run, data = make_run(tmp_path / "placed", georeference=PLACED)
    folder, result = export_run(run, ExportRequest(labels=True), tmp_path / "out")
    values, tags = read_tiff(folder / f"{folder.name}_radiance.tif")
    np.testing.assert_array_equal(values, data)
    for code, _, _, expected, _ in geotiff_tags(PLACED, *data.shape[:2]):
        assert tuple(np.atleast_1d(tags[code])) == tuple(np.atleast_1d(expected))
    _, mask_tags = read_tiff(folder / f"{folder.name}_labels_class_mask.tif")
    assert mask_tags[33550] == tags[33550]
    assert not any("No place" in note for note in result.notes)


@pytest.mark.parametrize("interleave", ["bil", "bsq"])
def test_envi_holds_the_values_wavelengths_widths_units_and_ignore_value(
    tmp_path: Path, interleave: str
) -> None:
    run, data = make_run(tmp_path / "run", nan=True)
    request = ExportRequest(format="envi", interleave=interleave)  # type: ignore[arg-type]
    folder, _ = export_run(run, request, tmp_path / "out")
    fields, values = read_envi_by_hand(folder / "radiance.hdr")
    np.testing.assert_array_equal(values[1:], data[1:])
    assert np.isnan(values[0, 0]).all()
    assert numbers(fields["wavelength"]) == list(centres(5))
    assert numbers(fields["fwhm"]) == [10.0] * 5
    assert fields["wavelength units"] == "Nanometers"
    assert fields["data ignore value"] == "nan"
    assert fields["data units"] == f"{{{RADIANCE_UNIT}}}"
    assert "map info" not in fields


def test_a_placed_scene_has_map_info_in_envi(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "run", georeference=PLACED)
    folder, _ = export_run(run, ExportRequest(format="envi"), tmp_path / "out")
    fields, _ = read_envi_by_hand(folder / "radiance.hdr")
    assert (
        fields["map info"]
        == "{UTM, 1, 1, 500000.0, 5700000.0, 0.25, 0.25, 31, North, WGS-84, units=Meters}"
    )


@pytest.mark.parametrize("bands", [1, 421])
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_one_band_and_421_bands_of_uint8_and_float32(
    tmp_path: Path, bands: int, dtype: str
) -> None:
    run, data = make_run(tmp_path / "run", values=cube(20, 24, bands, dtype))
    layer = "radiance" if dtype == "float32" else "dn"
    folder, _ = export_run(run, ExportRequest(layer=layer), tmp_path / "out")
    values, tags = read_tiff(folder / f"{folder.name}_{layer}.tif")
    assert values.dtype == data.dtype
    np.testing.assert_array_equal(values, data[:, :, 0] if bands == 1 else data)
    assert [float(b["wavelength"]) for b in band_tags(tags[42112]).values()] == list(centres(bands))
    folder, _ = export_run(
        run, ExportRequest(layer=layer, format="envi", interleave="bsq"), tmp_path / "out"
    )
    fields, values = read_envi_by_hand(folder / f"{layer}.hdr")
    np.testing.assert_array_equal(values, data)
    assert numbers(fields["wavelength"]) == list(centres(bands))


def test_labels_with_their_names_the_picture_and_the_credits(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "run")
    folder, result = export_run(
        run, ExportRequest(layer=None, labels=True, picture=True), tmp_path / "out"
    )
    stem = folder.name
    assert {f.name for f in result.files} == {
        "ATTRIBUTION.md",
        f"{stem}_labels.json",
        f"{stem}_labels_class_mask.tif",
        f"{stem}_picture.png",
    }
    mask, tags = read_tiff(folder / f"{stem}_labels_class_mask.tif")
    assert mask.dtype == np.int16
    assert (mask[6, 4], mask[0, 0], mask[20, 20]) == (2, -1, 0)
    assert tags[42113].rstrip("\0") == "-1"
    assert json.loads((folder / f"{stem}_labels.json").read_text()) == {
        "class_mask": {"2": "vehicle"}
    }
    assert (folder / f"{stem}_picture.png").read_bytes() == (run / "quicklook.png").read_bytes()
    assert (folder / "ATTRIBUTION.md").read_text() == "Credit: someone\n"


def test_the_picture_can_be_drawn_as_a_viewer_shows_it(tmp_path: Path) -> None:
    run, data = make_run(tmp_path / "run")
    look = PictureLook(bands=(2, 1, 0), lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0))
    folder, _ = export_run(
        run, ExportRequest(layer=None, picture=True, look=look), tmp_path / "out"
    )
    picture = np.asarray(Image.open(folder / f"{folder.name}_picture.png").convert("RGB"))
    assert picture.shape == (30, 40, 3)
    # linear stretch from 0 to 1, gamma 1: 255 times the value, to a rounding step
    np.testing.assert_allclose(picture[..., 0], data[..., 2] * 255, atol=1.0)


def test_an_export_never_writes_over_another(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "run")
    first, _ = export_run(run, ExportRequest(), tmp_path / "out")
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    second, _ = export_run(run, ExportRequest(format="envi"), tmp_path / "out")
    assert second.name == f"{first.name}-2"
    assert {p.name: p.read_bytes() for p in first.iterdir()} == before
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [first.name, second.name]


@pytest.mark.parametrize(
    "sensor", ["../../etc/passwd", "CON", "a" * 500, "Ünï cöde 5", 'x"<>|:*?\\y', "   ", ".."]
)
def test_hostile_names_make_plain_names_inside_the_destination(tmp_path: Path, sensor: str) -> None:
    run, _ = make_run(tmp_path / "run", sensor=sensor)
    folder, _ = export_run(run, ExportRequest(), tmp_path / "out")
    assert folder.parent == tmp_path / "out"
    assert re.fullmatch(r"[a-z0-9_-]{1,100}", folder.name), folder.name


@pytest.fixture
def project(tmp_path: Path) -> Path:
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("survey", "Survey")
    root = workspace.path("survey")
    make_run(root / "outputs" / "job-1")
    return root


def test_a_projects_export_is_named_after_it_listed_downloaded_and_contained(
    project: Path,
) -> None:
    product = "job-1~product.zarr"
    options = export_options(project, product)
    assert [(c.layer, c.bands, c.bytes) for c in options.cubes] == [("radiance", 5, 30 * 40 * 20)]
    assert options.label_layers == ("class_mask",)
    assert not options.georeferenced
    one = export_product(project, product, ExportRequest(format="geotiff"))
    assert one.path == f"outputs/exports/{one.export_id}"
    assert one.export_id.startswith("survey_drone-camera-5-bands_sun40deg")
    name, file, stream = export_download(project, one.export_id)
    assert name == one.download_name == f"{one.export_id}.zip"
    assert file is None  # the credits make it two files
    assert stream is not None
    with zipfile.ZipFile(io.BytesIO(b"".join(stream))) as archive:
        assert sorted(archive.namelist()) == sorted(f"{one.export_id}/{f.name}" for f in one.files)
        member = f"{one.export_id}/{one.export_id}_radiance.tif"
        assert (
            archive.read(member)
            == (project / one.path / f"{one.export_id}_radiance.tif").read_bytes()
        )
    alone = export_product(project, product, ExportRequest(layer=None, picture=True))
    (project / alone.path / "ATTRIBUTION.md").unlink()
    name, file, stream = export_download(project, alone.export_id)
    assert file is not None
    assert stream is None
    assert name.endswith("_picture.png")


@pytest.mark.parametrize(
    "export_id", ["..", "../documents", "/etc", "a/b", "A", "", ".partial", "x\0"]
)
def test_only_an_export_of_the_project_can_be_downloaded_or_shown(
    project: Path, export_id: str
) -> None:
    for call in (export_download, show_export):
        with pytest.raises(UnsafePathError):
            call(project, export_id)


def test_show_opens_only_the_exports_folder(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = export_product(project, "job-1~product.zarr", ExportRequest())
    ran: list[list[str]] = []
    monkeypatch.setattr(export, "_file_browser", lambda: ["browse"])
    monkeypatch.setattr(export.subprocess, "run", lambda command, **_: ran.append(command))
    show_export(project, made.export_id)
    assert ran == [["browse", str((project / made.path).resolve())]]
    with pytest.raises(ProductNotFoundError):
        show_export(project, "never-made")


@pytest.mark.parametrize("asked", ["geotiff", "envi"])
def test_stopping_leaves_nothing_behind(project: Path, asked: str) -> None:
    class StopError(Exception):
        pass

    def stop_after_one_block(fraction: float) -> None:
        raise StopError

    request = ExportRequest(format=asked, labels=True)  # type: ignore[arg-type]
    with pytest.raises(StopError):
        export_product(project, "job-1~product.zarr", request, progress=stop_after_one_block)
    assert list((project / "outputs" / "exports").iterdir()) == []


def test_progress_rises_to_one(project: Path) -> None:
    seen: list[float] = []
    export_product(
        project,
        "job-1~product.zarr",
        ExportRequest(labels=True, picture=True),
        progress=seen.append,
    )
    assert seen == sorted(seen)
    assert seen[-1] == pytest.approx(1.0, abs=1e-9)


def test_a_full_disk_is_said_before_anything_is_written(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export, "free_disk_bytes", lambda folder: 1000)
    with pytest.raises(DiskSpaceError, match="free"):
        export_product(project, "job-1~product.zarr", ExportRequest())
    assert list((project / "outputs" / "exports").iterdir()) == []


def test_the_size_is_known_before_writing_and_nothing_asked_is_refused(project: Path) -> None:
    options = export_options(project, "job-1~product.zarr")
    assert export_size(options, ExportRequest()) == 30 * 40 * 5 * 4
    assert export_size(options, ExportRequest(labels=True)) == 30 * 40 * 5 * 4 + 30 * 40 * 2
    made = export_product(project, "job-1~product.zarr", ExportRequest(format="envi"))
    assert {f.name: f.bytes for f in made.files}["radiance.img"] == 30 * 40 * 5 * 4
    with pytest.raises(InvalidProductError, match="nothing"):
        export_size(options, ExportRequest(layer=None))
    with pytest.raises(InvalidProductError, match="radiance"):
        export_size(options, ExportRequest(layer="class_mask"))


@pytest.mark.parametrize(
    "request_",
    [ExportRequest(), ExportRequest(format="envi"), ExportRequest(format="envi", interleave="bsq")],
    ids=["geotiff", "bil", "bsq"],
)
def test_a_large_cube_is_written_in_blocks_in_bounded_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request_: ExportRequest,
) -> None:
    # 2048 x 128 x 64 float32 is 67 MB; a row of the store's chunks (256 rows) is 8.4 MB.
    values = np.tile(cube(256, 128, 64), (8, 1, 1))
    run, _ = make_run(tmp_path / "run", values=values)
    monkeypatch.setattr(export, "BLOCK_BYTES", 2 * 2**20)
    monkeypatch.setattr("orss.io.envi.WRITE_BLOCK_BYTES", 2 * 2**20)
    size = values.nbytes
    del values
    tracemalloc.start()
    try:
        export_run(run, request_, tmp_path / "out")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # A whole cube in memory would be at least its size. Measured for 67 to 268 MB cubes alike:
    # 41 MB (GeoTIFF), 20 MB (bil), 25 MB (bsq), so the bound leaves a wide margin.
    assert peak < size * 0.75, f"peak {peak / 1e6:.0f} MB of {size / 1e6:.0f} MB"


# ---------------------------------------------------------------------- after the review


def add_layers(folder: Path, *extra: Layer) -> None:
    """Rewrite the run's product with more layers, and material names for ``abundance``."""
    with read_zarr(folder / "product.zarr") as found:
        product = found.load()
    record = product.provenance
    provenance = Provenance(
        renderer_name=record.renderer_name,
        renderer_version=record.renderer_version,
        input_documents_hash=record.input_documents_hash,
        seed=record.seed,
        extra={**record.to_dict()["extra"], "labels": {"abundance": ["soil", "grass"]}},
    )
    write_zarr(
        Product((*product.layers, *extra), provenance, product.georeference),
        folder,
        "product.zarr",
        overwrite=True,
    )


def more_layers(rows: int = 30, cols: int = 40) -> tuple[Layer, ...]:
    rng = np.random.default_rng(3)
    abundance = rng.uniform(0.0, 1.0, (rows, cols, 2)).astype(np.float32)
    saturated = rng.uniform(0.0, 1.0, (rows, cols, 5)) > 0.9
    height = rng.uniform(0.0, 9.0, (rows, cols)).astype(np.float32)
    table = BandTable(centres(5), (10.0,) * 5, None)
    return (
        Layer("abundance", abundance, LayerKind.TRUTH, "1"),
        Layer("saturated", saturated, LayerKind.MASK, "1", table),
        Layer("height", height, LayerKind.TRUTH, "m"),
    )


def test_the_other_layers_are_offered_and_exported_and_3d_masks_are_no_cubes(
    tmp_path: Path,
) -> None:
    run, _ = make_run(tmp_path / "run")
    extra = more_layers()
    add_layers(run, *extra)
    with read_zarr(run / "product.zarr") as product:
        options = export._options(product)
    assert [c.layer for c in options.cubes] == ["radiance"], "a mask was offered as a cube"
    assert [o.layer for o in options.other_layers] == ["abundance", "saturated", "height"]
    assert [o.bytes for o in options.other_layers] == [30 * 40 * 8, 30 * 40 * 5, 30 * 40 * 4]
    names = tuple(o.layer for o in options.other_layers)
    request = ExportRequest(layer=None, other_layers=names)
    assert export_size(options, request) == sum(o.bytes for o in options.other_layers)
    folder, _ = export_run(run, request, tmp_path / "out")
    for layer in extra:
        values, tags = read_tiff(folder / f"{folder.name}_{layer.name}.tif")
        np.testing.assert_array_equal(values, layer.data)
        if layer.name == "abundance":
            assert [b["DESCRIPTION"] for b in band_tags(tags[42112]).values()] == ["soil", "grass"]
    with pytest.raises(InvalidProductError, match="other layers"):
        export_size(options, ExportRequest(other_layers=("nothing",)))


def test_two_runs_have_different_names_and_the_geotiff_says_where_from(project: Path) -> None:
    make_run(project / "outputs" / "job-aaaaaa111111")
    make_run(project / "outputs" / "job-bbbbbb222222")
    one, two = (
        export_product(project, f"{job}~product.zarr", ExportRequest())
        for job in ("job-aaaaaa111111", "job-bbbbbb222222")
    )
    assert one.export_id.endswith("_aaaaaa")
    assert two.export_id.endswith("_bbbbbb")
    _, tags = read_tiff(project / one.path / f"{one.export_id}_radiance.tif")
    with read_zarr(project / "outputs/job-aaaaaa111111/product.zarr") as product:
        digest = hashlib.sha256(product.provenance.to_json_bytes()).hexdigest()
    assert "job job-aaaaaa111111; " in tags[270]
    assert f"provenance sha256 {digest}" in tags[270]
    assert [f.name for f in one.files][-1] == "ATTRIBUTION.md"


@pytest.mark.parametrize("through", ["project", "folder"])
def test_the_product_of_a_job_that_did_not_succeed_says_so(project: Path, through: str) -> None:
    job = project / "outputs" / "job-1"
    (job / "ORSS-JOB-PARTIAL.json").write_text("{}")
    if through == "project":
        made = export_product(project, "job-1~product.zarr", ExportRequest())
    else:
        _, made = export_run(job, ExportRequest(), project / "elsewhere")
    assert "_partial_" in made.export_id
    assert any("did not finish" in note for note in made.notes)


def test_envi_in_line_order_reads_each_row_of_chunks_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = cube(600, 64, 16)
    run, _ = make_run(tmp_path / "run", values=values)
    # a row of the image (4 kB) is more than a block, as with 12000 x 400 and 16 MiB
    monkeypatch.setattr("orss.io.envi.WRITE_BLOCK_BYTES", 1024)
    read: list[int] = []
    getitem, block = ZarrLayer.__getitem__, ZarrLayer.read_block

    def counted_getitem(self: ZarrLayer, key: Any) -> Any:
        found = getitem(self, key)
        if self.name == "radiance":
            read.append(found.shape[0])
        return found

    def counted_block(self: ZarrLayer, rows: slice, *rest: Any) -> Any:
        found = block(self, rows, *rest)
        if self.name == "radiance":
            read.append(found.shape[0])
        return found

    monkeypatch.setattr(ZarrLayer, "__getitem__", counted_getitem)
    monkeypatch.setattr(ZarrLayer, "read_block", counted_block)
    with read_zarr(run / "product.zarr") as product:
        chunks = -(-600 // product["radiance"].chunks[0])
    folder, _ = export_run(run, ExportRequest(format="envi"), tmp_path / "out")
    assert len(read) <= chunks, f"{len(read)} reads for {chunks} rows of chunks"
    _, written = read_envi_by_hand(folder / "radiance.hdr")
    np.testing.assert_array_equal(written, values)


@pytest.mark.parametrize("fails", ["copy", "picture", "labels"])
def test_a_disk_that_fills_while_writing_is_the_named_error(
    project: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    def full(*_: Any, **__: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    look = PictureLook() if fails == "picture" else None
    if fails == "copy":
        monkeypatch.setattr(export.shutil, "copyfile", full)
    else:
        name = "write_bytes" if fails == "picture" else "write_text"
        real = getattr(Path, name)

        def only_exports(self: Path, *args: Any, **kwargs: Any) -> Any:
            if ".export.partial-" in str(self):
                full()
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, only_exports)
    request = ExportRequest(layer=None, labels=True, picture=True, look=look)
    with pytest.raises(DiskSpaceError, match="full"):
        export_product(project, "job-1~product.zarr", request)
    assert list((project / "outputs" / "exports").iterdir()) == []


def test_a_move_that_fails_leaves_no_half_filled_folder(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.replace
    moved: list[Path] = []

    def second_fails(self: Path, target: Any) -> Path:
        if ".export.partial-" in str(self):
            moved.append(self)
            if len(moved) == 2:
                raise OSError(errno.EIO, "gone")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", second_fails)
    with pytest.raises(ProductWriteError):
        export_product(project, "job-1~product.zarr", ExportRequest())
    assert len(moved) == 2
    assert list((project / "outputs" / "exports").iterdir()) == []


def test_envi_band_items_and_geotiff_say_the_wavelength_unit(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "run")
    folder, _ = export_run(run, ExportRequest(), tmp_path / "out")
    _, tags = read_tiff(folder / f"{folder.name}_radiance.tif")
    assert {b["wavelength_units"] for b in band_tags(tags[42112]).values()} == {"nm"}


@pytest.mark.parametrize(("turn", "placed"), [(0.0, True), (0.1, False)])
def test_envi_says_when_a_turned_map_position_cannot_be_kept(
    tmp_path: Path, turn: float, placed: bool
) -> None:
    turned = {"map": dict(PLACED["map"], transform=[500000.0, 0.25, turn, 5700000.0, turn, -0.25])}
    run, _ = make_run(tmp_path / "run", georeference=turned)
    folder, result = export_run(run, ExportRequest(format="envi"), tmp_path / "out")
    fields, _ = read_envi_by_hand(folder / "radiance.hdr")
    assert ("map info" in fields) is placed
    assert any("cannot hold this map position" in n for n in result.notes) is not placed


def with_extra(folder: Path, **extra: Any) -> None:
    """Change what the product's provenance records."""
    with read_zarr(folder / "product.zarr") as found:
        product = found.load()
    record = product.provenance
    provenance = Provenance(
        renderer_name=record.renderer_name,
        renderer_version=record.renderer_version,
        input_documents_hash=record.input_documents_hash,
        seed=record.seed,
        extra={**record.to_dict()["extra"], **extra},
    )
    write_zarr(
        Product(product.layers, provenance, product.georeference),
        folder,
        "product.zarr",
        overwrite=True,
    )


def test_a_preview_an_angled_view_and_a_time_are_said(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "run")
    with_extra(
        run,
        preview=True,
        acquisition={"time_utc": "2026-06-21T10:47:12Z", "view_zenith_deg": 20.0},
    )
    folder, result = export_run(run, ExportRequest(), tmp_path / "out")
    assert "_2026-06-21-1047utc_preview_" in folder.name
    assert any("From a preview" in note for note in result.notes)
    assert any("more where it looks at an angle" in note for note in result.notes)


def test_what_a_dead_export_left_is_swept_away(project: Path) -> None:
    dead = project / "outputs" / "exports" / ".export.partial-0123456789abcdef"
    dead.mkdir(parents=True)
    (dead / ".lock").write_text("")
    (dead / "radiance.img").write_bytes(b"half")
    export_product(project, "job-1~product.zarr", ExportRequest())
    assert not dead.exists()


def test_links_are_not_followed_into_an_export_or_a_download(project: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("not for an export")
    job = project / "outputs" / "job-1"
    for name in ("ATTRIBUTION.md", "quicklook.png"):
        (job / name).unlink()
        (job / name).symlink_to(secret)
    made = export_product(project, "job-1~product.zarr", ExportRequest(picture=True))
    names = [f.name for f in made.files]
    assert "ATTRIBUTION.md" not in names
    picture = next(n for n in names if n.endswith("_picture.png"))
    assert (project / made.path / picture).read_bytes().startswith(b"\x89PNG")
    (project / made.path / "linked.txt").symlink_to(secret)
    _, _, stream = export_download(project, made.export_id)
    assert stream is not None
    with zipfile.ZipFile(io.BytesIO(b"".join(stream))) as archive:
        assert not any(n.endswith("linked.txt") for n in archive.namelist())


def test_the_drawn_picture_has_its_gamma_and_clear_missing_pixels(tmp_path: Path) -> None:
    run, data = make_run(tmp_path / "run", nan=True)
    look = PictureLook(bands=(2, 1, 0), lo=(0.0,) * 3, hi=(1.0,) * 3, gamma=2.0)
    folder, _ = export_run(
        run, ExportRequest(layer=None, picture=True, look=look), tmp_path / "out"
    )
    picture = np.asarray(Image.open(folder / f"{folder.name}_picture.png").convert("RGBA"))
    assert picture[0, 0, 3] == 0
    assert picture[1, 1, 3] == 255
    # value ** (1 / gamma), to a rounding step
    np.testing.assert_allclose(picture[1:, :, 0], np.sqrt(data[1:, :, 2]) * 255, atol=1.0)


def test_bool_labels_are_written_as_0_and_1(tmp_path: Path) -> None:
    run, _ = make_run(tmp_path / "run")
    lit = np.zeros((30, 40), np.bool_)
    lit[2:5] = True
    add_layers(run, Layer("shadow_mask", lit, LayerKind.MASK, "1"))
    folder, _ = export_run(run, ExportRequest(layer=None, labels=True), tmp_path / "out")
    values, _ = read_tiff(folder / f"{folder.name}_labels_shadow_mask.tif")
    np.testing.assert_array_equal(values, lit.astype(np.uint8))


def test_a_cancel_after_the_last_block_still_leaves_nothing(project: Path) -> None:
    class StopError(Exception):
        pass

    calls: list[int] = []
    export_product(project, "job-1~product.zarr", ExportRequest(), check=lambda: calls.append(1))
    last = len(calls)
    calls.clear()

    def at_the_last() -> None:
        calls.append(1)
        if len(calls) == last:
            raise StopError

    before = sorted((project / "outputs" / "exports").iterdir())
    with pytest.raises(StopError):
        export_product(project, "job-1~product.zarr", ExportRequest(), check=at_the_last)
    assert sorted((project / "outputs" / "exports").iterdir()) == before


@pytest.mark.parametrize(
    ("platform", "found", "command"),
    [
        ("darwin", None, ["/usr/bin/open"]),
        ("win32", None, [str(Path(r"D:\Win") / "explorer.exe")]),
        ("linux", "/usr/bin/xdg-open", ["/usr/bin/xdg-open"]),
        ("linux", None, []),
    ],
)
def test_the_command_that_shows_a_folder(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    found: str | None,
    command: list[str],
) -> None:
    made = export_product(project, "job-1~product.zarr", ExportRequest())
    ran: list[list[str]] = []
    monkeypatch.setenv("SYSTEMROOT", r"D:\Win")
    monkeypatch.setattr(export.sys, "platform", platform)
    monkeypatch.setattr(export.shutil, "which", lambda name: found)
    monkeypatch.setattr(export.subprocess, "run", lambda args, **_: ran.append(args))
    if command:
        show_export(project, made.export_id)
        assert ran == [[*command, str((project / made.path).resolve())]]
    else:
        with pytest.raises(InvalidProductError):
            show_export(project, made.export_id)
        assert ran == []
