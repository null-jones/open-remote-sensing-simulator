# Products: layers, files and quick-looks

A run writes a product: named image layers (radiance, labels and so on) with a record of how they were made.

![The car park's class labels: parked cars yellow on grey ground, planting islands sand-coloured with green trees, lamp posts black, a legend below](../images/car-park-classes.webp)

*The `class_mask` layer of the car park example, simulated: 6 cm pixels, a colour for each class ([credits](../images/CREDITS.md)).*

## Do this first

A run writes `product.zarr` in its output folder. This makes a tiny one of the same kind and reads it:

<!-- run -->
```python
import numpy as np
from orss.io import BandTable, Layer, LayerKind, Product, Provenance, read_zarr, write_zarr

bands = BandTable((560.0, 840.0), (30.0, 40.0), ("green", "nir"))
radiance = np.full((2, 3, 2), 0.05, dtype=np.float32)
provenance = Provenance(
    renderer_name="by-hand",
    renderer_version="0",
    input_documents_hash="sha256:" + "0" * 64,
    seed=1,
)
layer = Layer("radiance", radiance, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands)
write_zarr(Product((layer,), provenance), ".", "tiny.zarr")

cube = read_zarr("tiny.zarr")  # a run writes product.zarr: read it the same way
print(cube.names, cube["radiance"].shape, cube["radiance"].unit)
print(cube["radiance"].bands.centre_nm, cube.provenance.renderer_name)
```

It prints:

<!-- output -->
```text
('radiance',) (2, 3, 2) W m-2 sr-1 nm-1
(560.0, 840.0) by-hand
```

For your own run, `read_zarr("out/product.zarr")`; `cube["radiance"][row, column]` is one pixel's spectrum, as in [reading the products](running.md#reading-the-products).

## 1. What is in a product

A **product** is a set of named **layers** of the same image size, plus **provenance**: who made it, from which inputs, with which seed. `orss run` writes `product.zarr` with the layers you asked for in [`outputs`](specs.md#run-fields). It may add `saturated` (with `dn`), `ground_elevation` (on [terrain](terrain.md)) and noise layers ([running](running.md#sampling-noise)).

- A layer is `(rows, cols)` or `(rows, cols, bands)`. Row 0 is the top line, column 0 the left.
- Radiance is in `W m-2 sr-1 nm-1`; wavelengths are in nm.
- Missing values are NaN in float layers and a stated `nodata` integer in integer layers. There are no sentinels such as -9999.

The view geometry layers (`view_zenith_deg`, `slant_range_m`, `gsd_across_m` and so on) are written only if asked for. They are computed per pixel centre and are not blurred or noisy. Azimuth is from the scene's grid north (+y), not true north.

Every run records `view_geometry` in the provenance: the view at the image centre, and whether the atmosphere used that one view for the whole frame or each pixel's own. In the second case `taken_at_the_centre_view` names what still uses the centre's view: the sampling-noise layers and the light of the surroundings.

## 2. Make a product yourself

To write data of your own, such as for tests, build a `Product`:

```python
import numpy as np
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    Provenance,
    SpectrumSource,
    read_envi,
    read_zarr,
    write_envi,
    write_zarr,
)

rows, cols, n_bands = 8, 10, 4
rng = np.random.default_rng(1234)
centres_nm = np.array([450.0, 550.0, 650.0, 750.0])
bands = BandTable(tuple(centres_nm), (10.0,) * n_bands, tuple(f"b{i}" for i in range(n_bands)))
radiance = rng.uniform(0.0, 100.0, (rows, cols, n_bands)).astype(np.float32)
radiance[0, 0, :] = np.nan  # a missing pixel
labels = rng.integers(0, 3, (rows, cols), dtype=np.int32)

product = Product(
    (
        Layer("radiance", radiance, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands),
        Layer("labels", labels, LayerKind.MASK, "1", nodata=-1),
    ),
    Provenance(
        renderer_name="analytic",
        renderer_version="0.1",
        input_documents_hash="sha256:" + "ab" * 32,
        seed=1234,
        spectra=(SpectrumSource("usgs:grass_1", "CC0-1.0", "Kokaly et al. (2017), USGS splib07"),),
        extra={"spp": 64},
    ),
)
assert product.names == ("radiance", "labels")
assert product["radiance"].shape == (rows, cols, n_bands)
```

A layer's **kind** limits its unit and type:

| Kind | Meaning | Unit | Type | Band table |
|---|---|---|---|---|
| `radiance` | Spectral radiance | `W m-2 sr-1 nm-1` | float | required |
| `reflectance` | Reflectance factor | `1` | float | required |
| `transfer` | Renderer scene transfer | `sr-1` or `1` | float | required |
| `digital_number` | Sensor output | `DN` | integer | required |
| `mask` | Labels, ids, flags | `1` | integer or bool | no |
| `truth` | Other ground truth | any listed | any | optional |
| `other` | Anything else | any, also `unknown` | any | optional |

Units must be written exactly as in `orss.io.UNITS`. Layer names are lower case (a letter, then letters, digits or `_`, at most 63).

## 3. Save and convert

`write_zarr` saves a whole product; `write_envi` saves one 3-D layer for tools that read ENVI. Neither overwrites unless you pass `overwrite=True`.

```python
import json
import zarr

from pathlib import Path

workdir = Path("products_demo")  # any existing directory
workdir.mkdir()
store_path = write_zarr(product, workdir, "run.zarr", keep_dtype=True)

# Plain zarr, without ORSS:
group = zarr.open_group(store_path, mode="r")
array = group["radiance"]
assert array.shape == (rows, cols, n_bands)
layer_info = dict(array.attrs)["orss_layer"]
assert layer_info["unit"] == "W m-2 sr-1 nm-1"
assert layer_info["bands"]["centre_nm"] == [450.0, 550.0, 650.0, 750.0]
assert group.attrs["provenance"]["seed"] == "1234"  # a decimal string, see Provenance
assert json.loads((store_path / "zarr.json").read_text())["zarr_format"] == 3

# With ORSS: the same, as an untrusted input, read lazily.
opened = read_zarr(store_path)
assert opened.provenance == product.provenance
assert np.array_equal(opened["radiance"][...], radiance, equal_nan=True)
assert opened.load()["labels"].nodata == -1
opened.close()  # release the store
```

Use `with read_zarr(path) as product:` or call `product.close()` when you are done. Both writers also accept a product read lazily, and copy it block by block, so it can be larger than memory:

```python
with read_zarr(store_path) as lazy:
    copied = write_zarr(lazy, workdir, "copy.zarr", keep_dtype=True, chunk_side=4)
    converted = write_envi(lazy, "radiance", workdir, "from_zarr.envi", interleave="bip")
with read_zarr(copied) as again:
    assert np.array_equal(again["radiance"][...], radiance, equal_nan=True)
assert np.array_equal(read_envi(converted)["radiance"].data, radiance, equal_nan=True)
```

To open the layer in other software, write ENVI:

```python
bundle = write_envi(product, "radiance", workdir, "radiance.envi", interleave="bil")
assert sorted(p.name for p in bundle.iterdir()) == [
    "radiance.hdr",
    "radiance.img",
    "radiance.provenance.json",
]
header_text = (bundle / "radiance.hdr").read_text()
assert "interleave = bil" in header_text and "data type = 4" in header_text

# The `spectral` package (a test-only dependency of ORSS) reads it directly:
import spectral.io.envi as spectral_envi

image = spectral_envi.open(str(bundle / "radiance.hdr"), str(bundle / "radiance.img"))
assert image.shape == (rows, cols, n_bands)
assert image.metadata["wavelength"] == ["450.0", "550.0", "650.0", "750.0"]
assert np.array_equal(np.asarray(image.open_memmap()), radiance, equal_nan=True)

# With ORSS: the layer name, kind, unit and provenance come back too.
again = read_envi(bundle, mmap=False)
assert again["radiance"].unit == "W m-2 sr-1 nm-1"
assert again.provenance == product.provenance
```

**Writing a product as it is made.** `open_zarr_writer(directory, name, layers)` takes the
layers' names, shapes, dtypes and metadata (their data is not read) and then blocks of pixels in
any order. It writes a chunk when all of it has arrived, so it holds only unfinished chunks, and
the files are the ones `write_zarr` writes. `finish(provenance)` completes the product; without
it, or after an error, nothing is left at the target.

## Open the image in QGIS

A scene with a place (an `origin`; scenes made from OpenStreetMap and terrain scenes have one)
gives a run whose image knows where it is:

```bash
orss run run.yaml -o out          # the summary prints "Place:" and "Map:"
orss geotiff out radiance         # any layer, values unchanged: out_radiance.tif
orss export out --format envi     # a new folder; works without a place on the map
orss outlines out                 # outlines of what is seen, GeoJSON: out_outlines.geojson
```

In QGIS, drag in `out/quicklook.tif` (the true-colour picture) or a layer's `.tif`, over a
background such as *XYZ Tiles > OpenStreetMap*. The coordinate system is the scene's own frame
(metres east and north of the origin, a transverse Mercator that QGIS lists as a user-defined
CRS), or the UTM zone of a [map grid](#put-the-image-on-a-map-grid). The `.zarr` product holds the
same position (`georeference.map`) but QGIS does not read it from there.

The image is **not orthorectified**: the ground is where the map says, but what stands above it
leans away from the image centre by its height times its distance from the centre over the
sensor's height (a 10 m building 100 m from the centre, seen from 500 m: 2 m).

**When there is no transform.** For a tilted view or terrain whose relief moves the ground of a
pixel more than half a pixel, no transform is written and the run's notes say why. The GeoTIFF
then has the four corners as ground control points in WGS 84; QGIS warps it to fit them.

### Put the image on a map grid

To lay an image over an existing raster, such as a Sentinel-2 tile, give its grid. The pixels then
coincide with that raster's: the camera is moved, turned and scaled, nothing is resampled. A
tilted view is kept too: every pixel still sees its own grid square of level ground (the image
plane is parallel to the ground, as with a shift lens), so it gets the transform, while things
above the ground lean.

```yaml
acquisition:
  map_grid:
    crs: "EPSG:32631"                  # WGS 84 UTM only: 326zz north, 327zz south
    upper_left_easting_m: 644760       # outer corner of the upper-left pixel
    upper_left_northing_m: 5777520
    pixel_size_m: 10
    columns: 42
    rows: 42
```

The grid's columns, rows and pixel size replace the camera's, so it may not be combined with
`scene_centre_offset_m` or `image_top_azimuth_deg`. The scene needs an `origin` within 100 km.
Grids that share pixel corners (whole pixels apart) give images that do too. For bands with a
coarser `native_gsd_m`, put the upper-left corner on a multiple of the coarsest size.

The scene's frame is turned from UTM north (the difference of the two meridian convergences) and
UTM stretches distances by a factor near 1. The camera takes both from the grid's centre. They
change across an image in nearly the same way in both projections, so little is left: at 52 degrees
north, for a square grid centred on the origin, at most 0.2 mm for 0.5 km, 6 mm for 2.5 km and
9 cm for 10 km (see [geodesy](../science/physics/geodesy.md#an-image-on-a-map)). The run records the
figure for its image (`georeference.map.error_m`) and warns above half a pixel.

## 4. Quick-looks

A quick-look is a PNG for people and language models: three bands as colour, or one as grey.

```python
from io import BytesIO

from PIL import Image

from orss.io import render_quicklook, write_quicklook

result = render_quicklook(product["radiance"], wavelength_nm=(640.0, 550.0, 460.0))
assert result.band_indices == (2, 1, 0)  # nearest to 640, 550, 460 nm
assert result.percentiles == (2.0, 98.0) and result.downsample_factor == 1
path = write_quicklook(result, workdir, "radiance.png")
assert path.read_bytes() == result.png

picture = Image.open(path)  # any image viewer or library opens it
assert picture.size == (cols, rows) and picture.mode == "RGB"
assert tuple(np.asarray(picture)[0, 0]) == (255, 0, 255)  # the all-NaN pixel is magenta

transparent = render_quicklook(product["radiance"], bands=0, transparent_nodata=True)
rgba = Image.open(BytesIO(transparent.png))
assert rgba.mode == "RGBA" and np.asarray(rgba)[0, 0, 3] == 0
assert (
    render_quicklook(product["radiance"], bands=0).png
    == render_quicklook(product["radiance"], bands=0).png
)
```

- **Bands:** `bands=i` or `(r, g, b)`, or `wavelength_nm=` for the nearest centre. By default a one-band layer is grey, and a layer with three or more bands uses those nearest 640, 550 and 460 nm.
- **Stretch:** per channel, from the 2nd to the 98th percentile (`percentiles=(2, 98)`). `gamma` above 1 brightens.
- **No-data** is magenta `(255, 0, 255)`; `transparent_nodata=True` makes it transparent instead.
- **Size:** at most `max_dim` pixels a side (default 1024, at most 8192). Larger images are reduced by a whole factor: `mask` layers by taking one sample, others by the mean.

## 5. What each format preserves

What a write followed by a read gives back. "Refused" means the writer raises `InvalidProductError` before writing anything.

| Row | Zarr (whole product) | ENVI (one 3-D layer) |
|---|---|---|
| `values-exact` | every value bit for bit (NaN, -0.0, extremes) in every dtype | the same, in its six dtypes (below) |
| `float64-narrowing` | float64 is stored as float32 unless `keep_dtype=True`; the original dtype is recorded (`source_dtype`); a finite value beyond float32 is an error | float64 is written as float64 |
| `dtype-refused` | stores bool, int8-int64, uint8-uint64, float32, float64 | **refused:** bool, int8, uint32, int64, uint64 (stores uint8, int16, uint16, int32, float32, float64) |
| `name-kind-unit` | preserved | preserved (`orss layer name`, `kind`, `unit` header keys) |
| `nodata` | preserved: an integer, NaN, or none | preserved (also as ENVI's `data ignore value` for integers) |
| `description` | preserved | preserved if ASCII without leading or trailing spaces |
| `description-refused` | any text | **refused:** a non-ASCII description, or one with leading or trailing spaces |
| `band-table` | centres, FWHM, names, in the given order | the same (`wavelength`, `fwhm`, `band names`, in nm) |
| `provenance` | complete, in the group's attributes | complete, in `<layer>.provenance.json` bound by SHA-256 |
| `georeference` | preserved | a map transform without rotation is written as `map info` and `coordinate system string`; anything else is **refused** unless `drop_georeference=True`, then not written |
| `other-layers` | all layers | only the layer named in the call is written; the others are not (an explicit argument, not a surprise) |
| `layer-order` | preserved | not applicable (one layer) |
| `two-d-refused` | 2-D layers stored | **refused:** a 2-D layer (ENVI needs rows, columns, bands) |
| `byte-order` | little-endian always | little or big as asked, recorded in the header |
| `data-digest` | crc32c per chunk, checked on every read | SHA-256 of the data file in the header, checked when read into memory (not with `mmap=True`; required in an ORSS header) |

## Reference

[Provenance](#provenance) · [Zarr](#zarr-layout) · [ENVI](#envi-layout) · [quick-look details](#quick-look-details) · [writing safely](#writing-safely) · [untrusted files](#untrusted-files) · [errors](#errors-on-reading)

### Provenance

Every data writer (`write_zarr`, `write_envi`) refuses a product without it (`MissingProvenanceError`). Quick-look PNGs carry none. It is canonical JSON, so equal content gives equal bytes; nothing is filled in from the clock or the host.

| Field | Content |
|---|---|
| `schema_version` | 2 |
| `software_name`, `software_version` | Writing software; default `orss` and its version |
| `renderer_name`, `renderer_version` | What made the data (runs write `orss-path-histories`) |
| `input_documents_hash` | `sha256:` and 64 hex digits, given by the caller. A run's covers the documents and the files and settings that change the image |
| `seed` | 0 to 2¹²⁸ - 1, written in JSON as a **string** |
| `spectra` | Library spectra used: `id`, `license` (SPDX), `citation` |
| `extra` | Any JSON: strings up to 1 048 576 characters, integers within ±(2⁵³ - 1), 32 levels. A run writes a larger whole number (a seed may be up to 2⁶³ - 1) as a string of its digits |

Every string is printable text (no control characters or direction overrides), because provenance may come from a file you do not trust. To name class ids, put `{"class_names": {"<layer>": {"<id>": "<name>"}}}` in `extra`.

```python
provenance = product.provenance
assert provenance is not None
text = provenance.to_json()
assert Provenance.from_json(text) == provenance
assert '"seed":"1234"' in text
assert provenance.spectra[0].license == "CC0-1.0"
```

### Zarr layout

```
<name>/zarr.json              group; attributes: orss_product, provenance, georeference
<name>/<layer>/zarr.json      one array per layer; attribute: orss_layer
<name>/<layer>/c/<i>/<j>[/0]  chunks
```

| Item | |
|---|---|
| `orss_product` | `format` (`orss.product`), `format_version` (1), layer names in order |
| `georeference` | A JSON object of the caller's, or `null`. A run of a scene with a place writes `map`: `crs` (name, `epsg`, `wkt`, projection parameters), `transform` `[x0, a, b, y0, d, e]` with `x = x0 + a column + b row`, `y = y0 + d column + e row` and (0, 0) the outer corner of the upper-left pixel, `reason` where it is `null`, and `error_m` |
| `orss_layer` | `kind`, `unit`, `nodata` (`"NaN"`, an integer or `null`), `description`, `source_dtype`, `bands` (`centre_nm`, `fwhm_nm`, `names`, and `native_gsd_m` for a coarser band) |
| Dimensions | `row`, `col`, `band` |
| Type | Float layers as float32 unless `keep_dtype=True`; a value beyond float32 is an error |
| Chunks | All bands; 256 pixels a side, halved (not below 16) to stay under 16 MiB; `chunk_side=` overrides |
| Compression | `bytes`, `zstd` level 3, `crc32c` |

Zarr's checksum covers a chunk's bytes, not its position: someone who can write to a store can swap chunks unnoticed.

### ENVI layout

A bundle folder holds `<layer>.img` (raw samples), `<layer>.hdr` and `<layer>.provenance.json`.

| Item | |
|---|---|
| Types | uint8, int16, int32, float32, float64, uint16; others are refused |
| `interleave` | `bsq` (default), `bil`, `bip`. Converting to `bsq` reads each row once per band |
| `byte_order` | `little` (default) or `big` |
| Header | The usual ENVI keys, plus `orss ...` keys for name, kind, unit, nodata and the SHA-256 of the data and provenance files |
| Reading | Third-party ENVI files are read too (`other`, `unknown`, no provenance); micrometres become nm |
| `mmap=True` | Maps the data file without checking its digest; only for files nobody else can change |

An ORSS header without its data digest is refused, and so is a data file that differs from it (read into memory). The digests catch mistakes, not forgery: someone who can edit the bundle can edit them.

### Quick-look details

The exact pixel arithmetic is in the `orss.io.quicklook` docstring. In short: NaN and infinite values are ignored when choosing limits; if the two limits are equal, pixels below are black, above white, and at the value mid grey; the same input and options give the same bytes with the same library builds. `write_quicklook(result, directory, name)` writes it.

### Writing safely

- Output is built beside the target and renamed into place, so a failed write leaves nothing partial. Symlinks are refused.
- `overwrite=True` replaces only a product of the same format that the reader can read, with nothing else in its folder (not even `.DS_Store`). Else: `UnreplaceableTargetError`. A target containing the current folder is refused.
- `write_zarr` of a lazy product onto its own store raises `SourceOverwriteError`. If the source changes while it is copied, `StoreChangedError`.
- After a hard kill you may find `.<name>.<16 hex>.tmp` (a partial new product) or `.old` (the old one). Delete them; but if the target is missing, rename `.old` back first, or write with overwrite again: that puts it back itself and logs a warning.
- Zarr and ENVI output carries no timestamps. Byte equality of Zarr chunks across library versions is not promised; the values are.

### Untrusted files

Readers treat every file as hostile. They check declared sizes against `ReadLimits` before allocating (`LimitExceededError`), and refuse symlinks and special files. Writers check the same limits.

| Limit | Default | `ReadLimits.untrusted()` |
|---|---|---|
| Rows, columns | 65 536 | 16 384 |
| Bands | 4 096 | 512 |
| Bytes per layer | 32 GiB | 2 GiB |
| Layers | 256 | 32 |
| ENVI header | 1 MiB | 64 KiB |
| Metadata file (per Zarr store) | 16 MiB (32 MiB) | 1 MiB (4 MiB) |
| Decoded chunk | 256 MiB | 32 MiB |
| Entries per store | 200 000 | 20 000 |

A sparse ENVI data file can cost its full size in memory, so tighten `max_layer_bytes` for files that are not yours. `read_zarr` accepts only what `write_zarr` writes: unknown metadata keys and other codecs are refused.

```python
from orss.errors import LimitExceededError
from orss.io import ReadLimits

try:
    read_zarr(store_path, limits=ReadLimits(max_rows=4))
except LimitExceededError as error:
    assert "rows" in str(error)
else:
    raise AssertionError("the limit should have been enforced")
```

### Errors on reading

Both formats raise the same class for the same defect.

| Defect | Class |
|---|---|
| Path does not exist | `ProductNotFoundError` |
| A file that is not a product; an extra file in the product; missing or invalid provenance | `CorruptProductError` |
| Data missing | `MissingDataError` (Zarr: `MissingChunkError`) |
| Data cut short | `TruncatedDataError` |
| Symlink, special file, or a folder where a file should be | `UnsafePathError` |
| Product of the other format, or a newer version | `UnsupportedProductError` |
| Size beyond the limits | `LimitExceededError` |
| Folder replaced while opening or since | `StoreChangedError` |
| The system refuses access | `ProductAccessError` |
| Read after `close()` | `ProductClosedError` |

`UnsafePathError` is not a subclass of `ProductReadError`; catch `ProductError` for all of these. Hidden files (such as `.DS_Store`) are ignored by both readers.
