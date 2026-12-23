# Products: layers, files and quick-looks

A run writes a product: named image layers (radiance, labels and so on) with a record of how they were made.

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

For your own run, `read_zarr("out/product.zarr")`; `cube["radiance"][row, column]` is one pixel's spectrum, as in [getting started](getting-started.md#4-the-same-from-the-command-line).

## 1. What a product is

A **product** is an ordered set of named **layers** that share the same image size, plus a
mandatory **provenance** block. One simulation run produces one product: radiance cubes,
reflectance truth, label masks and so on.

**Array conventions.**

* A layer is `(rows, cols)` or `(rows, cols, bands)`. Axis order is **rows, columns, bands**.
  Row 0 is the top image line; column 0 is the left-most sample.
* All layers of a product have the same `(rows, cols)`. Their band counts may differ.
* Arrays are stored read-only in memory and keep their dtype. Allowed dtypes: bool, int8,
  uint8, int16, uint16, int32, uint32, int64, uint64, float32, float64 (either byte order).
* **Missing values** are NaN in float layers and a stated integer `nodata` in integer
  layers. There are no float sentinels such as -9999.
* Wavelengths are in **nm**, float64. Layer names are lower-case: a letter first, then
  letters, digits or `_`, at most 63 characters (they become file and directory names).

**Kinds and units.** Each layer has a kind and a unit; the kind limits which units, dtypes
and shapes are allowed.

| Kind | Meaning | Unit | dtype | Band table |
|---|---|---|---|---|
| `radiance` | spectral radiance | `W m-2 sr-1 nm-1` | float | required |
| `reflectance` | reflectance factor, 0 to 1 | `1` | float | required |
| `transfer` | renderer scene-transfer cube | `sr-1` or `1` | float | required |
| `digital_number` | quantised sensor output | `DN` | integer | required |
| `mask` | labels, ids, validity flags | `1` | integer or bool | no |
| `truth` | other ground truth (abundances, heights, ...) | any listed unit | any | optional |
| `other` | anything else, including third-party files | any, including `unknown` | any | optional |

The unit vocabulary is `orss.io.UNITS` (`W m-2 sr-1 nm-1`, `W m-2 nm-1`, `sr-1`, `1`, `DN`,
`e-`, `m`, `deg`, `K`, `unknown`). Unit strings must match exactly.

**Band tables.** A spectral layer carries a `BandTable`: band centres in nm (required),
full width at half maximum in nm (optional) and band names (optional, printable ASCII
without `{ } , ;`). Centres need not be increasing. The table length must equal the layer's
band count. 2-D layers have no band table.

**View geometry layers.** A run writes these only when `outputs` asks for them:
`view_zenith_deg`, `view_azimuth_deg`, `sun_zenith_deg`, `sun_azimuth_deg` (`deg`),
`slant_range_m`, `gsd_across_m` and `gsd_along_m` (`m`). They are geometry, not measurements: one
value at each pixel centre of the frame, **written unblurred** and without noise, also when the
sensor has blur (the radiance beside them is blurred). On terrain they are measured to the
ground and the objects at their height on it (not to the plane z = 0). The provenance block
records `view_geometry` for every run: the
zenith angle at the ground, the camera's off-nadir angle and the distance at the image centre,
and whether the atmosphere used one view for the whole frame or each pixel's own. In the second
case `taken_at_the_centre_view` names what still uses the centre's view: the sampling-noise layers
and the light of the surroundings.

North in the two azimuth layers is the scene's grid north (+y). It differs from true north, and
from the geodetic north of agency angle bands, by about `x tan(latitude) / R` radians for a point
`x` metres east of the scene's origin: in a 100 km swath up to 0.6 degrees at latitude 50 and 3
or more at 80. The view azimuth less the sun azimuth is not affected. The angles and the range
are those where the pixel centre's ray meets the mean height of what the pixel sees; a pixel that
sees surfaces at different heights gets a point between them, which varies with the sampling, so
at the edges of objects a blurred and a sharp run can differ. The pixel size on a wall is that of
a level surface at that height. A satellite image is one exposure from one position, so its view
zenith also varies along track (about 5 degrees in 100 km), which a scanning sensor's does not.
The layers take each point's own vertical; the light is calculated with the scene's flat one
(0.45 degrees apart 50 km out).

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

## 2. Provenance

Every writer refuses a product without provenance (`MissingProvenanceError`): a simulated
image is only useful as training or test data if you can say exactly how it was made. The
block is typed and canonical JSON (sorted keys, no whitespace, ASCII, shortest round-trip
floats), so equal provenance gives equal bytes. No field is filled from the clock, the host
or the file system: it holds a timestamp or a path only if the caller puts one in `extra`.

| Field | Content |
|---|---|
| `schema_version` | version of this block's layout (currently 2) |
| `software_name` | writing software, default `orss` |
| `software_version` | its version, default the installed ORSS version |
| `renderer_name` | renderer or backend that produced the data (runs write `orss-path-histories`) |
| `renderer_version` | the renderer's version string |
| `input_documents_hash` | content hash of the input documents (scene, sensor, atmosphere, run), as supplied by the caller, in the form `sha256:` followed by 64 lowercase hexadecimal digits (nothing else is accepted) |
| `seed` | the run's seed, an integer from 0 to 2**128 - 1; **written in the JSON as a decimal string** (`"seed":"1234"`), read back to an int |
| `spectra` | the library spectra used, each with `id`, `license` (SPDX expression) and `citation`; stored sorted by id, ids unique |
| `extra` | anything else that is JSON (strings, numbers, booleans, null, lists, objects): integers within +-(2**53 - 1) (put larger numbers in a string), strings of printable text, at most 32 levels deep with `extra` itself as level 1 |

**Provenance is a trust boundary.** It is read back from files that may come from elsewhere
and is shown in terminals, web pages and to language models. So every string in it (typed
fields, spectra, and every key and string value at any depth in `extra`) is printable text:
control characters (terminal escape sequences, line breaks) and bidirectional overrides are
refused, and `renderer_name` may not be only whitespace. The JSON is safe for a JavaScript
reader (the web app): a JavaScript `JSON.parse` rounds integers above 2**53, so the seed,
which can have 128 bits, is a string, and integers in `extra` are limited to
+-(2**53 - 1) and refused above that with a message that suggests a string.

**Schema version 2** (version 1 wrote the seed as a JSON number and accepted any hash text;
nothing was released with it, so version 1 files are refused, naming the version). Exactly
what changed in the JSON: `schema_version` is 2; `seed` is a decimal string (canonical: no
sign, no leading zeros, at most 39 digits; a JSON number is refused with an explanation);
`input_documents_hash` has the `sha256:` form; `extra` integers and strings are limited as
above. The canonical encoding is unchanged and is pinned by a recorded literal and SHA-256
in `tests/io/test_provenance.py`, checked against an independent encoder.

```python
provenance = product.provenance
assert provenance is not None
text = provenance.to_json()
assert Provenance.from_json(text) == provenance
assert '"seed":"1234"' in text
assert provenance.spectra[0].license == "CC0-1.0"
```

**Class names.** A product with label layers may name their ids in `extra`, as
`{"class_names": {"<layer>": {"<id as a decimal string>": "<name>"}}}`; viewers show them.

## 3. Zarr layout

`write_zarr(product, directory, name)` writes a Zarr **v3** group at `directory/name`
(atomically; it refuses to overwrite unless `overwrite=True`):

```
<name>/zarr.json              group; attributes: orss_product, provenance, georeference
<name>/<layer>/zarr.json      one array per layer; attributes: orss_layer
<name>/<layer>/c/<i>/<j>[/0]  chunks
```

* `orss_product` holds `format` (`orss.product`), `format_version` (1) and the ordered list
  of layer names.
* `provenance` (group attribute) is the provenance block as JSON.
* `georeference` is an opaque JSON object the caller supplies (later georeferencing work will
  define its content), stored and returned unchanged; `null` if none was given.
* Each array's `orss_layer` attribute holds `kind`, `unit`, `nodata` (`"NaN"` for float
  layers, an integer, or null), `description`, `source_dtype` and `bands`
  (`{"centre_nm": [...], "fwhm_nm": [...] | null, "names": [...] | null}` or null, plus
  `"native_gsd_m": [...]` when a band's own pixel is coarser than the grid: the layer then holds
  whole blocks of one value).
* Dimension names are `row`, `col`, `band`.
* **Dtype.** Float layers are stored as float32 unless `keep_dtype=True`; integer and bool
  layers always keep their dtype. A finite value beyond the float32 range is an error,
  never `inf`.
* **Chunking.** Chunks are `side x side` pixels with all bands, `side` starting at 256 and
  halved (not below 16) until a chunk is at most 16 MiB; never larger than the array.
  `chunk_side=` overrides this. Every chunk is written, including empty ones.
* **Compression.** Codec chain `bytes` (little-endian), `zstd` level 3, `crc32c`.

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
assert group.attrs["provenance"]["seed"] == "1234"  # a decimal string, see section 2
assert json.loads((store_path / "zarr.json").read_text())["zarr_format"] == 3

# With ORSS: the same, as an untrusted input, read lazily.
opened = read_zarr(store_path)
assert opened.provenance == product.provenance
assert np.array_equal(opened["radiance"][...], radiance, equal_nan=True)
assert opened.load()["labels"].nodata == -1
opened.close()  # release the store's directory handle now (see below)
```

**Closing.** An opened product holds one directory handle on its store until it is closed.
Use `with read_zarr(path) as product:` or call `product.close()`; closing twice is harmless,
and after it any read of a layer raises `ProductClosedError` (layers already loaded into
memory stay usable, and so do `names` and `provenance`). A product that is never closed
releases its handle when it is garbage-collected, but only then. `close()` from another
thread while a read is running does not break that read: the handle is released when the
last running read ends, the read returns its data, and reads started after the close raise
`ProductClosedError` (never another error, never data from a different file that reused
the descriptor number).

**Copying and converting without loading.** `write_zarr` and `write_envi` accept a lazy
`ZarrProduct` as well as an in-memory `Product`, and read it block by block, so a product far
larger than memory can be copied, re-chunked (`chunk_side=`) or converted. A layer needs only
the small `LayerSource` interface (`orss.io.product.LayerSource`): `shape`, `dtype`, `name`,
`kind`, `unit`, `bands`, `nodata`, `description` and
`read_block(rows, cols=slice(None), bands=slice(None))`, which both `Layer` and `ZarrLayer`
provide.

| Writer | Block | Peak extra memory | Source reads |
|---|---|---|---|
| `write_zarr` | the rows of one output chunk row, and as many whole chunk columns as fit in `ZARR_WRITE_BLOCK_BYTES` (16 MiB), at least one chunk | about the block, plus a converted copy of one chunk and the encoder's buffers (a few chunks) | every sample once; every row once when a chunk row of full width fits the block budget, else once per group of chunk columns |
| `write_envi`, `bil` / `bip` | whole rows, up to `WRITE_BLOCK_BYTES` (16 MiB), rounded to the source's chunk rows when that fits twice the budget; a single row longer than the budget in column pieces | about the block (`bil` also holds its transposed copy) | every sample once; every row once |
| `write_envi`, `bsq` | one band of up to `WRITE_BLOCK_BYTES` of rows | one band of the block | every sample once, but **every row is read once per band** (each read decodes the chunks holding that band), so a `bsq` conversion costs `bands` times the decoding work of `bil`/`bip` |

On top of the block, reading a Zarr layer decodes up to 10 source chunks at a time (Zarr's
default concurrency), so the bound is independent of the layer's size but not of the source's
chunk size. Measured on a 205 MB layer in 64 x 64 chunks: the peak resident size grows by 25
to 53 MB (see `tests/io/test_bounded_conversion.py`).

Writing a lazy product over the store it is read from (same target, `overwrite=True`) raises
`SourceOverwriteError` before anything is written, since the source would be replaced while it
is read; write to another name and rename. If the source changes while it is copied, the
reader's check raises `StoreChangedError`, and the writer, being atomic, leaves no partial
output and an existing target untouched.

```python
with read_zarr(store_path) as lazy:
    copied = write_zarr(lazy, workdir, "copy.zarr", keep_dtype=True, chunk_side=4)
    converted = write_envi(lazy, "radiance", workdir, "from_zarr.envi", interleave="bip")
with read_zarr(copied) as again:
    assert np.array_equal(again["radiance"][...], radiance, equal_nan=True)
assert np.array_equal(read_envi(converted)["radiance"].data, radiance, equal_nan=True)
```

## 4. ENVI layout

ENVI holds **one 3-D layer** per file set. `write_envi(product, layer, directory, name)`
writes a bundle directory `directory/name` containing:

```
<layer>.img               raw samples, no header bytes
<layer>.hdr               ENVI text header
<layer>.provenance.json   the provenance block (canonical JSON)
```

The header has `samples` (columns), `lines` (rows), `bands`, `header offset = 0`,
`file type = ENVI Standard`, `data type`, `interleave`, `byte order`,
`wavelength units = Nanometers`, `wavelength`, `fwhm`, `band names` (when the layer has
them), `orss band native gsd m` (when stated), `data ignore value` (integer layers with a nodata value), a `description` naming the
provenance file, and `orss ...` keys: format version, layer name, kind, unit, description,
nodata, the provenance file name with its SHA-256 (`orss provenance sha256`) and the SHA-256
of the data file (`orss data sha256`). The reader checks both.

* **Data types:** 1 uint8, 2 int16, 3 int32, 4 float32, 5 float64, 12 uint16. Layers of any
  other dtype are refused (`InvalidProductError`).
* **Source.** The layer may be in memory or a lazy `ZarrLayer` (see section 3 for how it is
  read in blocks and how often).
* **What is not carried.** See the table "What each format preserves" below: ENVI writes one
  layer, no georeference (a product that has one is refused unless `drop_georeference=True`)
  and refuses what it cannot hold.
* **Interleaves:** `bsq` (default), `bil`, `bip`. **Byte orders:** `little` (default),
  `big`. The data type is written unchanged.
* `read_envi` reads these bundles back exactly, and third-party ENVI files (kind `other`,
  unit `unknown`, no provenance; wavelengths in micrometres are converted to nm). The data
  are read into memory by default; `mmap=True` maps the file instead, which is only for
  local files nobody else can change (a file truncated under a live map kills the process
  with `SIGBUS`). A header may start with a UTF-8 byte-order mark. `wavelength units =
  Unknown` means no unit is stated: the layer gets no band table (units are never guessed).
  `data ignore value` is honoured (an integer file's value may be written `0` or `0.0`; in a
  float file `nan` is nodata and a finite value becomes NaN, which needs `mmap=False`). A
  directory is read only if it holds exactly one bundle; a provenance file that the header
  does not bind with an `orss provenance sha256` line is refused unless
  `ignore_unbound_provenance=True`. A header whose `orss format version` is newer than this
  reader's is refused (`UnsupportedProductError`).
* **The data file is bound to its header.** Reading into memory (the default) hashes the
  data file while it is read (one pass) and refuses a file whose SHA-256 differs from the
  header's `orss data sha256` (hex in either case), so a replaced `.img` under an intact header
  and provenance is not returned with the original provenance. `mmap=True` does **not**
  verify (that needs a full read): with a memory map the data file could be any file of the
  right size, so read with `mmap=False` when that matters.
* **An ORSS header must carry the digest.** A header with any `orss ...` line but no
  `orss data sha256` line is refused (`CorruptProductError`): deleting the one line would
  otherwise let foreign data be read under the original provenance. A third-party header (no
  `orss` line at all) reads as before, without provenance. The rule does not depend on
  `orss format version`: every bundle `write_envi` has produced carries the line (the format
  is version 1 and has not shipped without it), so no version bump was needed.
* **The header is not authenticated.** The SHA-256 lines bind the data and the provenance
  file to the header, not the header to anyone: whoever can edit the bundle can edit the
  header and its digests together. They protect against mistakes (a swapped, truncated or
  half-copied file), not against forgery. Sign or checksum the bundle by other means if
  that matters.
* **Hidden files** (names starting with `.`, such as macOS `.DS_Store` and `._name`) in a
  bundle directory are ignored by `read_envi` (up to 32); any other file that is not the
  bundle's own (`CorruptProductError`) is not. A bundle whose data file is missing raises
  `MissingDataError`.
* **A sparse data file can cost its full size in memory.** The reader checks the data file's
  *size* against the header, not that it holds data: a sparse file (holes cost no disk) of
  the layer-size limit (`max_layer_bytes`, 32 GiB by default) read with `mmap=False` allocates
  and fills that much memory from almost no disk. Tighten `ReadLimits.max_layer_bytes`
  (`ReadLimits.untrusted()` uses 2 GiB) when the files are not yours.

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

## 5. What each format preserves

What a write followed by a read gives back, per property. "Refused" means the writer raises
`InvalidProductError` before writing anything; nothing is dropped without a refusal or a
statement in this table. Each row id is tested by the test of that name in
`tests/io/test_preservation.py`.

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
| `georeference` | preserved | **refused** unless `drop_georeference=True`, then not written (no ENVI field) |
| `other-layers` | all layers | only the layer named in the call is written; the others are not (an explicit argument, not a surprise) |
| `layer-order` | preserved | not applicable (one layer) |
| `two-d-refused` | 2-D layers stored | **refused:** a 2-D layer (ENVI needs rows, columns, bands) |
| `byte-order` | little-endian always | little or big as asked, recorded in the header |
| `data-digest` | crc32c per chunk, checked on every read | SHA-256 of the data file in the header, checked when read into memory (not with `mmap=True`; required in an ORSS header) |

**Chunk position is not authenticated.** Zarr's per-chunk crc32c covers a chunk's own bytes,
not where it sits. Chunks replaced by renaming or hard-linking files inside a store, or
swapped between positions, are not detected (each is still a valid chunk of the right size);
only someone with write access to the store can do this. The reader's identity and `zarr.json`
digest checks catch a replaced store or edited metadata, not rearranged chunks. Treat a store
that others can write to as untrusted data, not as a verified product.

No layer carries a georeference of its own: it belongs to the product (`Product.georeference`,
an opaque JSON object), which is why the ENVI writer checks the product.

## 6. Quick-looks

A quick-look is an 8-bit PNG for people and for language models to look at: three bands as
RGB, or one band as grey. `render_quicklook(source, ...)` returns a `Quicklook` (the PNG bytes plus
what was shown: size, bands, wavelengths, the stretch limits used, the downsample factor);
`write_quicklook(result, directory, name)` writes the bytes. The source is a `Layer`, a
lazily read `ZarrLayer` or a NumPy array `(rows, cols[, bands])`.

* **Band selection.** `bands=i` (grey) or `bands=(r, g, b)`, 0-based indices; negative or
  out-of-range indices are rejected, duplicates are allowed. Or `wavelength_nm=w` /
  `(wr, wg, wb)`: each wavelength picks the band with the nearest centre, a tie going to
  the lower index, and a wavelength outside the span picks the end band. Choosing by
  wavelength needs a band table (a layer has one; for a plain array pass `band_table=`).
  Default: a 2-D or one-band layer is grey; a layer with a band table and at least three
  bands uses the bands nearest 640, 550 and 460 nm; otherwise you must choose.
* **Stretch.** Per channel (each band has its own limits, not joint across the three), the
  2nd and 98th percentiles (`percentiles=(2, 98)`, NumPy's linear method) of the channel's
  finite pixels are mapped to 0 and 255, values outside are clipped. Integer layers are
  shifted by their smallest valid value in integer arithmetic before the conversion to
  float, so distinct integers inside the stretch range keep distinct levels (uint64
  `2**60 ... 2**60 + 3` give four greys, where levels allow); a range wider than float64
  is handled without overflow. `percentiles=(0, 100)`
  gives min and max. Percentiles must satisfy 0 <= low < high <= 100. NaN and infinite pixels
  never affect the limits. If a channel is constant (`hi == lo`), its pixels are mid grey
  (128). The pixel value is `floor(255 t + 0.5)` (round half up). `gamma` (default 1)
  applies `t ** (1 / gamma)` before that.
* **No-data.** A pixel is no-data when any of its channels is NaN, infinite, or equal to an
  integer layer's `nodata` (compared in the layer's own integer type, so `2**62` and
  `2**62 + 2` are valid when `nodata` is `2**62 + 1`). It is drawn opaque magenta `(255, 0, 255)` (`nodata_rgb=` changes
  the colour). A real pixel can also have that colour, so for an unambiguous mask use
  `transparent_nodata=True`: the PNG becomes RGBA, no-data has alpha 0 and every real pixel
  alpha 255. Grey images are written as three equal channels so magenta stays distinct.
* **Size limit.** The output is at most `max_dim` (default 1024, at most 8192) pixels on
  each side. A larger image is reduced by an integer factor
  `f = ceil(max(rows, cols) / max_dim)` and the aspect ratio is kept (a 5000 x 3000 image
  becomes 1000 x 600). An image within the limit is not resampled.
* **Downsampling rule by layer kind.** Layers of kind `mask` (class ids, instance ids,
  flags) are downsampled by **nearest sample**: each output pixel is the one source sample
  at the centre of its block (offset `min(f, remaining) // 2` in each direction), invalid if
  that sample is invalid. An average would invent classes (a 0/10 map would give 2.5). Every
  other kind (radiance, reflectance, transfer, digital number, truth, other) uses the **mean**
  of the valid samples in its `f x f` block (edge blocks are smaller; a block with no valid
  sample is no-data; integers are averaged in float64). A plain array is a measurement
  (mean) unless you pass `categorical=True`; `categorical=False` forces the mean for a mask.
  The result's `downsample` field says which was used.
* **Memory and reads.** The bands shown are read together in blocks and reduced as they
  are read, by summing rows and then columns (a block that begins or ends inside an output
  pixel adds its partial sums): no `f x f` expansion is ever built. A layer in memory is
  read in blocks of whole source rows (about 4 million samples, at least one row). **A lazy
  Zarr layer is read in blocks of whole chunk rows, so every chunk is decoded at most
  once**: all columns while one chunk row of the shown bands fits twice the budget, otherwise
  one chunk row at a time in groups of whole chunk columns. A block then holds at most
  `max(4 million, chunk_rows x chunk_cols x shown-band span)` samples (Zarr also holds the
  chunks it decodes for the block, all bands of each). Peak working memory is a small
  multiple (about 5 x 8 bytes per sample) of one block plus the output image, whatever the
  aspect ratio or `max_dim`. (Earlier blocks were not aligned to the chunks: a 128 x 8192 x
  512 store in (128, 1, 512) chunks took over 4 minutes instead of about 2 s.)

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

## 7. Determinism and its limits

* **Provenance** is canonical JSON: equal content gives equal bytes. No clock, host name or
  path is recorded unless you put it in `extra`.
* **ENVI** bundles contain no timestamps; the same product and options give the same bytes
  (header, data and provenance files), whether the layer is written from memory or from a
  lazy Zarr layer.
* **Zarr** stores contain no timestamps; two writes of the same product with the same
  options gave identical files in the repository's tests of the current Zarr and zstd
  versions. The guaranteed property is that reading gives back the same arrays and
  metadata; byte-for-byte equality of chunk files across different Zarr or zstd versions is
  not promised.
* **PNG** quick-looks contain only the `IHDR`, `IDAT` and `IEND` chunks: no `tIME`, `tEXt`,
  `iTXt`, `zTXt`, `eXIf` or software tag. The same input and options give the same bytes
  with the same NumPy, Pillow and zlib builds. The *decoded pixels* do not depend on the
  zlib build; the compressed bytes can (zlib, zlib-ng and libdeflate produce different but
  valid streams), so compare decoded pixels when comparing across machines.
* Float32 narrowing (Zarr default) is a documented, deterministic conversion; use
  `keep_dtype=True` for exact float64 round trips.
* Writers never write outside the target directory, refuse to overwrite unless asked,
  refuse symlinks, build the output in a hidden temporary sibling and rename it into place;
  a failed write leaves no partial output. File-system failures (permissions, path too
  long) are raised as ORSS errors with the `OSError` as `__cause__`.
* `overwrite=True` replaces a directory only if it is a product of the same format **that the
  reader would read**, and nothing else is in it. Zarr: the whole tree (at most 200 000
  entries) is exactly what `write_zarr` writes (`zarr.json`, one directory per listed layer
  holding only `zarr.json` and `c/`, chunk-shaped names under `c/`, no hidden file, symlink or
  special file) and `read_zarr` opens it with the default limits (so at least one layer, each
  with valid metadata and every chunk present). ENVI: exactly `<layer>.img`, `<layer>.hdr` and
  `<layer>.provenance.json` with an ORSS header, and `read_envi(mmap=True)` accepts it (the
  data are not hashed: that would read the whole file). Anything else (user files, a marker
  with no layers, an empty directory, extra or hidden entries, symlinks, a product of the
  other format) is refused with `UnreplaceableTargetError` and left untouched. The recognition
  is stricter than the reader on one point: the readers ignore hidden files such as
  `.DS_Store`, but an overwrite refuses a directory that has one (it could be someone's file);
  remove it first. Deletion never crosses a device boundary: every entry's `st_dev` must be
  the target's. A target that is, or contains, the current working directory is refused
  (`WorkingDirectoryTargetError`).
* **Races on an overwrite.** Between the first check and the rename that moves the old
  product aside another process can replace the target. What was moved is checked again; if it
  is not a recognisable product (the swap) `UnreplaceableTargetError` says that another
  process swapped it between the check and the move, and the swapped-in directory is put
  back. If something that is not a directory (a file, a FIFO, a symlink) appears at the target
  between the two renames, the backup is the only copy of the old product: it is **kept**, and
  the `ProductWriteError` names it. Only a non-empty *directory* there (another writer
  committed) makes the backup superseded and deleted. If a backup cannot be fully removed after
  the new product is in place (permissions), the call raises `ProductWriteError` saying the
  new product is in place and naming what is left, instead of reporting success.
* **After a hard kill.** An overwrite moves the old product to `.<name>.<16 hex>.old`,
  renames the new one (built as `.<name>.<16 hex>.tmp`) into place, then deletes the backup.
  A normal failure or `KeyboardInterrupt` cleans up and restores. If the process is killed
  (power loss, `SIGKILL`) it can leave a `.<name>.<16 hex>.tmp` (a partial new product) or
  `.<name>.<16 hex>.old` (the complete old product) next to the target, and, if the kill
  fell between the two renames, no target at all. Both hidden names are safe to delete; if
  the target is missing, rename the `.old` directory back to the target name first.
  Concurrent `overwrite=True` writers, in threads or in different processes, need no lock: a
  writer whose rename into place finds a non-empty directory there (another writer
  committed first) deletes its own backup at once and retries, so when all writers have
  finished the parent holds the target and nothing else. The one case that leaves a backup is
  a writer that cannot put the old product back after an operating-system error and finds no
  target: it keeps the backup and names it in the error.

## 8. Read limits and errors: untrusted files

Every file or store given to a reader is treated as untrusted, because a hostile or damaged
file can declare absurd sizes. Before anything is allocated or memory-mapped, readers check
the declared sizes against `ReadLimits` and raise `LimitExceededError`; sizes in the header
must also match the file's real size (`CorruptProductError`). Symlinks and special files are
refused (`UnsafePathError`). Defaults (`orss.io.DEFAULT_READ_LIMITS`): 65 536 rows and
columns, 4 096 bands, 32 GiB per layer, 256 layers, 1 MiB per ENVI header, 16 MiB per JSON
metadata file (32 MiB for all `zarr.json` files of one Zarr store together), 256 MiB per Zarr
chunk *decoded* (a stored chunk file may be zstd's documented worst case for that size plus the
4-byte checksum: `n + n/256 + (128 KiB - n)/2048` for `n < 128 KiB`, plus 4, so an incompressible
chunk at the limit still reads), 200 000 entries (and so chunks) per Zarr store. **Writers
apply the default limits too**: `write_zarr` and `write_envi` refuse (`InvalidProductError`,
naming the limit, before reading or writing anything; a run is refused with the same limits
when it is planned) a product the default `ReadLimits` would refuse: a million columns, 5 000 bands, a layer above 32 GiB, chunks above 256 MiB, a store of
more than 200 000 entries, more than 256 layers. Pass `limits=ReadLimits(...)` to
tighten or loosen them. `ReadLimits.untrusted()` is a tighter preset for input from people or
services you do not control: 16 384 rows and columns, 512 bands, 2 GiB per layer, 32 layers,
64 KiB per ENVI header, 1 MiB per metadata file (4 MiB per store), 32 MiB per chunk, 20 000
entries per store. The reasons for each value are in the `ReadLimits` docstrings.

**Zarr reads.** `read_zarr` accepts only what `write_zarr` produces. Every `zarr.json` is
checked against an allow-list of keys and values, so a key such as `consolidated_metadata`
raises `UnknownMetadataKeyError`, and any codec chain other than `bytes`, `zstd`, `crc32c`
(sharding included) raises `UnsupportedCodecError`. A chunk must be exactly one zstd frame
that declares the chunk's decoded size, so decoding never allocates more than the chunk
(`CompressedChunkError`). A lazy layer re-checks on every read that the store is the one that
was opened: a missing chunk is `MissingChunkError` (never the fill value), a symlinked chunk is
`UnsafePathError`, and a store deleted, replaced (its directory inode changed) or edited
(a `zarr.json` digest changed) is `StoreChangedError`. A chunk file edited in place keeps its
inode and is caught only by the crc32c check. A path that is a file raises
`CorruptProductError`; `name in product`, `len(product)` and iteration over layer names work
on `ZarrProduct`.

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

**Hidden files.** Both readers ignore hidden regular files (names starting with `.`) anywhere
in the product: a product copied on macOS carries `.DS_Store` and `._*` files, and refusing
them would refuse products that were valid before the copy. They are never opened, counted as
chunks or hashed. (Zarr still refuses a hidden symlink or special file, like any other; an
ENVI bundle ignores at most 32 hidden entries.)

**Which error for which failure.** Both readers raise the same class for the same defect
(`tests/io/test_reader_consistency.py` builds each defect in both formats and compares the
exact class). The classes are subclasses of `orss.errors.ProductReadError` unless noted.

| Defect | Class (both readers) |
|---|---|
| path does not exist | `ProductNotFoundError` |
| a plain file that is not a product (a file where the Zarr store directory is expected; a non-header file given to ENVI) | `CorruptProductError` |
| a FIFO or other special file at the product path | `UnsafePathError` |
| data missing (a Zarr chunk, the ENVI `.img`) | `MissingDataError`: Zarr raises its subclass `MissingChunkError`, ENVI `MissingDataError` itself (both are `CorruptProductError`) |
| a directory where the data is expected (a chunk, the `.img`) | `UnsafePathError` |
| a file in the product directory that the product does not have (`notes.txt`) | `CorruptProductError` |
| a hidden file (`.DS_Store`, `._x`) | accepted by both readers, never read |
| the product's directory replaced while it is being opened | `StoreChangedError` |
| a directory where a file is expected (`zarr.json`, the ENVI data or provenance file) | `UnsafePathError` |
| a symlink inside the product | `UnsafePathError` |
| a product of the other format | `UnsupportedProductError` |
| data cut short (a chunk, the data file) | `TruncatedDataError` (a `CorruptProductError`) |
| declared size beyond the limits | `LimitExceededError` |
| provenance missing (key null, sidecar file gone) | `CorruptProductError` |
| provenance that fails validation | `CorruptProductError` |
| newer format version, newer provenance schema | `UnsupportedProductError` |
| the operating system refuses or fails an access (permissions, path too long, I/O error), also on a chunk at read time | `ProductAccessError`, the `OSError` as `__cause__` |
| a read after `close()` | `ProductClosedError` |

Changed by this table: `read_zarr` on a store directory without search permission, on a path
over the system limit, and on a chunk that cannot be read now raise `ProductAccessError`
(they raised `ProductNotFoundError`, a bare `OSError` and `CorruptProductError`); a truncated
Zarr chunk and a short ENVI data file both raise `TruncatedDataError` (they raised
`CompressedChunkError` and `CorruptProductError`); an ENVI bundle whose header names a missing
provenance file raises `CorruptProductError` (it was `ProductNotFoundError`); an ENVI header
with a newer `orss format version` is refused (it was read); each reader recognises a product
of the other format (`UnsupportedProductError`, it was a not-found or "not an ORSS product"
error). The two formats must differ in how a defect is made (a Zarr store keeps its provenance
in `zarr.json`, an ENVI bundle in a sidecar file), never in the class it raises. One remaining
difference: an ENVI header without any `orss` provenance keys is a third-party file and reads
with no provenance, whereas a Zarr store always has provenance.
