"""WP-1.7g: quick-look memory, lazy reads, misleading renders and naming (findings 1-4).

Every test names the finding it closes. Expected images are computed by hand in comments.
"""

from __future__ import annotations

import contextlib
import io
import platform
import subprocess
import sys
import textwrap
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.io.conftest import peak_allocation

import orss.io
import orss.io.quicklook as ql
from orss.errors import InvalidProductError
from orss.io import BandTable, Layer, LayerKind, render_quicklook
from orss.io.zarr_io import ZarrLayer

FULL = (0.0, 100.0)  # percentiles mapping the channel minimum to 0 and maximum to 255
MAGENTA = [255, 0, 255]


def decode(png: bytes) -> np.ndarray[Any, Any]:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


# ---------------------------------------------------------------- finding 1: thin images

_MEMORY_SCRIPT = textwrap.dedent(
    """
    import resource, sys
    import numpy as np
    from orss.io import render_quicklook
    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    rows, cols, max_dim = (int(x) for x in sys.argv[1:4])
    render_quicklook(np.ones((4, 4), np.float32))  # warm up imports, Pillow and NumPy paths
    image = np.ones((rows, cols), np.float32)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    kwargs = {} if max_dim == 0 else {"max_dim": max_dim}
    render_quicklook(image, **kwargs)
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit - before)
    """
)

# Bound: the new code's growth on these inputs is under 3 MiB (measured 0.06 to 2.4 MiB; the
# input itself is at most 512 KiB). 16 MiB leaves a factor of 6 above the largest measurement.
# The previous implementation allocated factor x width float64 arrays twice: 256 MiB, 128 MiB,
# 257 MiB, 256 MiB for the cases below, so a failure is at least 8 times over the bound and
# costs at most about 260 MiB. The inputs are scaled down from (1, 65536) for that reason: the
# old cost grows as width squared / max_dim (8.5 GB at (1, 65536), max_dim=8). With the fix
# the growth scales as min(block, one row) x about 5 x 8 bytes, independent of max_dim.
_MEMORY_BOUND_BYTES = 16 * 2**20


@pytest.mark.skipif(
    sys.platform == "win32", reason="peak memory is measured with the POSIX resource module"
)
@pytest.mark.parametrize(
    ("rows", "cols", "max_dim"),
    [
        (1, 4096, 1),
        (1, 8192, 8),
        (1, 131072, 0),  # 0: the default max_dim (1024)
        (4096, 1, 1),
        (65536, 1, 8),
    ],
    ids=["wide-1", "wide-8", "wide-default", "tall-1", "tall-8"],
)
def test_thin_images_use_bounded_memory(tmp_path: Path, rows: int, cols: int, max_dim: int) -> None:
    """WP-1.7g finding 1: peak resident memory of a quick-look of a one-row or one-column
    image is bounded (measured in a subprocess with ``ru_maxrss``)."""
    done = subprocess.run(
        [sys.executable, "-c", _MEMORY_SCRIPT, str(rows), str(cols), str(max_dim)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
        timeout=120,
    )
    growth = int(done.stdout.strip().splitlines()[-1])
    assert growth < _MEMORY_BOUND_BYTES, (platform.system(), growth)


def test_thin_images_render_correct_pixels() -> None:
    """WP-1.7g finding 1: the reduction without a factor x factor expansion is still exact.

    A (1, 10) ramp 0..9 with max_dim=4 has f = ceil(10/4) = 3: blocks {0,1,2}, {3,4,5},
    {6,7,8}, {9} with means 1, 4, 7, 9; FULL stretch (lo 1, hi 9): t = 0, 3/8, 6/8, 1 ->
    0, floor(95.625+.5)=96, floor(191.25+.5)=191, 255. The transpose gives the same column.
    """
    ramp = np.arange(10.0).reshape(1, 10)
    result = render_quicklook(ramp, max_dim=4, percentiles=FULL)
    assert (result.width, result.height, result.downsample_factor) == (4, 1, 3)
    assert decode(result.png)[0, :, 0].tolist() == [0, 96, 191, 255]
    tall = render_quicklook(ramp.T, max_dim=4, percentiles=FULL)
    assert decode(tall.png)[:, 0, 0].tolist() == [0, 96, 191, 255]


def test_blocks_smaller_than_one_output_row_accumulate(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.7g finding 1: when a block holds fewer rows than ``f`` (tiny block budget), the
    running sums give the same image as one big block (no straddling mistake)."""
    rng = np.random.default_rng(np.random.SeedSequence(17))
    image = rng.uniform(0.0, 9.0, (37, 29))
    image[3, 4] = np.nan
    expected = render_quicklook(image, max_dim=5).png
    for samples in (29, 30 * 7, 29 * 3):  # 1 row, 7 rows, 3 rows per block; f = 8
        monkeypatch.setattr(ql, "_BLOCK_SAMPLES", samples)
        assert render_quicklook(image, max_dim=5).png == expected


def test_huge_float64_values_survive_block_means() -> None:
    """WP-1.7g finding 1: sums are scaled by an exact power of two, so averaging values near
    float64's maximum does not overflow to infinity (which would draw no-data).

    A 2 x 2 block of 1.7e308 has mean 1.7e308; the second block holds 0, so FULL gives 255, 0.
    """
    image = np.array([[1.7e308, 1.7e308, 0.0, 0.0], [1.7e308, 1.7e308, 0.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = render_quicklook(image, max_dim=2, percentiles=FULL)
    assert decode(result.png)[0, :, 0].tolist() == [255, 0]
    assert result.stretch[0] == (0.0, 1.7e308)


# ---------------------------------------------------------------- finding 2: lazy layers


class CountingArray:
    """A lazy layer's backing store that records every read (what ``ZarrLayer`` wraps)."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "float32") -> None:
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.reads: list[tuple[Any, ...]] = []

    def __getitem__(self, key: Any) -> np.ndarray[Any, Any]:
        key = key if isinstance(key, tuple) else (key,)
        rows = key[0]
        assert all(k == slice(None) for k in key[1:2])  # whole rows only
        bands = key[2] if len(key) > 2 else slice(0, 1)
        self.reads.append((rows.start, rows.stop, bands.start, bands.stop))
        n_rows = rows.stop - rows.start
        n_bands = bands.stop - bands.start
        shape = (
            (n_rows, self.shape[1], n_bands) if len(self.shape) == 3 else (n_rows, self.shape[1])
        )
        # value = source row index, so each output row has a known mean
        values = np.broadcast_to(
            np.arange(rows.start, rows.stop, dtype=self.dtype).reshape(
                (n_rows,) + (1,) * (len(shape) - 1)
            ),
            shape,
        )
        return np.array(values)  # a real copy: the memory is charged to the read


class _UnchangedGuard:
    """Stands in for the reader's store guard: the stand-in arrays have no store to change."""

    def check_unchanged(self, name: str) -> None:
        del name

    def hold(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()


UNCHANGED = _UnchangedGuard()


def lazy_layer(store: CountingArray, table: BandTable | None) -> ZarrLayer:
    return ZarrLayer(
        name="radiance",
        kind=LayerKind.RADIANCE,
        unit="W m-2 sr-1 nm-1",
        bands=table,
        nodata=None,
        description="",
        shape=tuple(store.shape),
        dtype=store.dtype,
        source_dtype="float32",
        chunks=(64, store.shape[1], 1),
        _array=store,
        _guard=UNCHANGED,
    )


def test_lazy_layer_rows_are_read_once_and_blocks_are_bounded() -> None:
    """WP-1.7g finding 2: each source row is read exactly once for an RGB quick-look (the
    three bands come from one read per block, not three), no read exceeds the block budget
    and peak memory stays near one block, not the layer.

    Layer: 3000 x 1000 x 8 float32 (96 MB). Bands 0, 2, 4 shown: span 5, so a block is
    4194304 // (1000 * 5) = 838 rows (4 blocks, 16.8 MB as float32). Bound on the tracemalloc
    peak: 4 blocks' worth would be the layer; allow 3 x one block as float32 (50 MB):
    measured about 1.9 x (the block, one band's float64 copy, masks and sums). The old code
    peaked near the whole layer's float64 working set.
    """
    store = CountingArray((3000, 1000, 8))
    table = BandTable(tuple(400.0 + 100.0 * i for i in range(8)), (10.0,) * 8, tuple("abcdefgh"))
    layer = lazy_layer(store, table)
    with peak_allocation() as peak:
        result = render_quicklook(layer, bands=(0, 2, 4), max_dim=100)
    reads = store.reads
    per_row = np.zeros(3000, dtype=int)
    for start, stop, b0, b1 in reads:
        per_row[start:stop] += 1
        assert (b0, b1) == (0, 5)  # one read covers all shown bands
        assert (stop - start) * 1000 * (b1 - b0) <= ql._BLOCK_SAMPLES  # largest single read
    assert per_row.tolist() == [1] * 3000
    assert len(reads) == 4
    block_bytes = 838 * 1000 * 5 * 4
    assert peak() < 3 * block_bytes
    assert peak() < 96_000_000 // 2  # and far below the layer itself
    # f = 30: the output rows are the means of source row indices 30 i .. 30 i + 29
    assert result.downsample_factor == 30
    lo, hi = result.stretch[0]
    assert lo == pytest.approx(14.5 + 30 * 0.02 * 99, rel=1e-12, abs=0)
    assert hi == pytest.approx(14.5 + 30 * 0.98 * 99, rel=1e-12, abs=0)


def test_lazy_two_dimensional_layer_reads_each_row_once() -> None:
    """WP-1.7g finding 2: a 2-D lazy layer is also read once per row, in bounded reads."""
    store = CountingArray((5000, 700))
    layer = ZarrLayer(
        name="x",
        kind=LayerKind.OTHER,
        unit="1",
        bands=None,
        nodata=None,
        description="",
        shape=(5000, 700),
        dtype=np.dtype("float32"),
        source_dtype="float32",
        chunks=(64, 700),
        _array=store,
        _guard=UNCHANGED,
    )
    render_quicklook(layer, max_dim=50)
    per_row = np.zeros(5000, dtype=int)
    for start, stop, _, _ in store.reads:
        per_row[start:stop] += 1
        assert (stop - start) * 700 <= ql._BLOCK_SAMPLES
    assert per_row.tolist() == [1] * 5000


# ---------------------------------------------------------------- finding 3: misleading renders


def test_int64_nodata_is_compared_in_integer_type() -> None:
    """WP-1.7g finding 3 (integer no-data): with nodata = 2**62 + 1 the valid neighbours 2**62
    and 2**62 + 2 are drawn, not magenta (in float64 all three are the same number).

    FULL stretch over the two valid values: lo = 2**62, hi = 2**62 + 2, so t = 0 and 1 and the
    pixels are 0 and 255; the middle pixel is the no-data colour.
    """
    data = np.array([[2**62, 2**62 + 1, 2**62 + 2]], dtype=np.int64)
    result = render_quicklook(data, nodata=2**62 + 1, percentiles=FULL)
    assert decode(result.png)[0].tolist() == [[0, 0, 0], MAGENTA, [255, 255, 255]]
    assert result.stretch[0] == (float(2**62), float(2**62 + 2))


def test_int64_nodata_on_a_layer_and_block_mean() -> None:
    """WP-1.7g finding 3: the same through a Layer, and in a block mean (f = 2): the 2 x 2
    block {2**62, nodata, 2**62 + 2, 2**62 + 2} has mean (2**62 + 2**62 + 2 + 2**62 + 2) / 3
    over its three valid samples; as a layer of kind OTHER it is block-averaged."""
    data = np.array([[2**62, 2**62 + 1], [2**62 + 2, 2**62 + 2]], dtype=np.int64)
    layer = Layer("x", data, LayerKind.OTHER, "1", nodata=2**62 + 1)
    result = render_quicklook(layer, max_dim=1, percentiles=FULL)
    assert result.downsample == "mean"
    assert decode(result.png)[0, 0].tolist() == [128, 128, 128]  # single valid value: mid grey
    assert result.stretch[0][0] == pytest.approx(2**62 * (1 + 4 / 3 * 2**-62), rel=1e-15)


def test_uint64_values_stay_distinct() -> None:
    """WP-1.7g finding 3 (stretch precision): uint64 2**60 .. 2**60 + 3 are subtracted from
    the smallest value in integer arithmetic before conversion: shifted 0..3, FULL stretch
    t = v / 3 -> 0, 85, 170, 255 (floor(255/3 + .5) = 85, floor(510/3 + .5) = 170)."""
    data = (np.uint64(2**60) + np.arange(4, dtype=np.uint64)).reshape(1, 4)
    result = render_quicklook(data, percentiles=FULL)
    assert decode(result.png)[0, :, 0].tolist() == [0, 85, 170, 255]
    # default percentiles: lo = 0.06, hi = 2.94 (linear, n = 4): t = (v - .06) / 2.88
    # -> 0, (.94/2.88 = .3264 -> 83), (1.94/2.88 = .6736 -> 172), 1 -> 255
    default = render_quicklook(data)
    assert decode(default.png)[0, :, 0].tolist() == [0, 83, 172, 255]


def test_int64_extremes_and_negative_values_stretch() -> None:
    """WP-1.7g finding 3: int64 spanning its full range is shifted without overflow:
    -2**63, 0, 2**63 - 1 under FULL: shifted 0, 2**63, 2**64 - 1 -> t = 0, .5, 1 -> 0, 128, 255."""
    data = np.array([[-(2**63), 0, 2**63 - 1]], dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = render_quicklook(data, percentiles=FULL)
    assert decode(result.png)[0, :, 0].tolist() == [0, 128, 255]
    assert result.stretch[0] == (-(2.0**63), 2.0**63)


def test_float64_range_beyond_the_maximum_difference_renders_without_warning() -> None:
    """WP-1.7g finding 3: ``hi - lo`` of +-1.7e308 overflows float64; the stretch halves its
    terms. FULL on (-1.7e308, 0, 1.7e308): t = 0, .5, 1 -> 0, floor(127.5 + .5) = 128, 255.
    Default percentiles (2, 98 of three values): lo = -1.7e308 * 0.96 + 0 * 0.04, so the
    outer pixels are 0 and 255 again."""
    data = np.array([[-1.7e308, 0.0, 1.7e308]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = render_quicklook(data, percentiles=FULL)
        default = render_quicklook(data)
    assert decode(full.png)[0, :, 0].tolist() == [0, 128, 255]
    assert full.stretch[0] == (-1.7e308, 1.7e308)
    assert decode(default.png)[0, :, 0].tolist() == [0, 128, 255]


def test_percentile_interpolation_of_adjacent_extremes_cannot_overflow() -> None:
    """WP-1.7g finding 3: with two values -1.7e308 and 1.7e308 the default percentiles 2 and 98
    interpolate between neighbours whose difference overflows: written as a (1 - w) + b w,
    lo = -1.7e308 * 0.96 and hi = +1.7e308 * 0.96 (0.98 - 0.02 = 0.96), both finite. The
    pixels are below lo and above hi: levels 0 and 255."""
    data = np.array([[-1.7e308, 1.7e308]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = render_quicklook(data)
    assert decode(result.png)[0, :, 0].tolist() == [0, 255]
    lo, hi = result.stretch[0]
    assert lo == pytest.approx(-1.7e308 * 0.96, rel=1e-12, abs=0)
    assert hi == pytest.approx(1.7e308 * 0.96, rel=1e-12, abs=0)


def test_mask_layers_are_downsampled_by_nearest_sample() -> None:
    """WP-1.7g finding 3 (categorical): a mask never gets an averaged, invented class.

    5 x 5 class ids ``5 r + c`` with max_dim = 2: f = 3, output 2 x 2. Nearest picks, per
    direction, offset min(3, remaining) // 2 into each block: starts 0 and 3 give indices 1
    and 4 (the last block has 2 samples, offset 1). The picks are (1,1), (1,4), (4,1), (4,4)
    = 6, 9, 21, 24. FULL: t = (v - 6) / 18 -> 0, 3/18 -> 42.5+.5 = 43, 15/18 -> 212.5 + .5
    -> 213, 255.
    """
    labels = (np.arange(5)[:, None] * 5 + np.arange(5)[None, :]).astype(np.int32)
    layer = Layer("labels", labels, LayerKind.MASK, "1", nodata=-1)
    result = render_quicklook(layer, max_dim=2, percentiles=FULL)
    assert result.downsample == "nearest"
    assert result.downsample_factor == 3
    assert decode(result.png)[:, :, 0].tolist() == [[0, 43], [213, 255]]
    assert result.stretch[0] == (6.0, 24.0)


def test_zero_ten_mask_never_shows_an_averaged_class() -> None:
    """WP-1.7g finding 3: a 0/10 class map downsampled 2 x 2 has only the levels of 0 and 10
    (never the 2.5 a block mean gives, which FULL would draw as 64), unless the caller asks
    for ``categorical=False``.

    Nearest offset 1 into each 2 x 2 block picks (1, 1) = 10, (1, 3) = 10, (3, 1) = 0 and
    (3, 3) = 0 from the map below.
    """
    classes = np.array([[0, 0, 0, 0], [0, 10, 0, 10], [0, 0, 10, 0], [0, 0, 0, 0]], dtype=np.uint8)
    layer = Layer("c", classes, LayerKind.MASK, "1")
    nearest = render_quicklook(layer, max_dim=2, percentiles=FULL)
    assert decode(nearest.png)[:, :, 0].tolist() == [[255, 255], [0, 0]]
    averaged = render_quicklook(layer, max_dim=2, percentiles=FULL, categorical=False)
    # block means 2.5, 2.5, 0, 2.5 (each block holds one 10 among four samples)
    assert averaged.downsample == "mean"
    assert averaged.stretch[0][1] == 2.5
    assert render_quicklook(classes, max_dim=2, percentiles=FULL).downsample == "mean"
    assert render_quicklook(classes, max_dim=2, categorical=True).downsample == "nearest"


def test_radiance_layers_keep_the_mean_and_full_resolution_reports_mean() -> None:
    """WP-1.7g finding 3: radiance-like layers are averaged (2 x 2 block 1, 2, 3, 4 -> 2.5);
    a mask at full resolution is not downsampled, so it reports ``mean`` (no resampling)."""
    block = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    layer = Layer(
        "r",
        block[:, :, None].repeat(3, axis=2),
        LayerKind.RADIANCE,
        "W m-2 sr-1 nm-1",
        BandTable((640.0, 550.0, 460.0), (10.0,) * 3, ("r", "g", "b")),
    )
    result = render_quicklook(layer, max_dim=1, percentiles=FULL)
    assert result.downsample == "mean"
    assert result.stretch[0] == (2.5, 2.5)
    mask = Layer("m", np.array([[1, 2]], dtype=np.int8), LayerKind.MASK, "1")
    assert render_quicklook(mask, percentiles=FULL).downsample == "mean"


def test_bad_categorical_option_is_rejected() -> None:
    """WP-1.7g finding 3: ``categorical`` must be a bool or None."""
    with pytest.raises(InvalidProductError, match="categorical"):
        render_quicklook(np.ones((2, 2)), categorical="yes")  # type: ignore[arg-type]


class LabelStore:
    """A 2-D integer backing store that records the row ranges read."""

    def __init__(self, labels: np.ndarray[Any, Any]) -> None:
        self.labels = labels
        self.shape = labels.shape
        self.dtype = labels.dtype
        self.reads: list[tuple[int, int]] = []

    def __getitem__(self, key: slice) -> np.ndarray[Any, Any]:
        self.reads.append((key.start, key.stop))
        return self.labels[key]


def test_nearest_reads_each_row_once_and_keeps_nodata() -> None:
    """WP-1.7g findings 2 and 3: a lazy mask is read once per row in nearest mode too, and a
    picked sample equal to the integer no-data value is shown as no-data.

    12 x 5 labels ``(5 r + c) % 7``, nodata 3, max_dim 2: f = 6, output 2 x 1. Rows picked:
    starts 0 and 6, offset min(6, remaining) // 2 = 3: rows 3 and 9. Column: start 0, offset
    min(6, 5) // 2 = 2. Values: (5*3 + 2) % 7 = 3 (nodata -> magenta) and (5*9 + 2) % 7 = 5.
    """
    labels = ((np.arange(12)[:, None] * 5 + np.arange(5)[None, :]) % 7).astype(np.int32)
    store = LabelStore(labels)
    layer = ZarrLayer(
        name="labels",
        kind=LayerKind.MASK,
        unit="1",
        bands=None,
        nodata=3,
        description="",
        shape=(12, 5),
        dtype=np.dtype("int32"),
        source_dtype="int32",
        chunks=(4, 5),
        _array=store,
        _guard=UNCHANGED,
    )
    result = render_quicklook(layer, max_dim=2, percentiles=FULL)
    assert result.downsample_factor == 6
    assert sorted(r for start, stop in store.reads for r in range(start, stop)) == list(range(12))
    assert (labels[3, 2], labels[9, 2]) == (3, 5)
    pixels = decode(result.png)
    assert pixels[0, 0].tolist() == MAGENTA
    assert pixels[1, 0].tolist() == [128, 128, 128]  # single valid value: constant -> mid grey


# ---------------------------------------------------------------- finding 4: naming


def test_function_and_module_names_no_longer_collide() -> None:
    """WP-1.7g finding 4: ``orss.io.quicklook`` is the module, the function is
    ``render_quicklook`` (no alias), and ``write_quicklook`` is unchanged."""
    assert isinstance(orss.io.quicklook, types.ModuleType)
    assert orss.io.render_quicklook is ql.render_quicklook
    assert orss.io.write_quicklook is ql.write_quicklook
    assert "render_quicklook" in orss.io.__all__
    assert "quicklook" not in orss.io.__all__
    assert not hasattr(ql, "quicklook")
