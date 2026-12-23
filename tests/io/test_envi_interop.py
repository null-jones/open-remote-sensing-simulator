"""WP-1.7f: ENVI reader fixes (M3, M6, m3, m6 and the test gaps found by mutation).

Every test names the review finding it closes. Files only under ``tmp_path``.
"""

from __future__ import annotations

import errno
import os
import re
import stat
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.io.conftest import make_product

import orss.io._fs as fs
from orss.errors import (
    CorruptProductError,
    OrssError,
    ProductAccessError,
    ProductNotFoundError,
    UnsafePathError,
    UnsupportedProductError,
)
from orss.io import DEFAULT_READ_LIMITS, read_envi, write_envi, write_zarr
from orss.io.envi import parse_envi_header

not_root = pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)

BASE = (
    "ENVI\nsamples = 3\nlines = 2\nbands = 2\nheader offset = 0\ndata type = {code}\n"
    "interleave = bsq\nbyte order = 0\n"
)


def put(
    tmp_path: Path, extra: str = "", *, code: int = 1, data: bytes | None = None, bom: bool = False
) -> Path:
    """A hand-written third-party ENVI file ``h.hdr`` + ``h.img`` (3 samples x 2 lines x 2)."""
    size = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 12: 2}[code]
    header = tmp_path / "h.hdr"
    text = (BASE.format(code=code) + extra).encode()
    header.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text)
    (tmp_path / "h.img").write_bytes(data if data is not None else bytes(12 * size))
    return header


def bundle(tmp_path: Path) -> Path:
    return write_envi(make_product(), "radiance", tmp_path, "b")


# ------------------------------------------------------------------ M3: linear parsing


def _brace_header(separator: bytes, size: int) -> bytes:
    head = (
        b"ENVI\nsamples = 2\nlines = 2\nbands = 1\ndata type = 1\ninterleave = bsq\n"
        b"byte order = 0\nwavelength = {"
    )
    tail = b"}\n"
    count = (size - len(head) - len(tail)) // len(separator)
    return head + separator * count + tail


def _cpu_seconds(parse: Callable[[bytes], object], data: bytes) -> float:
    """Processor time of ``parse(data)``: the best of three, each timed over enough calls to
    last 0.2 s (the clock of Windows counts in steps of 15.6 ms)."""
    best = float("inf")
    for _ in range(3):
        calls, spent, start = 0, 0.0, time.process_time()
        while spent < 0.2:
            parse(data)
            calls += 1
            spent = time.process_time() - start
        best = min(best, spent / calls)
    return best


@pytest.mark.parametrize(
    ("separator", "lines"), [(b"1\n", 520_000), (b"\f", 1_040_000)], ids=["newline", "formfeed"]
)
def test_header_at_the_size_limit_with_one_brace_field_parses_in_linear_time(
    separator: bytes, lines: int
) -> None:
    """M3: a header of exactly max_header_bytes holding a brace field over about a million lines
    parses in time proportional to its size. Eight times the size takes about 8 times as long with
    a linear parser and about 64 times with a quadratic one; the bound of 24 is a factor of about
    2.7 from both. Processor time is used, best of three, so that a busy machine does not matter
    (a limit of 2 s of clock time once failed on a slow CI runner)."""
    data = _brace_header(separator, DEFAULT_READ_LIMITS.max_header_bytes)
    assert len(data) <= DEFAULT_READ_LIMITS.max_header_bytes
    assert len(data) > DEFAULT_READ_LIMITS.max_header_bytes - len(separator)
    assert data.count(separator) > lines
    assert "wavelength" in parse_envi_header(data).fields
    small = _brace_header(separator, DEFAULT_READ_LIMITS.max_header_bytes // 8)
    growth = _cpu_seconds(parse_envi_header, data) / _cpu_seconds(parse_envi_header, small)
    assert growth < 24.0, f"8 times the size took {growth:.1f} times as long"


def test_brace_field_across_many_lines_keeps_its_values() -> None:
    """M3: the linear parser returns the same values as before for a multi-line list."""
    data = _brace_header(b"1,\n", 4000).replace(b",\n}", b"}")
    values = parse_envi_header(data).fields["wavelength"]
    assert set(values) == {"1"}
    assert len(values) == data.count(b",") + 1


# ------------------------------------------------------------------ M6: mmap default


def _is_mapped(array: np.ndarray[Any, Any]) -> bool:
    node: Any = array
    while node is not None:
        if isinstance(node, np.memmap):
            return True
        node = getattr(node, "base", None)
    return False


def test_default_read_is_not_memory_mapped_and_survives_truncation(tmp_path: Path) -> None:
    """M6: with the default (mmap=False) the data are in memory; truncating the file after the
    read leaves the arrays intact and usable (a memory map would die with SIGBUS)."""
    product = make_product()
    out = write_envi(product, "radiance", tmp_path, "b")
    layer = read_envi(out)["radiance"]
    expected = product["radiance"].data.copy()
    assert not _is_mapped(layer.data)
    (out / "radiance.img").write_bytes(b"")  # truncate in place
    assert np.array_equal(layer.data, expected, equal_nan=True)
    assert float(np.nansum(layer.data)) == pytest.approx(float(np.nansum(expected)), rel=1e-6)


def test_mmap_is_still_available_and_its_hazard_documented(tmp_path: Path) -> None:
    """M6: mmap=True gives a memory map; the docstring says plainly what can go wrong."""
    out = bundle(tmp_path)
    assert _is_mapped(read_envi(out, mmap=True)["radiance"].data)
    doc = read_envi.__doc__ or ""
    assert "SIGBUS" in doc
    assert "truncated" in doc
    assert "local files" in doc


def test_default_read_still_obeys_the_layer_size_limit(tmp_path: Path) -> None:
    """M6: reading into memory is bounded by ReadLimits.max_layer_bytes before any allocation."""
    from orss.errors import LimitExceededError
    from orss.io import ReadLimits

    out = bundle(tmp_path)
    with pytest.raises(LimitExceededError, match="per-layer limit"):
        read_envi(out, limits=ReadLimits(max_layer_bytes=16))


# ------------------------------------------------------------------ m3: reader OS errors


@not_root
def test_header_inside_a_directory_without_search_permission(tmp_path: Path) -> None:
    """m3: read_envi on a header in an unsearchable directory raises an ORSS error, with the
    OSError as the cause and the path named."""
    folder = tmp_path / "locked"
    folder.mkdir()
    header = put(folder)
    folder.chmod(0)
    try:
        with pytest.raises(ProductAccessError, match="locked") as info:
            read_envi(header)
    finally:
        folder.chmod(stat.S_IRWXU)
    assert isinstance(info.value.__cause__, PermissionError)
    assert isinstance(info.value, OrssError)


@not_root
def test_directory_argument_that_cannot_be_listed(tmp_path: Path) -> None:
    """m3: a bundle directory that cannot be listed raises ProductAccessError."""
    out = bundle(tmp_path)
    out.chmod(stat.S_IXUSR)
    try:
        with pytest.raises(ProductAccessError) as info:
            read_envi(out)
    finally:
        out.chmod(stat.S_IRWXU)
    assert isinstance(info.value.__cause__, PermissionError)


def test_read_failure_in_the_middle_of_a_file_is_an_orss_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3: an I/O error while reading the header becomes ProductAccessError."""
    header = put(tmp_path)
    real_open = fs.open_untrusted

    class Failing:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def read(self, _n: int = -1) -> bytes:
            raise OSError(errno.EIO, "disk")

        def __enter__(self) -> Failing:
            return self

        def __exit__(self, *exc: object) -> None:
            self.inner.close()

    def opener(path: Path, what: str) -> Any:
        handle, size = real_open(path, what)
        return Failing(handle), size

    monkeypatch.setattr(fs, "open_untrusted", opener)
    with pytest.raises(ProductAccessError, match="disk"):
        fs.read_untrusted(header, "ENVI header", 1000)


def test_overlong_header_path_is_an_orss_error(tmp_path: Path) -> None:
    """m3: a path component beyond NAME_MAX raises an ORSS error, not OSError."""
    with pytest.raises(OrssError):
        read_envi(tmp_path / ("h" * 300 + ".hdr"))


# ------------------------------------------------------------------ m6: interoperability


def test_header_with_utf8_byte_order_mark_is_read(tmp_path: Path) -> None:
    """m6: a header starting with a UTF-8 BOM is accepted (Windows tools write one)."""
    layer = read_envi(put(tmp_path, bom=True))["h"]
    assert layer.shape == (2, 3, 2)
    assert parse_envi_header(b"\xef\xbb\xbf" + BASE.format(code=1).encode()).samples == 3


@pytest.mark.parametrize("units", ["Unknown", "UNKNOWN", "unknown"])
def test_unknown_wavelength_units_drop_the_band_table(tmp_path: Path, units: str) -> None:
    """m6: 'wavelength units = Unknown' (any case) is accepted; since no unit is stated the
    wavelengths are never guessed to be nanometres: the layer has no band table at all."""
    extra = (
        f"wavelength units = {units}\nwavelength = {{500, 600}}\nfwhm = {{10, 10}}\n"
        "band names = {a, b}\n"
    )
    layer = read_envi(put(tmp_path, extra))["h"]
    assert layer.bands is None
    assert layer.shape == (2, 3, 2)


def test_other_wavelength_units_are_still_unsupported_and_known_ones_convert(
    tmp_path: Path,
) -> None:
    """m6 control: only 'Unknown' is lenient; micrometres still convert and other words fail."""
    ok = read_envi(put(tmp_path, "wavelength units = Micrometers\nwavelength = {0.5, 0.6}\n"))["h"]
    assert ok.bands is not None
    assert ok.bands.centre_nm == pytest.approx((500.0, 600.0), rel=1e-12, abs=0)
    with pytest.raises(UnsupportedProductError, match="furlongs"):
        read_envi(put(tmp_path, "wavelength units = Furlongs\nwavelength = {1, 2}\n"))


def float_data(values: list[float], dtype: str = "<f4") -> bytes:
    return np.asarray(values, dtype=dtype).tobytes()


def test_float_ignore_value_nan_is_nodata(tmp_path: Path) -> None:
    """m6: 'data ignore value = nan' on a float file gives nodata NaN (it was dropped)."""
    layer = read_envi(put(tmp_path, "data ignore value = NaN\n", code=4))["h"]
    assert layer.nodata is not None
    assert np.isnan(layer.nodata)


def test_float_ignore_sentinel_becomes_nan(tmp_path: Path) -> None:
    """m6: a finite 'data ignore value' of a float file is honoured: matching samples become NaN
    (ORSS never stores a sentinel), the others are unchanged."""
    values = [1.5, -9999.0, 2.5, -9999.0, 3.5, 4.5, 5.5, 6.5, -9999.0, 7.5, 8.5, 9.5]
    header = put(tmp_path, "data ignore value = -9999\n", code=4, data=float_data(values))
    layer = read_envi(header)["h"]
    assert layer.nodata is not None
    assert np.isnan(layer.nodata)
    expected = np.asarray(values, np.float32).reshape(2, 2, 3)
    expected[expected == -9999.0] = np.nan
    assert np.array_equal(np.asarray(layer.data).transpose(2, 0, 1), expected, equal_nan=True)
    with pytest.raises(UnsupportedProductError, match="mmap=False"):
        read_envi(header, mmap=True)


def test_float_ignore_value_must_be_a_number(tmp_path: Path) -> None:
    """m6: junk or infinite float ignore values are refused with a specific error."""
    for bad in ("inf", "banana", "1_0", ""):
        with pytest.raises(CorruptProductError, match="data ignore value"):
            read_envi(put(tmp_path, f"data ignore value = {bad}\n", code=4))


@pytest.mark.parametrize(("text", "value"), [("0", 0), ("0.0", 0), ("7.", 7), ("1e2", 100)])
def test_integer_ignore_value_written_as_float_is_accepted(
    tmp_path: Path, text: str, value: int
) -> None:
    """m6: an integer file's ignore value may be written as a float with no fractional part."""
    assert read_envi(put(tmp_path, f"data ignore value = {text}\n"))["h"].nodata == value


@pytest.mark.parametrize("text", ["0.5", "255.5", "256", "-1", "1e50", "1_0", "0x10", "inf", "nan"])
def test_integer_ignore_value_fractional_or_out_of_range_is_refused(
    tmp_path: Path, text: str
) -> None:
    """m6: a value with a fractional part, or outside the uint8 range, is still refused."""
    with pytest.raises(CorruptProductError):
        read_envi(put(tmp_path, f"data ignore value = {text}\n"))


def test_directory_with_a_zarr_store_and_a_header_is_refused(tmp_path: Path) -> None:
    """m6: a directory holding anything but one ENVI bundle is refused (Zarr store plus .hdr)."""
    folder = tmp_path / "mixed"
    folder.mkdir()
    put(folder)
    write_zarr(make_product(), folder, "s.zarr")
    with pytest.raises(CorruptProductError, match=r"s\.zarr"):  # WP-1.7i item 6: extra entry
        read_envi(folder)
    assert read_envi(folder / "h.hdr")["h"].shape == (2, 3, 2)  # the file itself still reads


def test_directory_with_extra_file_or_two_bundles_is_refused(tmp_path: Path) -> None:
    """m6: extra files, a second bundle's data file, and very full directories are refused."""
    out = bundle(tmp_path)
    assert read_envi(out)["radiance"].shape == (6, 5, 4)
    (out / "notes.txt").write_bytes(b"x")
    with pytest.raises(CorruptProductError, match=r"notes\.txt"):  # WP-1.7i item 6
        read_envi(out)
    (out / "notes.txt").unlink()
    for index in range(10):
        (out / f"f{index}.txt").write_bytes(b"x")
    with pytest.raises(UnsupportedProductError, match="more than"):
        read_envi(out)


def test_directory_with_a_third_party_bundle_reads(tmp_path: Path) -> None:
    """m6 control: header + data file (any known suffix) in a directory is one bundle."""
    folder = tmp_path / "tp"
    folder.mkdir()
    put(folder)
    assert read_envi(folder)["h"].shape == (2, 3, 2)


def _strip(header: Path, *prefixes: str) -> None:
    lines = header.read_text().splitlines(keepends=True)
    header.write_text("".join(x for x in lines if not x.startswith(prefixes)))


def test_sidecar_not_bound_by_the_header_is_refused_by_default(tmp_path: Path) -> None:
    """m6: a provenance file named by the header but without an 'orss provenance sha256' line is
    refused with a message saying it is not bound; a parameter reads without provenance."""
    out = bundle(tmp_path)
    _strip(out / "radiance.hdr", "orss provenance sha256")
    with pytest.raises(CorruptProductError, match="not bound"):
        read_envi(out)
    product = read_envi(out, ignore_unbound_provenance=True)
    assert product.provenance is None
    assert product["radiance"].shape == (6, 5, 4)


def test_sidecar_next_to_a_header_that_does_not_mention_it_is_refused(tmp_path: Path) -> None:
    """m6: a '<stem>.provenance.json' beside a header with no provenance lines at all is also
    not bound."""
    out = bundle(tmp_path)
    _strip(out / "radiance.hdr", "orss provenance")
    with pytest.raises(CorruptProductError, match="not bound"):
        read_envi(out / "radiance.hdr")
    assert read_envi(out / "radiance.hdr", ignore_unbound_provenance=True).provenance is None


def test_uppercase_digest_in_the_header_is_accepted(tmp_path: Path) -> None:
    """m6: the SHA-256 may be written in uppercase hex; a wrong digest is still refused."""
    out = bundle(tmp_path)
    header = out / "radiance.hdr"
    text = header.read_text()
    match = re.search(r"orss provenance sha256 = ([0-9a-f]{64})", text)
    assert match
    digest = match.group(1)
    header.write_text(text.replace(digest, digest.upper()))
    assert read_envi(out).provenance is not None
    header.write_text(text.replace(digest, "0" * 64))
    with pytest.raises(CorruptProductError, match="does not match"):
        read_envi(out)


def test_read_untrusted_reads_in_bounded_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m6: read_untrusted never asks for the whole limit at once; it reads in pieces of at most
    READ_PIECE_BYTES (a read(limit + 1) preallocates the limit)."""
    path = tmp_path / "f.bin"
    payload = os.urandom(3 * fs.READ_PIECE_BYTES + 17)
    path.write_bytes(payload)
    sizes: list[int] = []
    real_open = fs.open_untrusted

    class Spy:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def read(self, n: int = -1) -> bytes:
            sizes.append(n)
            return bytes(self.inner.read(n))

        def __enter__(self) -> Spy:
            return self

        def __exit__(self, *exc: object) -> None:
            self.inner.close()

    def opener(p: Path, what: str) -> Any:
        handle, size = real_open(p, what)
        return Spy(handle), size

    monkeypatch.setattr(fs, "open_untrusted", opener)
    assert fs.read_untrusted(path, "file", 10**12) == payload
    assert sizes
    assert all(0 < n <= fs.READ_PIECE_BYTES for n in sizes)


def test_read_untrusted_stops_at_limit_plus_one(tmp_path: Path) -> None:
    """m6: a file that is exactly the limit reads; one byte more is refused."""
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 200_000)
    assert len(fs.read_untrusted(path, "file", 200_000)) == 200_000
    from orss.errors import LimitExceededError

    with pytest.raises(LimitExceededError):
        fs.read_untrusted(path, "file", 199_999)


# ------------------------------------------------------------------ gaps found by mutation


def test_nul_byte_in_header_is_refused(tmp_path: Path) -> None:
    """Mutation gap: a NUL anywhere in the header is refused as binary data."""
    header = put(tmp_path)
    header.write_bytes(header.read_bytes() + b"; comment\x00\n")
    with pytest.raises(CorruptProductError, match="NUL"):
        read_envi(header)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_dangling_symlink_in_place_of_the_data_file_is_refused(tmp_path: Path) -> None:
    """Mutation gap: a dangling symlink where the data file belongs gives an ORSS error and
    nothing is read through it."""
    header = put(tmp_path)
    (tmp_path / "h.img").unlink()
    (tmp_path / "h.img").symlink_to(tmp_path / "nowhere.bin")
    with pytest.raises((UnsafePathError, ProductNotFoundError)):
        read_envi(header)
    assert not (tmp_path / "nowhere.bin").exists()
