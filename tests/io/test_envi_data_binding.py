"""WP-1.7g finding 8: the ENVI data file is bound to its header by a SHA-256 line."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.io.conftest import make_product, make_provenance, peak_allocation

import orss.io.envi as envi
from orss.errors import CorruptProductError
from orss.io import BandTable, Layer, LayerKind, Product, read_envi, write_envi

DIGEST_LINE = re.compile(r"^orss data sha256 = ([0-9a-f]{64})$", re.MULTILINE)


def bundle(tmp_path: Path, **kwargs: Any) -> Path:
    return write_envi(make_product(), "radiance", tmp_path, "b", **kwargs)


def header_digest(out: Path) -> str:
    match = DIGEST_LINE.search((out / "radiance.hdr").read_text())
    assert match, "the header must have an 'orss data sha256' line"
    return match.group(1)


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
@pytest.mark.parametrize("byte_order", ["little", "big"])
def test_writer_records_the_sha256_of_the_data_file(
    tmp_path: Path, interleave: str, byte_order: str
) -> None:
    """WP-1.7g finding 8: the header's ``orss data sha256`` equals the SHA-256 of the ``.img``
    file's bytes (computed here with hashlib from the file), for every interleave and byte
    order, and the bundle reads back equal."""
    product = make_product()
    out = write_envi(
        product,
        "radiance",
        tmp_path,
        "b",
        interleave=interleave,
        byte_order=byte_order,  # type: ignore[arg-type]
    )
    assert header_digest(out) == hashlib.sha256((out / "radiance.img").read_bytes()).hexdigest()
    back = read_envi(out)
    assert np.array_equal(back["radiance"].data, product["radiance"].data, equal_nan=True)


def test_swapped_data_file_is_refused(tmp_path: Path) -> None:
    """WP-1.7g finding 8: replacing the ``.img`` (same size) under an intact header and
    provenance is refused with a specific error, not returned with the original provenance."""
    out = bundle(tmp_path)
    size = (out / "radiance.img").stat().st_size
    (out / "radiance.img").write_bytes(bytes(size))  # foreign data of the right size
    with pytest.raises(CorruptProductError, match=r"'orss data sha256'.*replaced or altered"):
        read_envi(out)


def test_a_single_flipped_bit_of_the_data_is_refused(tmp_path: Path) -> None:
    """WP-1.7g finding 8: the smallest alteration of the true data is caught too."""
    out = bundle(tmp_path)
    raw = bytearray((out / "radiance.img").read_bytes())
    raw[len(raw) // 2] ^= 1
    (out / "radiance.img").write_bytes(bytes(raw))
    with pytest.raises(CorruptProductError, match="does not match the SHA-256"):
        read_envi(out / "radiance.hdr")


def test_uppercase_digest_is_accepted_and_a_wrong_one_is_not(tmp_path: Path) -> None:
    """WP-1.7g finding 8: the digest may be written in upper case; a different digest, or text
    that is not 64 hex digits, is refused."""
    out = bundle(tmp_path)
    header = out / "radiance.hdr"
    text = header.read_text()
    digest = header_digest(out)
    header.write_text(text.replace(digest, digest.upper()))
    assert read_envi(out).provenance is not None
    header.write_text(text.replace(digest, "0" * 64))
    with pytest.raises(CorruptProductError, match="does not match the SHA-256"):
        read_envi(out)
    for bad in ("abc", "g" * 64, digest + "0"):
        header.write_text(text.replace(digest, bad))
        with pytest.raises(CorruptProductError, match="64 hexadecimal digits"):
            read_envi(out)


def test_third_party_header_without_the_line_reads_as_before(tmp_path: Path) -> None:
    """WP-1.7g finding 8: a header written by other software (no ORSS lines) reads, data
    unverified. (WP-1.7i item 9: an ORSS header whose digest line was removed no longer does:
    see test_orss_header_without_the_digest_line_is_refused.)"""
    header = tmp_path / "h.hdr"
    header.write_text(
        "ENVI\nsamples = 3\nlines = 2\nbands = 1\nheader offset = 0\nfile type = ENVI Standard\n"
        "data type = 1\ninterleave = bsq\nbyte order = 0\n"
    )
    (tmp_path / "h.img").write_bytes(bytes(range(6)))
    assert read_envi(header)["h"].data[1, 2, 0] == 5


def test_orss_header_without_the_digest_line_is_refused(tmp_path: Path) -> None:
    """WP-1.7i item 9: deleting the 'orss data sha256' line from an ORSS header (so foreign
    data could be read under the original provenance) is refused with CorruptProductError that
    says what to do; a header with no 'orss' line at all still reads."""
    out = bundle(tmp_path)
    text = (out / "radiance.hdr").read_text()
    (out / "radiance.hdr").write_text(DIGEST_LINE.sub("", text))
    (out / "radiance.img").write_bytes(bytes((out / "radiance.img").stat().st_size))
    with pytest.raises(CorruptProductError, match="orss data sha256"):
        read_envi(out)
    with pytest.raises(CorruptProductError, match="orss data sha256"):
        read_envi(out, mmap=True)  # the rule is about the header, not about hashing
    # the same with any one orss line left (a partial edit): still refused
    lines = [x for x in text.splitlines() if not x.startswith("orss data sha256")]
    only_name = [x for x in lines if not x.startswith("orss ") or x.startswith("orss provenance")]
    (out / "radiance.hdr").write_text("\n".join(only_name) + "\n")
    with pytest.raises(CorruptProductError, match="orss data sha256"):
        read_envi(out)
    # removing every orss line makes it a third-party file: reads, without provenance
    third = [x for x in lines if not x.startswith("orss ")]
    (out / "radiance.hdr").write_text("\n".join(third) + "\n")
    (out / "radiance.provenance.json").unlink()
    assert read_envi(out)["radiance"].data.shape == (6, 5, 4)


def test_mmap_does_not_verify_the_data_file(tmp_path: Path) -> None:
    """WP-1.7g finding 8: a memory map skips the digest (a full read would defeat the map): a
    swapped file maps without error, and the docstring says so."""
    out = bundle(tmp_path)
    size = (out / "radiance.img").stat().st_size
    (out / "radiance.img").write_bytes(bytes(size))
    mapped = read_envi(out, mmap=True)["radiance"].data
    assert float(np.abs(mapped).sum()) == 0.0  # the foreign (zero) data
    with pytest.raises(CorruptProductError):
        read_envi(out)
    assert "does not verify the data file's" in " ".join((read_envi.__doc__ or "").split())


def test_digest_covers_header_offset_bytes(tmp_path: Path) -> None:
    """WP-1.7g finding 8: if a header has ``header offset`` > 0 the digest covers the whole
    file, skipped bytes included: prefixing 16 bytes and recording the matching digest reads;
    altering a prefix byte is refused."""
    out = bundle(tmp_path)
    img = out / "radiance.img"
    header = out / "radiance.hdr"
    prefixed = b"P" * 16 + img.read_bytes()
    img.write_bytes(prefixed)
    text = header.read_text().replace("header offset = 0", "header offset = 16")
    old = header_digest(out)
    header.write_text(text.replace(old, hashlib.sha256(prefixed).hexdigest()))
    assert read_envi(out)["radiance"].shape == (6, 5, 4)
    img.write_bytes(b"Q" + prefixed[1:])
    with pytest.raises(CorruptProductError, match="does not match the SHA-256"):
        read_envi(out)


REAL_SHA256 = hashlib.sha256


class CountingSha256:
    """``hashlib.sha256`` stand-in that totals the bytes fed to it."""

    total = 0

    def __init__(self, data: bytes = b"") -> None:
        self._inner = REAL_SHA256()
        self.update(data)

    def update(self, data: Any) -> None:
        CountingSha256.total += len(memoryview(data).cast("B"))
        self._inner.update(data)

    def hexdigest(self) -> str:
        return self._inner.hexdigest()


def big_product() -> Any:
    rng = np.random.default_rng(np.random.SeedSequence(8))
    data = rng.uniform(size=(256, 256, 16)).astype(np.float32)  # 4 MiB
    table = BandTable(tuple(400.0 + 10 * i for i in range(16)), None, None)
    layer = Layer("radiance", data, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", table)
    return Product((layer,), make_provenance())


@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
def test_digest_is_computed_from_the_bytes_in_hand_without_a_second_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interleave: str
) -> None:
    """WP-1.7g finding 8: writing hashes each chunk once as it is written, and reading hashes
    each byte once as it is read: the total fed to SHA-256 is exactly the data file (4 MiB)
    plus the small provenance file, and reading allocates one copy of the data.

    Memory bound: one array of the data (4 MiB) plus the file-order raw buffer is the same
    allocation; tracemalloc peak < 1.5 x data size (a second copy would give >= 2 x).
    """
    product = big_product()
    nbytes = 256 * 256 * 16 * 4
    monkeypatch.setattr(envi.hashlib, "sha256", CountingSha256)
    CountingSha256.total = 0
    out = write_envi(product, "radiance", tmp_path, "b", interleave=interleave)  # type: ignore[arg-type]
    provenance_size = len(product.provenance.to_json_bytes())  # type: ignore[union-attr]
    assert CountingSha256.total == nbytes + provenance_size
    CountingSha256.total = 0
    with peak_allocation() as peak:
        back = read_envi(out)
    assert CountingSha256.total == nbytes + provenance_size
    assert peak() < 1.5 * nbytes
    assert back["radiance"].shape == (256, 256, 16)
