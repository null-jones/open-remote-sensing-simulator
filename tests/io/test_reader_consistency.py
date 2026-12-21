"""WP-1.7h items 3 and 4: ``read_zarr`` raises only package errors for file-system failures,
and the same defect gives the same exception class from both readers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.io.conftest import make_product

from orss.errors import (
    CorruptProductError,
    LimitExceededError,
    ProductAccessError,
    ProductNotFoundError,
    TruncatedDataError,
    UnsafePathError,
    UnsupportedProductError,
)
from orss.io import ReadLimits, read_envi, read_zarr, write_envi, write_zarr

not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")


# ------------------------------------------------------------------ item 3: read_zarr wraps OSError


@not_root
def test_store_in_directory_without_search_permission(tmp_path: Path) -> None:
    """WP-1.7h item 3: a store inside a directory the process may not search raises
    ProductAccessError (original OSError as __cause__, path in the message)."""
    outer = tmp_path / "locked"
    outer.mkdir()
    store = write_zarr(make_product(), outer, "p.zarr")
    outer.chmod(0)
    try:
        with pytest.raises(ProductAccessError, match=r"p\.zarr") as caught:
            read_zarr(store)
    finally:
        outer.chmod(0o755)
    assert isinstance(caught.value.__cause__, PermissionError)


def test_path_longer_than_the_system_limit(tmp_path: Path) -> None:
    """WP-1.7h item 3: a path component longer than NAME_MAX raises ProductAccessError with
    the OSError as cause and the path in the message."""
    long_name = "a" * 5000 + ".zarr"
    with pytest.raises(ProductAccessError, match="aaaa") as caught:
        read_zarr(tmp_path / long_name)
    assert isinstance(caught.value.__cause__, OSError)


@not_root
def test_permission_error_on_a_chunk_at_read_time(tmp_path: Path) -> None:
    """WP-1.7h item 3: a chunk the process may not read, found at read time (the store opened
    fine), raises ProductAccessError with PermissionError as cause and the chunk in the
    message, not CorruptProductError."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    with read_zarr(store) as opened:
        chunk = store / "labels" / "c" / "0" / "0"
        chunk.chmod(0)
        try:
            with pytest.raises(ProductAccessError, match="labels") as caught:
                opened["labels"][...]
        finally:
            chunk.chmod(0o644)
    assert isinstance(caught.value.__cause__, PermissionError)


@not_root
def test_unlistable_layer_directory_at_open(tmp_path: Path) -> None:
    """WP-1.7h item 3: a layer directory that cannot be listed while the store is opened is
    ProductAccessError (it used to be reported as CorruptProductError)."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    layer_dir = store / "labels"
    layer_dir.chmod(0)
    try:
        with pytest.raises(ProductAccessError, match="labels") as caught:
            read_zarr(store)
    finally:
        layer_dir.chmod(0o755)
    assert isinstance(caught.value.__cause__, PermissionError)


def test_os_error_from_the_store_open_is_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7h item 3: an OSError raised anywhere inside read_zarr (here: listing the store
    for the other-format check) reaches the caller as ProductAccessError."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")

    def boom(path: Any) -> Any:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr("orss.io.zarr_io.os.scandir", boom)
    with pytest.raises(ProductAccessError, match=r"p\.zarr") as caught:
        read_zarr(store)
    assert isinstance(caught.value.__cause__, OSError)


# ------------------------------------------------------------------ item 4: the error-class table


def _zarr(tmp_path: Path) -> Path:
    return write_zarr(make_product(), tmp_path, "p.zarr")


def _envi(tmp_path: Path) -> Path:
    return write_envi(make_product(), "dn", tmp_path, "p.envi", interleave="bip")


def _edit_zarr_json(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def _edit_header(bundle: Path, old: str, new: str) -> None:
    header = bundle / "dn.hdr"
    text = header.read_text()
    assert old in text
    header.write_text(text.replace(old, new))


def _load_zarr(path: Path, limits: ReadLimits | None = None) -> None:
    with read_zarr(path, **({} if limits is None else {"limits": limits})) as product:
        product.load()


def _load_envi(path: Path, limits: ReadLimits | None = None) -> None:
    read_envi(path, **({} if limits is None else {"limits": limits}))


# Each case: id, builder of the defect for Zarr, builder for ENVI, the expected exact class,
# and (as a comment) why the two defects are equivalent or where they must differ.
# Both builders return the path to hand to the reader (and optionally the limits).


def _missing(tmp_path: Path) -> tuple[Path, None]:
    return tmp_path / "nothing-here", None


def _plain_file(tmp_path: Path) -> tuple[Path, None]:
    # Zarr: a regular file where the store directory is expected. ENVI accepts a file (a
    # header) or a directory, so its equivalent is a regular file that is not a header.
    path = tmp_path / "plain.hdr"
    path.write_bytes(b"this is not a product\n")
    return path, None


def _directory_for_a_file_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    metadata = store / "labels" / "zarr.json"
    metadata.unlink()
    metadata.mkdir()
    return store, None


def _directory_for_a_file_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    (bundle / "dn.img").unlink()
    (bundle / "dn.img").mkdir()
    return bundle, None


def _symlink_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    secret = tmp_path / "secret"
    secret.write_bytes(b"x")
    chunk = store / "labels" / "c" / "0" / "0"
    chunk.unlink()
    chunk.symlink_to(secret)
    return store, None


def _symlink_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    secret = tmp_path / "secret"
    secret.write_bytes(b"x")
    (bundle / "dn.img").unlink()
    (bundle / "dn.img").symlink_to(secret)
    return bundle, None


def _other_format_zarr(tmp_path: Path) -> tuple[Path, None]:
    return _envi(tmp_path), None  # an ENVI bundle handed to read_zarr


def _other_format_envi(tmp_path: Path) -> tuple[Path, None]:
    return _zarr(tmp_path), None  # a Zarr store handed to read_envi


def _truncated_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    chunk = store / "dn" / "c" / "0" / "0" / "0"
    chunk.write_bytes(chunk.read_bytes()[: chunk.stat().st_size // 2])
    return store, None


def _truncated_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    image = bundle / "dn.img"
    image.write_bytes(image.read_bytes()[: image.stat().st_size // 2])
    return bundle, None


_SMALL = ReadLimits(max_layer_bytes=16)  # the 6 x 5 x 4 uint16 layer is 240 bytes


def _too_big_zarr(tmp_path: Path) -> tuple[Path, ReadLimits]:
    return _zarr(tmp_path), _SMALL


def _too_big_envi(tmp_path: Path) -> tuple[Path, ReadLimits]:
    return _envi(tmp_path), _SMALL


def _no_provenance_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    _edit_zarr_json(store / "zarr.json", lambda d: d["attributes"].update(provenance=None))
    return store, None


def _no_provenance_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    (bundle / "dn.provenance.json").unlink()
    return bundle, None


def _bad_provenance_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    _edit_zarr_json(
        store / "zarr.json", lambda d: d["attributes"]["provenance"].update(renderer_name="")
    )
    return store, None


def _bad_provenance_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    sidecar = bundle / "dn.provenance.json"
    document = json.loads(sidecar.read_text())
    document["renderer_name"] = ""
    data = json.dumps(document).encode()
    sidecar.write_bytes(data)  # rebind it: the header's digest now matches the edited file
    digest = hashlib.sha256(data).hexdigest()
    old = next(
        line.split("=")[1].strip()
        for line in (bundle / "dn.hdr").read_text().splitlines()
        if line.startswith("orss provenance sha256")
    )
    _edit_header(bundle, old, digest)
    return bundle, None


def _newer_version_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    _edit_zarr_json(
        store / "zarr.json", lambda d: d["attributes"]["orss_product"].update(format_version=99)
    )
    return store, None


def _newer_version_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    _edit_header(bundle, "orss format version = 1", "orss format version = 99")
    return bundle, None


def _newer_provenance_zarr(tmp_path: Path) -> tuple[Path, None]:
    store = _zarr(tmp_path)
    _edit_zarr_json(
        store / "zarr.json", lambda d: d["attributes"]["provenance"].update(schema_version=99)
    )
    return store, None


def _newer_provenance_envi(tmp_path: Path) -> tuple[Path, None]:
    bundle = _envi(tmp_path)
    sidecar = bundle / "dn.provenance.json"
    document = json.loads(sidecar.read_text())
    document["schema_version"] = 99
    data = json.dumps(document).encode()
    sidecar.write_bytes(data)
    old = next(
        line.split("=")[1].strip()
        for line in (bundle / "dn.hdr").read_text().splitlines()
        if line.startswith("orss provenance sha256")
    )
    _edit_header(bundle, old, hashlib.sha256(data).hexdigest())
    return bundle, None


LOCKED: list[Path] = []


@pytest.fixture(autouse=True)
def _unlock_directories() -> Any:
    yield
    for directory in LOCKED:
        directory.chmod(0o755)
    LOCKED.clear()


def _locked(make: Callable[[Path], Path]) -> Builder:
    """The product sits in a directory this process may not search (mode 000)."""

    def build(tmp_path: Path) -> tuple[Path, None]:
        outer = tmp_path / "locked"
        outer.mkdir()
        product = make(outer)
        outer.chmod(0)
        LOCKED.append(outer)
        return product, None

    return build


type Builder = Callable[[Path], tuple[Path, ReadLimits | None]]

CASES: list[Any] = [
    ("missing", _missing, _missing, ProductNotFoundError),
    pytest.param(
        "no-permission",
        _locked(_zarr),
        _locked(_envi),
        ProductAccessError,
        marks=not_root,
        id="no-permission",
    ),
    ("plain-file", _plain_file, _plain_file, CorruptProductError),
    (
        "directory-for-a-file",
        _directory_for_a_file_zarr,
        _directory_for_a_file_envi,
        UnsafePathError,
    ),
    ("symlink", _symlink_zarr, _symlink_envi, UnsafePathError),
    ("other-format", _other_format_zarr, _other_format_envi, UnsupportedProductError),
    ("truncated", _truncated_zarr, _truncated_envi, TruncatedDataError),
    ("over-layer-limit", _too_big_zarr, _too_big_envi, LimitExceededError),
    ("no-provenance", _no_provenance_zarr, _no_provenance_envi, CorruptProductError),
    ("invalid-provenance", _bad_provenance_zarr, _bad_provenance_envi, CorruptProductError),
    ("newer-format-version", _newer_version_zarr, _newer_version_envi, UnsupportedProductError),
    (
        "newer-provenance-schema",
        _newer_provenance_zarr,
        _newer_provenance_envi,
        UnsupportedProductError,
    ),
]


@pytest.mark.parametrize(("case", "zarr_case", "envi_case", "expected"), CASES)
def test_same_defect_same_error_class(
    tmp_path: Path,
    case: str,
    zarr_case: Builder,
    envi_case: Builder,
    expected: type[Exception],
) -> None:
    """WP-1.7h item 4: both readers raise exactly the same exception class for the equivalent
    defect. Where the two formats differ, the builders say how the defect is made in each
    (a Zarr store is a directory with the provenance in ``zarr.json``; an ENVI bundle is a
    header, a data file and a provenance sidecar), the class is not."""
    zarr_dir, envi_dir = tmp_path / "z", tmp_path / "e"
    zarr_dir.mkdir()
    envi_dir.mkdir()
    zarr_path, zarr_limits = zarr_case(zarr_dir)
    envi_path, envi_limits = envi_case(envi_dir)
    with pytest.raises(Exception) as from_zarr:  # noqa: PT011 - the class is asserted below
        _load_zarr(zarr_path, zarr_limits)
    with pytest.raises(Exception) as from_envi:  # noqa: PT011
        _load_envi(envi_path, envi_limits)
    assert type(from_zarr.value) is expected, (case, from_zarr.value)
    assert type(from_envi.value) is expected, (case, from_envi.value)


@not_root
def test_zarr_metadata_unreadable_after_open(tmp_path: Path) -> None:
    """WP-1.7h item 3: a layer's zarr.json that becomes unreadable after the store was opened
    (the per-read check re-reads it) is ProductAccessError, not CorruptProductError."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    with read_zarr(store) as opened:
        metadata = store / "labels" / "zarr.json"
        metadata.chmod(0)
        try:
            with pytest.raises(ProductAccessError, match="labels") as caught:
                opened["labels"][...]
        finally:
            metadata.chmod(0o644)
    assert isinstance(caught.value.__cause__, PermissionError)


@not_root
def test_store_directory_without_read_permission(tmp_path: Path) -> None:
    """WP-1.7h item 3: a store directory the process may not list is ProductAccessError."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    store.chmod(0)
    try:
        with pytest.raises(ProductAccessError, match=r"p\.zarr") as caught:
            read_zarr(store)
    finally:
        store.chmod(0o755)
    assert isinstance(caught.value.__cause__, PermissionError)


def test_envi_read_error_while_reading_the_data_is_access_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7h item 3 (ENVI side): an I/O error while the data file is being read is
    ProductAccessError with the OSError as cause (it was reported as CorruptProductError)."""
    import orss.io.envi as envi_mod

    bundle = _envi(tmp_path)
    real_open = envi_mod.open_untrusted

    class Failing:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def __enter__(self) -> Failing:
            return self

        def __exit__(self, *exc: object) -> None:
            self.inner.close()

        def seek(self, *args: Any) -> int:
            return int(self.inner.seek(*args))

        def readinto(self, *args: Any) -> int:
            raise OSError(5, "Input/output error")

    def failing_open(path: Path, what: str) -> tuple[Any, int]:
        handle, size = real_open(path, what)
        return Failing(handle), size

    monkeypatch.setattr(envi_mod, "open_untrusted", failing_open)
    with pytest.raises(ProductAccessError, match=r"dn\.img") as caught:
        read_envi(bundle)
    assert isinstance(caught.value.__cause__, OSError)


def test_too_short_chunk_is_truncated(tmp_path: Path) -> None:
    """WP-1.7h item 4: a chunk file of 3 bytes (shorter than a zstd frame header) is
    TruncatedDataError too, like a chunk cut anywhere else."""
    store = write_zarr(make_product(), tmp_path, "p.zarr")
    (store / "labels" / "c" / "0" / "0").write_bytes(b"\x01\x02\x03")
    with read_zarr(store) as opened, pytest.raises(TruncatedDataError):
        opened["labels"][...]
    (store / "labels" / "c" / "0" / "0").write_bytes(b"\x01\x02\x03\x04\x05\x06\x07\x08")
    with read_zarr(store) as opened, pytest.raises(CorruptProductError):
        opened["labels"][...]
