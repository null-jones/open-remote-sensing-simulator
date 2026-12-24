"""Shared fixtures for orss.io tests: a provenance block, a small product, helpers."""

from __future__ import annotations

import os
import sys
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from orss.io import BandTable, Layer, LayerKind, Product, Provenance, SpectrumSource

if sys.platform != "win32":
    import fcntl


def make_provenance(seed: int = 7) -> Provenance:
    return Provenance(
        renderer_name="analytic",
        renderer_version="0.1",
        input_documents_hash="sha256:" + "ab" * 32,
        seed=seed,
        spectra=(
            SpectrumSource("usgs:grass_1", "CC0-1.0", "Kokaly et al. (2017), USGS splib07"),
            SpectrumSource("ecostress:0001", "CC-BY-4.0", "Meerdink et al. (2019)"),
        ),
        extra={"spp": 64, "note": "test", "grid_nm": [400.0, 2500.0, 5.0]},
    )


def make_product(
    rows: int = 6, cols: int = 5, bands: int = 4, *, georeference: bool = False
) -> Product:
    """A small product with a float32 radiance cube (with a NaN), a uint16 DN cube and a mask.

    It has no georeference unless asked: ``write_envi`` refuses a product that has one."""
    rng = np.random.default_rng(np.random.SeedSequence(20261220))
    radiance = rng.uniform(0.0, 120.0, (rows, cols, bands)).astype(np.float32)
    radiance[0, 0, 0] = np.nan
    dn = rng.integers(0, 4096, (rows, cols, bands), dtype=np.uint16)
    labels = rng.integers(0, 7, (rows, cols), dtype=np.int32)
    centres = 450.0 + 100.0 * np.arange(bands)
    table = BandTable(centres, np.full(bands, 10.0), tuple(f"b{i}" for i in range(bands)))
    return Product(
        (
            Layer("radiance", radiance, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", table),
            Layer("dn", dn, LayerKind.DIGITAL_NUMBER, "DN", table, nodata=4095),
            Layer("labels", labels, LayerKind.MASK, "1", nodata=-1),
        ),
        make_provenance(),
        georeference={"note": "reserved for WP-3.x"} if georeference else None,
    )


@pytest.fixture
def provenance() -> Provenance:
    return make_provenance()


@pytest.fixture
def product() -> Product:
    return make_product()


def tree_bytes(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` (relative path -> bytes), for byte-level comparisons."""
    files = {}
    for dirpath, _dirs, names in os.walk(root):
        for name in names:
            path = Path(dirpath) / name
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def listing(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


@contextmanager
def peak_allocation() -> Iterator[Callable[[], int]]:
    """Measure the peak of Python-tracked allocations (NumPy registers its buffers) in bytes."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    peak = [0]
    try:
        yield lambda: peak[0]
    finally:
        peak[0] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()


def open_fd_count(under: Path) -> int:
    """Number of file descriptors of this process open at ``under`` or inside it (skips the test
    where it cannot count). Others are not counted: what else the process opens and closes, a
    test before this one or a thread of a library, says nothing about a store."""
    root = os.path.realpath(under)
    count = 0
    for folder in ("/proc/self/fd", "/dev/fd"):
        if not Path(folder).is_dir():
            continue
        for entry in list(Path(folder).iterdir()):
            try:
                if sys.platform == "darwin":
                    found = fcntl.fcntl(int(entry.name), fcntl.F_GETPATH, bytes(1024))
                    path = os.fsdecode(found.rstrip(b"\0"))
                else:
                    path = str(entry.readlink())
            except OSError:  # a pipe, or the listing's own descriptor, closed by now
                continue
            count += path == root or path.startswith(root + os.sep)
        return count
    pytest.skip("cannot count descriptors")


class Helpers:
    """Helper functions as a fixture (test modules cannot import conftest in importlib mode)."""

    make_product = staticmethod(make_product)
    make_provenance = staticmethod(make_provenance)
    tree_bytes = staticmethod(tree_bytes)
    listing = staticmethod(listing)
    peak_allocation = staticmethod(peak_allocation)


@pytest.fixture
def helpers() -> type[Helpers]:
    return Helpers
