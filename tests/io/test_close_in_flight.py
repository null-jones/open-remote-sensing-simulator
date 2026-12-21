"""WP-1.7i items 4 and 7: closing a lazy product while another thread reads it, and failed
opens that must not hold a directory handle while the exception lives."""

from __future__ import annotations

import collections
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from tests.io.conftest import make_product, open_fd_count

from orss.errors import (
    CorruptProductError,
    LimitExceededError,
    OrssError,
    ProductClosedError,
    UnsafePathError,
)
from orss.io import BandTable, Layer, LayerKind, Product, ReadLimits, read_zarr, write_zarr


def _constant_product(value: float) -> Product:
    cube = np.full((64, 64, 2), value, dtype=np.float32)
    table = BandTable((500.0, 600.0))
    layer = Layer("radiance", cube, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", table)
    return Product((layer,), make_product().provenance)


@pytest.mark.exhaustive
def test_close_during_a_read_gives_the_read_or_product_closed_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """WP-1.7i item 4: 300 trials with real threads. One thread reads a 16-chunk layer
    repeatedly; the main thread closes the product after a varying delay and then opens a
    *different* store (so that a reused descriptor number would be visible as wrong data).
    Every read outcome is either the completed read of the opened store (all values 1.0) or
    ProductClosedError; never another error class and never the other store's data. Zarr's
    asyncio tasks log nothing ("Task exception was never retrieved")."""
    first = write_zarr(_constant_product(1.0), tmp_path, "x.zarr", chunk_side=16)
    second = write_zarr(_constant_product(2.0), tmp_path, "y.zarr", chunk_side=16)
    tally: collections.Counter[str] = collections.Counter()
    caplog.set_level(logging.DEBUG)
    for trial in range(300):
        opened = read_zarr(first)
        outcome: list[str] = []

        def read_repeatedly(product: object = opened, sink: list[str] = outcome) -> None:
            try:
                for _ in range(40):
                    values = np.unique(product["radiance"][...])  # type: ignore[index]
                    if values.tolist() != [1.0]:
                        sink.append(f"WRONG DATA {values.tolist()}")
                        return
                sink.append("completed")
            except ProductClosedError:
                sink.append("closed")
            except BaseException as exc:  # any other class is the bug under test
                sink.append(f"OTHER {type(exc).__name__}: {exc}")

        thread = threading.Thread(target=read_repeatedly)
        thread.start()
        time.sleep(0.0005 * (trial % 12))
        opened.close()
        other = read_zarr(second)  # may be given the descriptor number just released
        thread.join(30)
        assert not thread.is_alive()
        other.close()
        tally[outcome[0]] += 1
    assert set(tally) <= {"completed", "closed"}, dict(tally)
    assert tally["closed"] > 0, f"close never overtook a read: {dict(tally)}"  # the race happened
    assert not [r for r in caplog.records if r.name.startswith("asyncio")], caplog.text


def test_close_waits_for_the_read_in_flight_to_release_the_handle(tmp_path: Path) -> None:
    """WP-1.7i item 4: close() with a read in flight does not release the directory handle
    until that read ends (descriptor count unchanged at close, released after), and later reads
    raise ProductClosedError."""
    store = write_zarr(_constant_product(1.0), tmp_path, "x.zarr", chunk_side=16)
    opened = read_zarr(store)
    guard = opened.layers[0]._guard
    before = open_fd_count()
    with guard.hold():
        opened.close()
        assert opened.closed
        assert open_fd_count() == before  # still open: a read is using it
        with pytest.raises(ProductClosedError):
            opened["radiance"][...]  # a new read is refused at once
    assert open_fd_count() == before - 1  # last read done: released
    opened.close()  # idempotent
    with pytest.raises(ProductClosedError):
        opened["radiance"][0:1, 0:1]


def test_a_failed_read_does_not_leave_tasks_that_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """WP-1.7i item 4: when one chunk of a many-chunk read fails (here: all of them are
    missing), Zarr's other tasks must not log 'Task exception was never retrieved'."""
    store = write_zarr(_constant_product(1.0), tmp_path, "x.zarr", chunk_side=16)
    opened = read_zarr(store)
    for chunk in (store / "radiance" / "c").rglob("*"):
        if chunk.is_file():
            chunk.unlink()
    caplog.set_level(logging.DEBUG)
    with pytest.raises(OrssError):
        opened["radiance"][...]
    opened.close()
    import gc

    gc.collect()
    assert not [r for r in caplog.records if r.name.startswith("asyncio")], caplog.text


# ----------------------------------------------------------------- item 7: failed opens


def test_failed_opens_release_the_descriptor_while_the_exceptions_live(tmp_path: Path) -> None:
    """WP-1.7i item 7: 300 failed read_zarr calls (limit exceeded after the handle is open, a
    corrupt layer, a symlink inside) whose exceptions are all kept alive hold no descriptor:
    the count after is the count before, within 2."""
    good = write_zarr(make_product(), tmp_path, "good.zarr")
    tiny = ReadLimits(max_layer_bytes=16)
    corrupt = write_zarr(make_product(), tmp_path, "corrupt.zarr")
    (corrupt / "labels" / "zarr.json").write_text("{not json")
    linked = write_zarr(make_product(), tmp_path, "linked.zarr")
    (linked / "labels" / "c" / "0" / "0").unlink()
    (linked / "labels" / "c" / "0" / "0").symlink_to(good / "labels" / "c" / "0" / "0")
    before = open_fd_count()
    kept: list[BaseException] = []
    for index in range(300):
        try:
            if index % 3 == 0:
                read_zarr(good, limits=tiny)
            elif index % 3 == 1:
                read_zarr(corrupt)
            else:
                read_zarr(linked)
        except (LimitExceededError, CorruptProductError, UnsafePathError) as exc:
            kept.append(exc)
    assert len(kept) == 300
    assert {type(e) for e in kept} >= {LimitExceededError, CorruptProductError, UnsafePathError}
    assert open_fd_count() <= before + 2, (before, open_fd_count())
