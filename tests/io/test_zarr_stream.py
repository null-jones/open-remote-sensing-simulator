"""WP-1.17 step 2: a product written block by block is the product written at once."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import InvalidProductError
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    Provenance,
    open_zarr_writer,
    read_zarr,
    write_zarr,
)

ROWS, COLS = 70, 90
BANDS = BandTable((450.0, 550.0, 650.0), (10.0, 10.0, 10.0), ("b", "g", "r"))
PROVENANCE = Provenance(
    renderer_name="test",
    renderer_version="1",
    input_documents_hash="sha256:" + "0" * 64,
    seed=3,
    extra={"white": 0.5},
)


def _layers() -> list[Layer]:
    rng = np.random.default_rng(7)
    cube = rng.random((ROWS, COLS, 3))  # float64: stored as float32
    mask = rng.integers(-1, 40, (ROWS, COLS)).astype(np.int32)
    return [
        Layer("radiance", cube, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", BANDS),
        Layer("instance_mask", mask, LayerKind.MASK, "1", None, -1),
    ]


def _files(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def _blocks(height: int, width: int) -> list[tuple[slice, slice]]:
    return [
        (slice(r, min(r + height, ROWS)), slice(c, min(c + width, COLS)))
        for r in range(0, ROWS, height)
        for c in range(0, COLS, width)
    ]


def _stream(directory: Path, name: str, order: list[tuple[slice, slice]], **options: Any) -> Path:
    layers = _layers()
    with open_zarr_writer(directory, name, layers, **options) as writer:
        for rows, cols in order:
            for layer in layers:
                writer.write(layer.name, rows, cols, np.array(layer.data[rows, cols]))
        writer.finish(PROVENANCE, None)
    return directory / name


@pytest.mark.parametrize("chunk_side", [None, 16, 64])
def test_any_block_order_gives_the_files_write_zarr_writes(
    chunk_side: int | None, tmp_path: Path
) -> None:
    write_zarr(Product(_layers(), PROVENANCE), tmp_path, "once.zarr", chunk_side=chunk_side)
    blocks = _blocks(23, 37)
    shuffled = [blocks[i] for i in np.random.default_rng(1).permutation(len(blocks))]
    for name, order in (("forward", blocks), ("back", blocks[::-1]), ("mixed", shuffled)):
        made = _stream(tmp_path, f"{name}.zarr", order, chunk_side=chunk_side)
        assert _files(made) == _files(tmp_path / "once.zarr"), name
    with read_zarr(tmp_path / "mixed.zarr") as product:
        assert product.provenance.extra["white"] == 0.5


def test_a_complete_layer_can_be_read_back_before_finishing(tmp_path: Path) -> None:
    layers = _layers()
    with open_zarr_writer(tmp_path, "p.zarr", layers, chunk_side=32) as writer:
        writer.write("radiance", slice(0, 30), slice(0, COLS), np.array(layers[0].data[:30]))
        with pytest.raises(InvalidProductError, match="not complete"):
            writer.read_block("radiance", slice(0, 10))
        writer.write("radiance", slice(30, ROWS), slice(0, COLS), np.array(layers[0].data[30:]))
        seen = writer.read_block("radiance", slice(40, 50), bands=[2, 0])
        np.testing.assert_array_equal(seen, layers[0].data[40:50][:, :, [2, 0]].astype("f4"))
        writer.write("instance_mask", slice(0, ROWS), slice(0, COLS), np.array(layers[1].data))
        assert writer.read_block("instance_mask", slice(0, 2)).shape == (2, COLS)
        writer.finish(PROVENANCE)


def test_what_the_caller_raises_comes_out_as_itself(tmp_path: Path) -> None:
    class StopError(Exception):
        pass

    with pytest.raises(StopError), open_zarr_writer(tmp_path, "p.zarr", _layers()):
        raise StopError
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ["raises", "unfinished", "missing pixels"])
def test_nothing_is_left_when_it_does_not_complete(failure: str, tmp_path: Path) -> None:
    layers = _layers()

    def go() -> None:
        with open_zarr_writer(tmp_path, "p.zarr", layers) as writer:
            writer.write("radiance", slice(0, 10), slice(0, 10), np.array(layers[0].data[:10, :10]))
            if failure == "raises":
                raise KeyboardInterrupt
            if failure == "missing pixels":
                writer.finish(PROVENANCE)

    with pytest.raises(KeyboardInterrupt if failure == "raises" else InvalidProductError):
        go()
    assert list(tmp_path.iterdir()) == []


def test_wrong_blocks_are_refused(tmp_path: Path) -> None:
    layers = _layers()
    cube = np.array(layers[0].data[:10, :10])
    with (  # noqa: PT012
        pytest.raises(InvalidProductError, match="not finished"),
        open_zarr_writer(tmp_path, "p.zarr", layers, chunk_side=16) as writer,
    ):
        here = (slice(0, 10), slice(0, 10))
        writer.write("radiance", *here, cube)
        for match, args in (
            ("given twice", ("radiance", *here, cube)),
            ("not one", ("height", *here, cube)),
            ("not inside", ("radiance", slice(65, 75), slice(0, 10), cube)),
            ("was given", ("radiance", *here, cube[:5])),
            ("was given", ("radiance", *here, cube.astype("f4"))),
        ):
            with pytest.raises(InvalidProductError, match=match):
                writer.write(*args)
        full = np.array(layers[0].data[:16, :16])
        writer.write("radiance", slice(16, 32), slice(0, 16), full)
        with pytest.raises(InvalidProductError, match="given twice"):
            writer.write("radiance", slice(16, 32), slice(0, 16), full)
