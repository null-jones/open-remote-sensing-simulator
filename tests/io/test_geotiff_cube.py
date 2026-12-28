"""WP-2.18a: the guards of ``write_geotiff_cube``."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

from orss.errors import InvalidProductError, ProductWriteError, TargetExistsError
from orss.io import geotiff

SHAPE = (4, 5, 2)


def write(path: Path, blocks: Any) -> Path:
    return geotiff.write_geotiff_cube(
        path,
        blocks,
        SHAPE,
        np.dtype(np.float32),
        None,
        block_rows=4,
        band_items=[{"DESCRIPTION": "a"}, {"DESCRIPTION": "b"}],
        unit="1",
    )


def test_an_existing_file_is_not_written_over(tmp_path: Path) -> None:
    (tmp_path / "a.tif").write_bytes(b"mine")
    with pytest.raises(TargetExistsError):
        write(tmp_path / "a.tif", [np.zeros(SHAPE, np.float32)])
    assert (tmp_path / "a.tif").read_bytes() == b"mine"


def test_too_few_rows_leave_nothing(tmp_path: Path) -> None:
    with pytest.raises(InvalidProductError, match="rows"):
        write(tmp_path / "a.tif", [np.zeros((3, 5, 2), np.float32)])
    assert list(tmp_path.iterdir()) == []


def test_a_refusing_disk_leaves_nothing(tmp_path: Path) -> None:
    def blocks() -> Iterator[Any]:
        raise OSError(28, "No space left on device")
        yield

    with pytest.raises(ProductWriteError, match="No space"):
        write(tmp_path / "a.tif", blocks())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("classic", "big"), [(10**9, False), (100, True)])
def test_a_large_file_is_a_bigtiff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classic: int, big: bool
) -> None:
    monkeypatch.setattr(geotiff, "_CLASSIC_BYTES", classic)
    values = np.arange(40, dtype=np.float32).reshape(SHAPE)
    write(tmp_path / "a.tif", [values])
    with tifffile.TiffFile(tmp_path / "a.tif") as file:
        assert file.is_bigtiff is big
        np.testing.assert_array_equal(file.asarray(), values)
