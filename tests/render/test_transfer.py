"""WP-1.12: the TransferBlock contract the renderer is built against."""

import numpy as np
import pytest

from orss.errors import InvalidTransferError
from orss.render.transfer import TransferBlock


def make(**changes: object) -> TransferBlock:
    arguments: dict[str, object] = {
        "wavelength_nm": [500.0, 600.0, 700.0],
        "k_dir": np.ones((2, 4, 3), dtype=np.float32),
        "k_sky": np.ones((1, 2, 4, 3)),
    }
    arguments.update(changes)
    return TransferBlock(**arguments)  # type: ignore[arg-type]


def test_a_block_is_a_read_only_float64_copy() -> None:
    source = np.ones((2, 4, 3))
    source[0, 0, 0] = np.nan
    block = make(k_dir=source, row_offset=np.int64(3), col_offset=5)
    source[1, 1, 1] = 9.0
    assert block.k_dir[1, 1, 1] == 1.0
    assert np.isnan(block.k_dir[0, 0, 0])
    assert block.k_dir.dtype == np.float64
    assert block.shape == (2, 4)
    assert (block.row_offset, block.col_offset) == (3, 5)
    for array in (block.wavelength_nm, block.k_dir, block.k_sky):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"wavelength_nm": [600.0, 500.0, 700.0]}, "wavelength_nm"),
        ({"wavelength_nm": [500.0, 600.0]}, "wavelengths"),
        ({"k_dir": np.ones((2, 4))}, "k_dir"),
        ({"k_dir": np.ones((0, 4, 3))}, "k_dir"),
        ({"k_sky": np.ones((2, 4, 3))}, "k_sky"),
        ({"k_sky": np.ones((1, 4, 2, 3))}, "k_sky must have shape"),
        ({"k_dir": np.full((2, 4, 3), np.inf)}, "finite"),
        ({"k_sky": np.full((1, 2, 4, 3), -1e-9)}, ">= 0"),
        ({"k_dir": np.ones((2, 4, 3), dtype=complex)}, "real numbers"),
        ({"k_dir": np.ma.ones((2, 4, 3))}, "masked"),
        ({"k_dir": [[1.0], [1.0, 2.0]]}, "real numbers"),
        ({"row_offset": -1}, "row_offset"),
        ({"col_offset": 1.0}, "col_offset"),
        ({"row_offset": True}, "row_offset"),
    ],
)
def test_refuses(changes: dict[str, object], match: str) -> None:
    with pytest.raises(InvalidTransferError, match=match):
        make(**changes)
