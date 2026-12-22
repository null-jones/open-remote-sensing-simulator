"""WP-1.7d: the size of each band's own pixel, as band metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.io.conftest import make_provenance

from orss.errors import InvalidProductError
from orss.io import BandTable, Layer, LayerKind, Product
from orss.io.envi import read_envi, write_envi
from orss.io.zarr_io import read_zarr, write_zarr


def product(native: tuple[float, ...] | None) -> Product:
    table = BandTable((500.0, 1600.0), (20.0, 90.0), ("b04", "b11"), native)
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    return Product((Layer("cube", data, LayerKind.TRUTH, "1", table),), make_provenance())


@pytest.mark.parametrize("native", [(10.0, 20.0), None])
def test_round_trips_through_both_formats(tmp_path: Path, native: tuple[float, ...] | None) -> None:
    made = product(native)
    envi = write_envi(made, "cube", tmp_path, "b.envi")
    zarr = write_zarr(made, tmp_path, "p.zarr")
    assert read_envi(envi / "cube.hdr")["cube"].bands == made["cube"].bands
    assert read_zarr(zarr)["cube"].bands == made["cube"].bands
    assert ("native gsd" in (envi / "cube.hdr").read_text()) is (native is not None)


def test_it_is_absent_from_the_dictionary_when_not_stated() -> None:
    assert set(BandTable((500.0,)).to_dict()) == {"centre_nm", "fwhm_nm", "names"}


def test_a_wrong_length_or_type_is_refused() -> None:
    with pytest.raises(InvalidProductError, match="native_gsd_m"):
        BandTable((500.0, 600.0), native_gsd_m=(10.0,))
    data = BandTable((500.0,), native_gsd_m=(10.0,)).to_dict()
    with pytest.raises(InvalidProductError, match="native_gsd_m"):
        BandTable.from_dict(data | {"native_gsd_m": ["ten"]})
