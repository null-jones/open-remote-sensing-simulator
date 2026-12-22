"""``render_quicklook`` of a window and with a fixed stretch."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from orss.errors import InvalidProductError
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    Provenance,
    quicklook,
    read_zarr,
    render_quicklook,
    write_zarr,
)

PROVENANCE = Provenance(
    renderer_name="analytic",
    renderer_version="0.1",
    input_documents_hash="sha256:" + "ab" * 32,
    seed=1,
)


def pixels(look: Any) -> np.ndarray[Any, Any]:
    return np.asarray(Image.open(io.BytesIO(look.png)))


@pytest.mark.parametrize("budget", [1 << 22, 64])
@pytest.mark.parametrize("max_dim", [100, 7])
def test_a_window_of_a_chunked_layer_equals_the_sliced_array(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: int, max_dim: int
) -> None:
    monkeypatch.setattr(quicklook, "_BLOCK_SAMPLES", budget)
    data = np.random.default_rng(5).uniform(0, 1, (40, 48, 3)).astype(np.float32)
    bands = BandTable((450.0, 550.0, 650.0))
    layer = Layer("cube", data, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands)
    path = write_zarr(Product((layer,), PROVENANCE), tmp_path, "p.zarr", chunk_side=16)
    with read_zarr(path) as product:
        got = render_quicklook(product["cube"], window=(9, 14, 23, 29), max_dim=max_dim)
    expected = render_quicklook(layer_of(data[9:32, 14:43], bands), max_dim=max_dim)
    np.testing.assert_array_equal(pixels(got), pixels(expected))


def layer_of(data: np.ndarray[Any, Any], bands: BandTable) -> Layer:
    return Layer("cube", data, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", bands)


def test_fixed_stretch_of_integers_and_refusals() -> None:
    data = np.arange(12, dtype=np.int32).reshape(3, 4) + 1000
    look = render_quicklook(data, stretch=[(1000, 1255)])
    np.testing.assert_array_equal(pixels(look)[..., 0], data - 1000)
    assert look.stretch == ((1000.0, 1255.0),)
    for stretch in ([(1, 1)], [(0, float("inf"))], [(0, 1), (0, 1)]):
        with pytest.raises(InvalidProductError, match="stretch"):
            render_quicklook(data, stretch=stretch)
    with pytest.raises(InvalidProductError, match="window"):
        render_quicklook(data, window=(0, 0, 4, 1))
