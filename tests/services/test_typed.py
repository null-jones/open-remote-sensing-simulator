"""How much of a pixel or area wears a typed-in spectrum."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import InvalidProductError
from orss.io import Layer, LayerKind, Product, Provenance, write_zarr
from orss.services.projects import create_project
from orss.services.typed import typed_share

_ID = "job-1~product.zarr"
_NAMES = ["lawn", "soil", "illustrative_concrete", "illustrative_paint"]


def _product(project: Path, layers: list[Layer], extra: dict[str, Any]) -> None:
    create_project(project, "p")
    out = project / "outputs" / "job-1"
    out.mkdir(parents=True)
    provenance = Provenance.from_dict(
        {
            "schema_version": 2,
            "seed": "1",
            "software_name": "orss",
            "software_version": "0",
            "renderer_name": "test",
            "renderer_version": "1",
            "input_documents_hash": "sha256:" + "0" * 64,
            "spectra": [],
            "extra": extra,
        }
    )
    write_zarr(Product(layers, provenance), out, "product.zarr")


def _extra(layer: str, names: list[str], **settings: Any) -> dict[str, Any]:
    typed = ["illustrative_concrete", "illustrative_paint"]
    return {"labels": {layer: names}, "settings": {"typed_materials": typed, **settings}}


def test_all_typed_materials_count_together_however_small_each_is(tmp_path: Path) -> None:
    shares = np.zeros((2, 2, 4), np.float32)
    shares[0, 0] = (0.34, 0.33, 0.29, 0.04)  # neither typed one is among the two largest
    shares[0, 1] = (0.90, 0.10, 0.0, 0.0)
    layer = Layer("abundance", shares, LayerKind.TRUTH, "1", None, None)
    _product(tmp_path, [layer], _extra("abundance", _NAMES))
    mixed = typed_share(tmp_path, _ID, 0, 0)
    assert mixed.share == pytest.approx(0.33, abs=1e-6)  # float32
    assert mixed.materials == ("illustrative_concrete", "illustrative_paint")
    assert typed_share(tmp_path, _ID, 0, 1).share == 0.0
    # an area: the mean of its pixels
    assert typed_share(tmp_path, _ID, 0, 0, 1, 2).share == pytest.approx(0.165, abs=1e-6)


def test_whole_pixels_where_there_is_only_a_material_mask(tmp_path: Path) -> None:
    ids = np.array([[0, 2, 3, 3]], np.int16)
    layer = Layer("material_id", ids, LayerKind.MASK, "1", None, -1)
    _product(tmp_path, [layer], _extra("material_id", _NAMES))
    found = typed_share(tmp_path, _ID, 0, 0, 1, 4)
    assert found.share == pytest.approx(0.75)
    assert found.materials == ("illustrative_paint", "illustrative_concrete")


def test_a_class_that_wears_a_typed_spectrum(tmp_path: Path) -> None:
    classes = np.array([[0, 1, 1, 1]], np.int16)
    layer = Layer("class_mask", classes, LayerKind.MASK, "1", None, -1)
    extra = _extra("class_mask", ["ground", "car"], typed_classes={"car": ["illustrative_paint"]})
    _product(tmp_path, [layer], extra)
    found = typed_share(tmp_path, _ID, 0, 0, 1, 4)
    assert (found.share, found.materials) == (pytest.approx(0.75), ("illustrative_paint",))


def test_a_product_that_does_not_say_gives_no_share(tmp_path: Path) -> None:
    layer = Layer("material_id", np.zeros((2, 2), np.int16), LayerKind.MASK, "1", None, -1)
    _product(tmp_path, [layer], {"labels": {"material_id": _NAMES}})
    assert typed_share(tmp_path, _ID, 0, 0).share is None
    with pytest.raises(InvalidProductError, match="2 x 2"):
        typed_share(tmp_path, _ID, 2, 0)


def test_without_a_layer_that_names_materials_there_is_no_share(tmp_path: Path) -> None:
    layer = Layer("instance_mask", np.zeros((2, 2), np.int16), LayerKind.MASK, "1", None, -1)
    _product(tmp_path, [layer], _extra("instance_mask", ["a"]))
    assert typed_share(tmp_path, _ID, 0, 0).share is None
