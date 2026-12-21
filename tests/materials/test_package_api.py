"""Tests for the public surface of orss.materials (WP-1.3c, task 7) and one end-to-end use."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
from packkit import AXIS
from synthetic import make_footer, make_row, write_collection

import orss.materials as materials
from orss.core import SpectralGrid
from orss.materials import (
    ClassRule,
    MaterialPack,
    Selection,
    UnknownMaterialClassError,
    UnknownSpectrumError,
    build_pack,
)


def test_every_public_name_exists_and_is_documented() -> None:
    """WP-1.3 task 7: every name in ``__all__`` exists; classes, functions and exceptions
    have a docstring of their own (not inherited); each constant is described in the package
    docstring; ``__all__`` has no duplicates."""
    names = materials.__all__
    assert len(set(names)) == len(names)
    package_doc = materials.__doc__ or ""
    for name in names:
        assert hasattr(materials, name), name
        obj = getattr(materials, name)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            own = vars(obj).get("__doc__") if inspect.isclass(obj) else obj.__doc__
            assert isinstance(own, str), f"{name} has no docstring of its own"
            assert own.strip(), f"{name} has an empty docstring"
        else:
            assert name in package_doc, f"constant {name} is not described in the package docstring"


def test_the_public_surface_has_what_the_brief_lists() -> None:
    """WP-1.3 task 7: selection, licence policy, processing options, class rules, build_pack,
    MaterialPack, the report types, open_collection and the errors are exported."""
    required = {
        "Selection",
        "LicencePolicy",
        "COMMERCIAL_REDISTRIBUTABLE",
        "ProcessingOptions",
        "ClassRule",
        "build_pack",
        "MaterialPack",
        "ExclusionReport",
        "Exclusion",
        "ReasonCode",
        "open_collection",
        "MaterialError",
        "CollectionFormatError",
        "MaterialPackFormatError",
        "UnknownMaterialClassError",
        "UnknownSpectrumError",
    }
    assert required <= set(materials.__all__)
    for name in materials.__all__:
        if name.endswith("Error"):
            assert issubclass(getattr(materials, name), materials.MaterialError)


def test_end_to_end_as_a_user_would_write_it(tmp_path: Path) -> None:
    """WP-1.3 end to end: write two small collections, build a pack, save it, load it, look a
    spectrum up by id, list the classes and sample from a class."""
    axis = [float(w) for w in AXIS]

    def spectrum(index: int, collection_id: str, category: str, name: str, level: float):
        return make_row(
            index,
            id=f"{collection_id}:s{index}",
            collection=collection_id,
            material_category=category,
            material_name=name,
            values=[level] * len(axis),
        )

    soil_path = write_collection(
        tmp_path / "soils.parquet",
        [spectrum(i, "soils", "soil", f"Soil {i}", 0.2 + 0.05 * i) for i in range(4)],
        footer=make_footer(id="soils"),
    )
    plant_path = write_collection(
        tmp_path / "plants.parquet",
        [spectrum(i, "plants", "vegetation", f"Veg {i}", 0.05 + 0.02 * i) for i in range(3)],
        footer=make_footer(id="plants"),
    )

    grid = SpectralGrid.regular(400.0, 2500.0, 50.0)
    pack = build_pack(
        [soil_path, plant_path],
        grid,
        selection=Selection(name_patterns=("Soil*", "Veg*")),
        class_rules=[ClassRule("bare_ground", categories=frozenset({"soil"}))],
    )
    saved = pack.save(tmp_path / "materials.parquet")
    pack = MaterialPack.load(saved)

    assert pack.classes == ("bare_ground", "vegetation")
    assert pack.members("vegetation") == ("plants:s0", "plants:s1", "plants:s2")
    spectrum_1 = pack.get("soils:s1")
    assert spectrum_1.record.class_name == "bare_ground"
    # soils:s1 was written as the constant 0.25 (exact in float32).
    assert np.all(spectrum_1.values == np.float32(0.25))
    assert len(spectrum_1.values) == grid.size

    rng = np.random.default_rng(2026)
    drawn = pack.sample("bare_ground", rng)
    assert drawn.record.spectrum_id in pack.members("bare_ground")
    assert pack.render_ready() is pack

    with pytest.raises(UnknownMaterialClassError):
        pack.sample("water", rng)
    with pytest.raises(UnknownSpectrumError):
        pack.get("soils:s99")
