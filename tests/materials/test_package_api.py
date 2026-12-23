"""Tests for the public surface of orss.materials (WP-1.3c, task 7) and one end-to-end use."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np
import pytest
from packkit import AXIS
from reviewed_refs import REVIEWED_DEFINITIONS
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
        # WP-1.3h: limits, the per-run view, sampling, tiers and the pack error classes.
        "PackLimits",
        "DEFAULT_PACK_LIMITS",
        "TIGHT_PACK_LIMITS",
        "RunView",
        "FillPolicy",
        "SkippedSpectrum",
        "OPAQUE_WATER_VAPOUR_NM",
        "SkipReason",
        "ViewSpectrum",
        "SamplingOptions",
        "SamplingMode",
        "ClassSampler",
        "class_generator",
        "selection_probabilities",
        "TIERS",
        "tier_info",
        "reflectance_tier",
        "measurement_scale",
        "PackVersionError",
        "PackLimitError",
        "PackLicenceError",
        "PackWriteError",
        "InvalidRunRequestError",
        "SamplingError",
        "MixedScaleError",
    }
    assert required <= set(materials.__all__)
    assert materials.DEFAULT_PACK_LIMITS != materials.TIGHT_PACK_LIMITS
    assert isinstance(materials.DEFAULT_PACK_LIMITS, materials.PackLimits)
    assert issubclass(materials.MixedScaleError, materials.SamplingError)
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
            values=[level + 1.0e-3 * (i % 2) for i in range(len(axis))],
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
    # soils:s1 was written as 0.25 plus a 1e-3 alternation (a constant spectrum is refused).
    assert np.all(spectrum_1.values >= np.float32(0.25))
    assert np.all(spectrum_1.values <= np.float32(0.251))
    assert not spectrum_1.has_missing
    assert len(spectrum_1.values) == grid.size

    rng = np.random.default_rng(2026)
    drawn = pack.sample_uniform("bare_ground", rng)
    assert drawn.record.spectrum_id in pack.members("bare_ground")
    assert pack.render_ready() is pack

    with pytest.raises(UnknownMaterialClassError):
        pack.sample_uniform("water", rng)
    with pytest.raises(UnknownSpectrumError):
        pack.get("soils:s99")


# ---------------------------------------------------------------- documentation page

DOCUMENT = Path(__file__).resolve().parents[2] / "docs" / "science" / "physics" / "materials.md"


def python_blocks(text: str) -> list[str]:
    """The fenced ``python`` code blocks of a Markdown page, in order."""
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)


def test_every_python_example_in_the_materials_page_runs(tmp_path: Path) -> None:
    """WP-1.3 docs: every fenced python block of ``docs/science/physics/materials.md`` runs, in
    order,
    in one namespace, against two small synthetic collections; so the page cannot drift from
    the code."""
    footer = make_footer(id="soils")
    rows = [
        make_row(
            i,
            id=f"soils:s{i}",
            collection="soils",
            material_category="soil",
            values=[0.3 + 1.0e-3 * (j % 2) for j in range(len(AXIS))],
            license="CC-BY-NC-4.0" if i == 3 else "CC-BY-4.0",
        )
        for i in range(4)
    ]
    soils = write_collection(tmp_path / "soils.parquet", rows, footer=footer)
    gappy = [0.4 + 1.0e-3 * (j % 2) for j in range(len(AXIS))]
    gappy[5] = float(
        "nan"
    )  # one missing 50 nm sample: a 100 nm bracket, wider than the 10 nm limit
    plants = write_collection(
        tmp_path / "plants.parquet",
        [
            make_row(
                i,
                id=f"plants:s{i}",
                collection="plants",
                material_category="vegetation",
                values=gappy
                if i == 2
                else [0.1 + 0.1 * i + 1.0e-3 * (j % 2) for j in range(len(AXIS))],
            )
            for i in range(3)
        ],
        footer=make_footer(id="plants"),
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    blocks = python_blocks(DOCUMENT.read_text(encoding="utf-8"))
    assert len(blocks) >= 6
    namespace: dict[str, object] = {"paths": [soils, plants], "out_dir": out_dir}
    for number, block in enumerate(blocks):
        try:
            exec(compile(block, f"materials.md block {number}", "exec"), namespace)  # noqa: S102
        except Exception as exc:  # pragma: no cover - only on a stale example
            raise AssertionError(f"python block {number} of materials.md failed:\n{block}") from exc
    pack = namespace["pack"]
    assert isinstance(pack, MaterialPack)
    assert pack.classes == ("bare_ground", "vegetation")
    partial = namespace["partial"]
    assert isinstance(partial, MaterialPack)
    assert not partial.is_render_ready  # the partly measured example really keeps one


def test_licence_table_in_the_page_matches_the_default_policy() -> None:
    """WP-1.3 docs: every row of the page's licence table agrees with what
    ``COMMERCIAL_REDISTRIBUTABLE`` decides, and every identifier the policy lists is in the
    table; a pinned LicenseRef is admitted only with the definition the table gives."""
    text = DOCUMENT.read_text(encoding="utf-8")
    section = text.split("## 3. Licence policies")[1].split("## 4.")[0]
    rows = re.findall(r"^\| `([^`]+)` \| (yes[^|]*|no) \|", section, flags=re.MULTILINE)
    assert len(rows) >= 20
    documented = dict(rows)
    policy = materials.COMMERCIAL_REDISTRIBUTABLE
    assert {k for k, v in documented.items() if v.startswith("yes")} == (
        set(policy.allowed) | set(policy.allowed_refs)
    )
    for identifier, answer in documented.items():
        if identifier.startswith("LicenseRef-") and answer.startswith("yes"):
            pin = policy.allowed_refs[identifier]
            assert f'"{pin.name}"' in answer, identifier
            reviewed = REVIEWED_DEFINITIONS[identifier]
            assert policy.decide(identifier, {identifier: reviewed}).admitted
            assert not policy.decide(identifier, {identifier: {"name": "something else"}}).admitted
            assert not policy.decide(identifier, {}).admitted
        else:
            assert policy.decide(identifier, {}).admitted is answer.startswith("yes"), identifier
