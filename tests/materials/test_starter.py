"""The starter pack (WP-2.0b) on synthetic collections, and its committed definition."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from tests.materials.synthetic import make_footer, make_row, write_collection

from orss.errors import StarterPackDataError, UnknownSpectrumError
from orss.materials import (
    MaterialPack,
    StarterClass,
    StarterDefinition,
    build_pack,
    load_starter_definition,
    load_taxonomy,
    starter,
    starter_pack,
    starter_transmittance_pack,
)
from orss.materials.plausibility import PLAUSIBILITY_TESTS
from orss.materials.request import BuildRequest, ClassRuleRequest
from orss.materials.starter import write_grey_panels


def test_definition_names_taxonomy_classes_tests_and_unique_ids() -> None:
    definition = load_starter_definition()
    classes = load_taxonomy().classes
    assert set(definition.classes) <= set(classes)
    assert all(classes[c].model == "reflectance" for c in definition.classes)
    assert all(c.test in PLAUSIBILITY_TESTS for c in definition.classes.values())
    ids = definition.ids()
    assert len(ids) == len(set(ids))
    assert not set(ids) & {pair[1] for pair in definition.duplicates}
    assert len(definition.classes) >= 25
    # WP-2.0d: the release has no more than this for these classes; every other class has 3 or more
    few = {"metal.black_iron": 1, "polymer.grp_white": 1, "sand.dry": 2, "sand.moist": 1}
    for name, entry in definition.classes.items():
        if name in few:
            assert len(entry.ids) == few[name], name
        elif not name.startswith("reference."):
            assert len(entry.ids) >= 3, name
        assert (entry.pairs != []) == name.startswith("vegetation.leaf_"), name
        assert set(entry.attributes) <= set(entry.ids), name
    pairs = definition.leaf_pairs()
    assert len(set(pairs.values())) == len(pairs)
    assert not set(pairs.values()) & set(ids)


def test_grey_panels_are_flat_labelled_simulated_and_kept(tmp_path: Path) -> None:
    path = write_grey_panels(tmp_path / "orss_synthetic.parquet", [5, 80])
    definition = load_starter_definition()
    request = definition.request
    pack = build_pack([path], definition.grid(), request=request)
    assert pack.ids == ("orss_synthetic:grey05", "orss_synthetic:grey80")
    grey = pack.get("orss_synthetic:grey80")
    assert grey.record.simulated is True
    np.testing.assert_allclose(grey.values, 0.8, rtol=0, atol=1e-6)


def test_a_measured_constant_spectrum_is_still_refused(tmp_path: Path) -> None:
    wavelengths = [float(w) for w in range(400, 2501, 5)]
    path = write_collection(
        tmp_path / "synth.parquet",
        [make_row(0, wavelengths=wavelengths, values=[0.2] * len(wavelengths))],
    )
    pack = build_pack([path], load_starter_definition().grid())
    assert pack.ids == ()
    assert pack.exclusions.totals == {"constant_values": 1}


def test_subset_keeps_values_and_accounts_for_the_rest(tmp_path: Path) -> None:
    path = write_grey_panels(tmp_path / "orss_synthetic.parquet", [5, 20, 50])
    pack = build_pack(
        [path],
        load_starter_definition().grid(),
        request=BuildRequest(selection={"include_simulated": True}),
    )
    small = pack.subset(["orss_synthetic:grey20"])
    assert small.ids == ("orss_synthetic:grey20",)
    assert small.exclusions.totals == {"name_not_selected": 2}
    saved = small.save(tmp_path / "small.parquet")
    assert MaterialPack.load(saved).ids == small.ids
    with pytest.raises(UnknownSpectrumError):
        pack.subset(["orss_synthetic:grey99"])


def _definition(ids: dict[str, str]) -> StarterDefinition:
    base = load_starter_definition()
    return base.model_copy(
        update={
            "collections": ["slum"],
            "greys_percent": [20],
            "classes": {
                name: StarterClass(test="painted", coverage="full", ids=[i])
                for name, i in ids.items()
            },
        }
    )


def _slum_folder(tmp_path: Path, material: str) -> Path:
    wavelengths = [float(w) for w in range(400, 2501, 5)]
    values = [0.2 + 0.05 * float(np.sin(w / 150.0)) for w in wavelengths]
    write_collection(
        tmp_path / "slum.parquet",
        [
            make_row(
                0,
                id="slum:a",
                collection="slum",
                material_name=material,
                material_category="man_made",
                wavelengths=wavelengths,
                values=values,
            )
        ],
        footer=make_footer(id="slum"),
    )
    return tmp_path


IDS = {"metal.painted": "slum:a", "reference.grey_panel_20": "orss_synthetic:grey20"}


def test_starter_pack_builds_listed_spectra_in_their_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(starter, "load_starter_definition", lambda: _definition(IDS))
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", str(_slum_folder(tmp_path, "Metal with paint")))
    pack = starter_pack()
    assert set(pack.classes) == set(IDS)
    assert pack.members("metal.painted") == ("slum:a",)


def test_wrong_release_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(starter, "load_starter_definition", lambda: _definition(IDS))
    with pytest.raises(StarterPackDataError, match=r"v0\.3\.0"):
        starter_pack(_slum_folder(tmp_path, "Something else"))


def test_missing_folder_or_file_says_how_to_get_the_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    with pytest.raises(StarterPackDataError, match=r"github\.com/null-jones/openspeclib"):
        starter_pack()
    with pytest.raises(StarterPackDataError, match=r"usgs_splib07\.parquet"):
        starter_pack(tmp_path)


def test_contact_sheet_draws_every_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "starter_contact_sheet",
        Path(__file__).parents[2] / "scripts" / "starter_contact_sheet.py",
    )
    assert spec is not None
    assert spec.loader is not None
    sheet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sheet)
    definition = _definition(IDS)
    monkeypatch.setattr(starter, "load_starter_definition", lambda: definition)
    monkeypatch.setattr(sheet, "load_starter_definition", lambda: definition)
    folder = _slum_folder(tmp_path, "Metal with paint")
    out = tmp_path / "sheet.png"
    assert sheet.main([str(folder), str(out)]) == 0
    assert out.stat().st_size > 1000
    assert sheet.main([]) == 2


def test_leaf_pairs_are_built_in_the_same_class_on_the_same_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wavelengths = [float(w) for w in range(400, 2403)]  # CABO ends at 2402 nm
    rows = [
        make_row(
            index,
            id=f"ecosis:{name}",
            collection="ecosis",
            quantity=quantity,
            material_name="Pinus strobus",
            material_category="vegetation",
            geometry="directional_hemispherical",
            wavelengths=wavelengths,
            values=[0.3 + 0.05 * float(np.sin(w / 150.0 + index)) for w in wavelengths],
        )
        for index, (name, quantity) in enumerate((("r", "reflectance"), ("t", "transmittance")))
    ]
    write_collection(tmp_path / "ecosis.parquet", rows, footer=make_footer(id="ecosis"))
    base = load_starter_definition()
    leaf = StarterClass(
        test="green_leaf", coverage="leaf", ids=["ecosis:r"], pairs=[("ecosis:r", "ecosis:t")]
    )
    definition = base.model_copy(update={"classes": {"vegetation.leaf_needle": leaf}})
    monkeypatch.setattr(starter, "load_starter_definition", lambda: definition)
    # the synthetic rows carry no foreoptic, so the shipped rules need one added
    monkeypatch.setattr(
        starter,
        "class_rule_requests",
        lambda: (ClassRuleRequest(class_name="vegetation.leaf_needle", name_patterns=["Pinus *"]),),
    )
    pack = starter_transmittance_pack(tmp_path)
    assert pack.members("vegetation.leaf_needle") == ("ecosis:t",)
    assert definition.leaf_pairs() == {"ecosis:r": "ecosis:t"}
    values = pack.get("ecosis:t").values
    beyond = pack.grid.wavelength_nm > 2400
    assert np.isnan(values[beyond]).all()  # not held, not invented
    assert np.isfinite(values[~beyond]).all()
