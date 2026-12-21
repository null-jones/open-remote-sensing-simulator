"""WP-1.3k against the real OpenSpecLib v0.3.0 release (``ORSS_OPENSPECLIB_DIR``): the default pack
admits the ECOSTRESS terms and MPL-2.0 with their attributions, admits laboratory spectra of
unknown geometry as flagged reflectance factors, and still excludes simulated spectra and field
spectra of unknown geometry. The oracle for the geometry rule reads the release files with
pyarrow and shares no code with the package."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from orss.core import SpectralGrid
from orss.materials import (
    ClassRule,
    MaterialPack,
    ReasonCode,
    SpectrumFacts,
    assign_class,
    build_pack,
)
from orss.materials.attributions import BALDRIDGE_2009

pytestmark = [pytest.mark.external, pytest.mark.slow]

_DIRECTORY = os.environ.get("ORSS_OPENSPECLIB_DIR")
if not _DIRECTORY:
    pytest.skip("ORSS_OPENSPECLIB_DIR is not set", allow_module_level=True)

GRID = SpectralGrid.regular(400.0, 2500.0, 5.0)
NON_LAB_VENUES = {"outdoor", "outdoors", "field", "airborne", "spaceborne", "greenhouse"}


def release_files() -> list[Path]:
    found = []
    for path in sorted(Path(str(_DIRECTORY)).glob("*.parquet")):
        metadata = pq.read_schema(path).metadata or {}
        if b"openspeclib" in metadata and b"openspeclib_index" not in metadata:
            found.append(path)
    return found


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    return build_pack(release_files(), GRID)


@pytest.fixture(scope="module")
def unknown_rows() -> dict[str, dict[str, Any]]:
    """Every row of unknown geometry in the release, with the metadata the rule reads."""
    out: dict[str, dict[str, Any]] = {}
    for path in release_files():
        names = pq.read_schema(path).names
        wanted = [
            c
            for c in (
                "id",
                "geometry",
                "quantity",
                "measurement_instrument_type",
                "measurement_laboratory",
                "measurement_venue",
                "measurement_processing",
            )
            if c in names
        ]
        table = pq.read_table(path, columns=wanted).to_pylist()
        for row in table:
            if row["geometry"] == "unknown":
                out[row["id"]] = row
    return out


def independent_is_laboratory(row: dict[str, Any]) -> bool:
    """The rule written again from the description in docs/physics/materials.md 2."""
    venue = (row.get("measurement_venue") or "").strip().lower()
    kind = row.get("measurement_instrument_type")
    lab = row.get("measurement_laboratory")
    if venue in NON_LAB_VENUES:
        return False
    if venue in {"laboratory", "indoors"}:
        return True
    if kind == "imaging_spectrometer":
        return False
    if kind in {"laboratory_spectrometer", "ftir"}:
        return True
    return bool(lab and lab.strip())


def test_the_new_licences_are_admitted_with_their_attributions(pack: MaterialPack) -> None:
    """Item 1: ECOSTRESS (terms of use) and SLUM (MPL-2.0) spectra are in the default pack, and the
    footer carries the citations and the notice."""
    licences = pack.metadata["licences_included"]
    assert licences["LicenseRef-ECOSTRESS-Terms"] > 1900
    assert licences["MPL-2.0"] == 74
    by_licence = {a["licence"]: a for a in pack.metadata["attributions"]}
    assert set(by_licence) == {"LicenseRef-ECOSTRESS-Terms", "MPL-2.0"}
    eco = by_licence["LicenseRef-ECOSTRESS-Terms"]
    assert eco["spectra"] == licences["LicenseRef-ECOSTRESS-Terms"]
    assert any("Meerdink" in c and "230, 111196" in c for c in eco["citations"])
    assert BALDRIDGE_2009 in eco["citations"]
    mpl = by_licence["MPL-2.0"]
    assert mpl["collections"] == ["slum"]
    assert "https://www.mozilla.org/en-US/MPL/2.0/" in mpl["notice"]
    assert "10.5281/zenodo.4263842" in mpl["notice"]
    assert any("Kotthaus" in c for c in mpl["citations"])


def test_unknown_geometry_laboratory_spectra_are_admitted_and_flagged(
    pack: MaterialPack, unknown_rows: dict[str, dict[str, Any]]
) -> None:
    """Item 2: every admitted spectrum of unknown geometry is flagged, is a laboratory measurement
    by an independent reading of the metadata, and is not simulated; every flagged spectrum is of
    unknown geometry and a reflectance factor; the count is the oracle's, less the spectra the
    ordinary processing rules refuse."""
    assumed = {r.spectrum_id: r for r in pack.records if r.geometry_assumed}
    assert {r.spectrum_id for r in pack.records if r.geometry == "unknown"} == set(assumed)
    expected = {
        sid
        for sid, row in unknown_rows.items()
        if row["quantity"] == "reflectance"
        and "simulated" not in (row.get("measurement_processing") or [])
        and independent_is_laboratory(row)
    }
    assert set(assumed) <= expected
    refused = {e.spectrum_id for e in pack.exclusions.entries} & expected
    assert set(assumed) | refused == expected  # nothing else is lost
    assert len(refused) < 0.1 * len(expected)  # by coverage and range rules only
    assert 650 < len(assumed) < 800
    for record in assumed.values():
        assert record.reflectance_kind == "reflectance_factor"
        assert record.reflectance_tier == "B"
        assert record.scale == "sample"
        assert record.simulated in (False, None)
    reasons = {e.spectrum_id: e.reason for e in pack.exclusions.entries}
    for sid in expected & refused:
        assert reasons[sid] is not ReasonCode.GEOMETRY_NOT_ALLOWED


def test_simulated_and_field_spectra_of_unknown_geometry_stay_excluded(
    pack: MaterialPack, unknown_rows: dict[str, dict[str, Any]]
) -> None:
    """Item 2: no simulated spectrum and no field, airborne or image spectrum of unknown geometry
    is in the pack; they are excluded for their geometry."""
    in_pack = {r.spectrum_id for r in pack.records}
    simulated = {
        sid
        for sid, row in unknown_rows.items()
        if "simulated" in (row.get("measurement_processing") or [])
    }
    assert simulated  # the release has some (USGS computed mixtures and EcoSIS)
    assert not simulated & in_pack
    field = {
        sid
        for sid, row in unknown_rows.items()
        if row["quantity"] == "reflectance"
        and sid not in simulated
        and not independent_is_laboratory(row)
    }
    assert len(field) > 300  # GHISA field spectra, EcoSIS image pixels
    assert not field & in_pack
    reasons = {e.spectrum_id: e.reason for e in pack.exclusions.entries}
    assert {reasons[s] for s in field} == {ReasonCode.GEOMETRY_NOT_ALLOWED}
    assert {reasons[s] for s in simulated} <= {
        ReasonCode.GEOMETRY_NOT_ALLOWED,
        ReasonCode.QUANTITY_NOT_SELECTED,
    }


def test_the_default_pack_size_and_round_trip(pack: MaterialPack, tmp_path: Path) -> None:
    """The default pack on the release: 27,668 spectra (24,956 before WP-1.3k), and it saves and
    loads back equal."""
    assert 27_500 < len(pack) < 27_800
    assert pack.metadata["pack_format_version"] == "2.2.0"
    again = MaterialPack.load(pack.save(tmp_path / "default.parquet"))
    assert again == pack
    assert again.metadata["attributions"] == pack.metadata["attributions"]


def test_slum_status_and_the_description_separate_new_from_weathered_materials() -> None:
    """Item 4 on the real data: SLUM's ``sample_description`` says ``Status: New`` or
    ``Status: Weathered`` for its asphalt and concrete, which a class rule can use."""
    from orss.materials import open_collection

    path = next(p for p in release_files() if p.name.startswith("slum"))
    rules = (
        ClassRule(
            "new_paving",
            subcategories=frozenset({"Road asphalt", "Concrete", "Asphalt roofing"}),
            description_patterns=("*Status: New*",),
        ),
        ClassRule(
            "aged_paving",
            subcategories=frozenset({"Road asphalt", "Concrete", "Asphalt roofing"}),
        ),
    )
    classes: dict[str, int] = {}
    for row in open_collection(path).rows():
        facts = SpectrumFacts(
            row.material_category,
            row.material_name,
            row.material_subcategory,
            "slum",
            row.sample_description,
        )
        cls = assign_class(rules, facts)
        classes[cls] = classes.get(cls, 0) + 1
    assert classes["new_paving"] > 0
    assert classes["aged_paving"] > classes["new_paving"]
