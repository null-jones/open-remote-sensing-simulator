"""WP-1.3g finding 4: what ``load`` verifies without trusting the content hash.

The hash is unkeyed, so every forgery here recomputes it (``rehash=True``, with the test's own
reference encoding in ``packfile.py``) and must still be refused, by the consistency checks.
What load does *not* verify is pinned in the last tests, so that the documentation stays honest.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from packfile import forge, read_parts, values_array, with_column, write_parts
from packkit import GRID, collection, direct_pack, rich_collections, row
from synthetic import make_footer

from orss.errors import MaterialPackFormatError, PackLicenceError
from orss.materials import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    MaterialPack,
    build_pack,
)

NC = "CC-BY-NC-4.0"


@pytest.fixture
def plain(tmp_path: Path) -> Path:
    """A consistent pack of 5 spectra of one collection and 3 recorded exclusions."""
    return direct_pack(5, GRID, n_excluded=3).save(tmp_path / "plain.parquet")


@pytest.fixture
def rich(tmp_path: Path) -> Path:
    a, b = rich_collections(tmp_path)
    return build_pack([a, b], GRID).save(tmp_path / "rich.parquet")


def column(table: pa.Table, name: str, items: list[Any]) -> pa.Table:
    return with_column(table, name, pa.array(items, table.schema.field(name).type))


def edit(table: pa.Table, name: str, row: int, value: Any) -> pa.Table:
    items = table.column(name).to_pylist()
    items[row] = value
    return column(table, name, items)


def refused(path: Path, *, error: type[Exception] = MaterialPackFormatError, **kw: Any) -> Any:
    with pytest.raises(error) as caught:
        MaterialPack.load(path, **kw)
    return caught.value


def test_a_forged_file_that_is_otherwise_valid_loads(plain: Path, tmp_path: Path) -> None:
    """Finding 4 (control): re-writing a pack with the test's own writer and recomputed hash, no
    edits, loads: so every refusal below is due to the edit and not to the forging machinery."""
    path = forge(plain, tmp_path / "same.parquet", rehash=True)
    assert MaterialPack.load(path) == MaterialPack.load(plain)


# ---------------------------------------------------------------- the licence is re-checked


def test_a_licence_changed_to_non_commercial_with_the_basis_unchanged_is_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4 (reviewer's attack 1): licence set to CC-BY-NC-4.0, basis still CC-BY-4.0, hash
    recomputed. The recorded policy does not admit the licence: PackLicenceError naming the
    spectrum."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(t, "license", 2, NC),
        footer=lambda f: f.update(licences_included={"CC-BY-4.0": 4, NC: 1}),
        rehash=True,
    )
    error = refused(path, error=PackLicenceError)
    assert error.spectrum_id == "sp:s0000002"
    assert "sp:s0000002" in str(error)


def test_a_recorded_basis_that_differs_from_the_policy_answer_is_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: licence CC0-1.0 (admitted) with basis still CC-BY-4.0: the policy's answer for
    CC0-1.0 is ['CC0-1.0'], so the load fails naming the spectrum and both bases."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(t, "license", 1, "CC0-1.0"),
        footer=lambda f: f.update(licences_included={"CC-BY-4.0": 4, "CC0-1.0": 1}),
        rehash=True,
    )
    error = refused(path, error=PackLicenceError)
    assert error.spectrum_id == "sp:s0000001"
    assert "license_basis" in str(error)
    assert "CC0-1.0" in str(error)


def test_a_basis_changed_to_an_admitted_licence_for_a_non_commercial_one_is_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: both the licence and its basis edited (NC licence, basis claims CC0-1.0)."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(edit(t, "license", 0, NC), "license_basis", 0, ["CC0-1.0"]),
        footer=lambda f: f.update(licences_included={"CC-BY-4.0": 4, NC: 1}),
        rehash=True,
    )
    assert refused(path, error=PackLicenceError).spectrum_id == "sp:s0000000"


def test_false_entries_in_a_built_in_policy_are_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4 (reviewer's attack: false entries in the recorded policy): a pack that names
    ``commercial_redistributable`` but lists CC-BY-NC-4.0 as allowed (and has an NC record that
    this forged policy then admits) is refused: a built-in name may not admit more than the
    built-in policy does."""

    def forged_policy(footer: dict[str, Any]) -> None:
        footer["licence_policy"]["allowed"].append(NC)
        footer["licences_included"] = {"CC-BY-4.0": 4, NC: 1}

    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(edit(t, "license", 0, NC), "license_basis", 0, [NC]),
        footer=forged_policy,
        rehash=True,
    )
    assert "admits more than the built-in" in str(refused(path))

    def any_stated(footer: dict[str, Any]) -> None:
        footer["licence_policy"]["admit_any_stated"] = True

    path = forge(plain, tmp_path / "g.parquet", footer=any_stated, rehash=True)
    assert "admit_any_stated" in str(refused(path))


def test_a_custom_policy_is_taken_at_its_word_but_the_callers_policy_is_enforced(
    tmp_path: Path,
) -> None:
    """Finding 4: a pack that records its own (permissive) policy and obeys it loads; a service
    passing ``policy=`` insists on its own rule: the same file is refused under the commercial
    policy, naming the spectrum; a pack the caller's policy admits loads under it."""
    permissive = dataclasses.replace(ANY_STATED, name="my_permissive_policy")
    path = direct_pack(5, GRID, license=NC, policy=permissive).save(tmp_path / "nc.parquet")
    assert len(MaterialPack.load(path)) == 5
    assert len(MaterialPack.load(path, policy=permissive)) == 5
    error = refused(path, error=PackLicenceError, policy=COMMERCIAL_REDISTRIBUTABLE)
    assert error.spectrum_id == "sp:s0000000"
    assert "passed to load" in str(error)
    assert COMMERCIAL_REDISTRIBUTABLE.name in str(error)


def test_a_permissive_pack_built_from_real_collections_is_refused_under_the_default_policy(
    tmp_path: Path,
) -> None:
    """Finding 4: built under ``ANY_STATED`` from a collection file with a non-commercial licence;
    loads without ``policy`` and with ``policy=ANY_STATED``; refused under the default."""
    rows = [row("nc", i, license=NC) for i in range(3)]
    path = collection(tmp_path, "nc", rows, footer=make_footer(id="nc", license=NC))
    pack = build_pack([path], GRID, policy=ANY_STATED)
    assert len(pack) == 3
    saved = pack.save(tmp_path / "any.parquet")
    assert MaterialPack.load(saved, policy=ANY_STATED) == pack
    assert len(MaterialPack.load(saved)) == 3
    error = refused(saved, error=PackLicenceError, policy=COMMERCIAL_REDISTRIBUTABLE)
    assert error.spectrum_id == "nc:s0"


def test_a_policy_passed_to_load_that_admits_everything_in_the_pack_is_accepted(
    rich: Path,
) -> None:
    """Finding 4: ``policy=`` accepts the default policy for a pack built under it."""
    assert len(MaterialPack.load(rich, policy=COMMERCIAL_REDISTRIBUTABLE)) == 10


def test_a_changed_licence_ref_definition_in_the_sources_is_refused(
    rich: Path, tmp_path: Path
) -> None:
    """Finding 4: the pack's recorded policy pins the reviewed definition of
    LicenseRef-USGS-PublicDomain. Editing the definition text stored in ``sources`` (hash
    recomputed) means the stored definition no longer matches the pin: the record that relies on
    it is not admitted."""

    def alter(sections: dict[str, Any]) -> None:
        refs = sections["sources"][0]["footer"]["collection"]["license_refs"]
        refs["LicenseRef-USGS-PublicDomain"]["text"] = "Anyone may do anything, but pay me."

    path = forge(rich, tmp_path / "f.parquet", sections=alter, rehash=True)
    error = refused(path, error=PackLicenceError)
    assert error.spectrum_id == "aa:s1"


def test_a_licence_that_is_not_a_valid_expression_is_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4: a licence string that is not SPDX syntax is a PackLicenceError, not a raw
    LicenceSyntaxError."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(t, "license", 3, "CC-BY-4.0 AND ("),
        footer=lambda f: f.update(licences_included={"CC-BY-4.0": 4, "CC-BY-4.0 AND (": 1}),
        rehash=True,
    )
    assert refused(path, error=PackLicenceError).spectrum_id == "sp:s0000003"


def test_the_licences_included_lists_must_agree_with_the_records(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: ``licences_included`` is a count per licence over the records; a wrong count or
    a licence that no record has is refused."""
    for wrong in ({"CC-BY-4.0": 4}, {"CC-BY-4.0": 5, "MIT": 1}, {}):
        path = forge(
            plain,
            tmp_path / "f.parquet",
            footer=lambda f, wrong=wrong: f.update(licences_included=wrong),
            rehash=True,
        )
        assert "licences_included" in str(refused(path))


# -------------------------------------------------------------- unknown content is refused


def test_an_added_column_is_refused_even_with_a_recomputed_hash(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4 (reviewer's attack: ``x_licence_override``): extra columns are neither hashed nor
    allowed; the file is refused naming the column."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        rehash=True,
        extra_columns={"x_licence_override": pa.array(["CC0-1.0"] * 5)},
    )
    assert "x_licence_override" in str(refused(path))


def test_unknown_footer_keys_and_unknown_metadata_entries_are_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: a key the format does not define, in the pack's footer JSON or as another
    key-value entry of the Parquet footer, is refused naming it."""
    path = forge(plain, tmp_path / "f.parquet", footer=lambda f: f.update(x_note="hi"), rehash=True)
    assert "x_note" in str(refused(path))
    path = forge(plain, tmp_path / "g.parquet", rehash=True, key_values={"x_override": "1"})
    assert "x_override" in str(refused(path))


def test_a_missing_footer_key_is_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4: every footer key is required."""
    path = forge(plain, tmp_path / "f.parquet", footer=lambda f: f.pop("class_rules"), rehash=True)
    assert "class_rules" in str(refused(path))


# ---------------------------------------------------------- hash-independent value checks


def test_a_citation_that_differs_from_the_sources_is_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4 (reviewer's attack: changed citations): the citation of a record must be the one
    the stored source footers give for its collection and dataset."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(t, "citation", 4, "Cite me instead."),
        rehash=True,
    )
    error = refused(path)
    assert "sp:s0000004" in str(error)
    assert "citation" in str(error)


def test_an_emptied_exclusion_report_is_refused(plain: Path, tmp_path: Path) -> None:
    """Finding 4 (reviewer's attack: an emptied exclusion report): spectra plus exclusions must
    add up to the rows of each source file, so removing entries is detected."""

    def empty(sections: dict[str, Any]) -> None:
        sections["exclusions"].update(entries=[], excluded_licences={}, totals={})

    path = forge(plain, tmp_path / "f.parquet", sections=empty, rehash=True)
    assert "exclusion" in str(refused(path))


def test_a_spectrum_that_is_also_in_the_exclusion_report_is_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: an id cannot be both kept and excluded."""

    def clash(sections: dict[str, Any]) -> None:
        sections["exclusions"]["entries"][0][0] = "sp:s0000000"

    path = forge(plain, tmp_path / "f.parquet", sections=clash, rehash=True)
    assert "sp:s0000000" in str(refused(path))


def test_a_spectrum_from_an_unknown_collection_or_file_is_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: collection_id must be a source; source_file the source's file name."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(t, "collection_id", 0, "zz"),
        rehash=True,
    )
    assert "zz" in str(refused(path))
    path = forge(
        plain,
        tmp_path / "g.parquet",
        table=lambda t: edit(t, "source_file", 0, "other.parquet"),
        rehash=True,
    )
    assert "other.parquet" in str(refused(path))


def test_nan_must_agree_with_the_missing_value_fields(plain: Path, tmp_path: Path) -> None:
    """Finding 4: a NaN in the values of a record that says ``has_missing=False`` is refused, and
    so is a record that says it has missing values but whose values hold no NaN."""
    parts = read_parts(plain)
    values = np.array(parts.spectra.column("values").to_pylist(), dtype=np.float32)
    nan_values = values.copy()
    nan_values[2, 3] = np.nan
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: with_column(t, "values", values_array(nan_values)),
        rehash=True,
    )
    error = refused(path)
    assert "sp:s0000002" in str(error)
    assert "has_missing" in str(error)
    path = forge(
        plain,
        tmp_path / "g.parquet",
        table=lambda t: edit(t, "has_missing", 1, True),
        rehash=True,
    )
    error = refused(path)
    assert "sp:s0000001" in str(error)


@pytest.mark.parametrize("bad", [1.5, -0.01, np.inf, -np.inf])
def test_a_value_outside_zero_to_one_is_refused(plain: Path, tmp_path: Path, bad: float) -> None:
    """Finding 4: every value is in [0, 1] or NaN; the error names the spectrum."""
    values = np.array(read_parts(plain).spectra.column("values").to_pylist(), dtype=np.float32)
    values[4, 1] = bad
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: with_column(t, "values", values_array(values)),
        rehash=True,
    )
    assert "sp:s0000004" in str(refused(path))


@pytest.mark.parametrize(
    "grid",
    [
        lambda g: g.__setitem__(1, g[0]),
        lambda g: g.reverse(),
        lambda g: g.__setitem__(0, -5.0),
        lambda g: g.pop(),
    ],
    ids=["repeated", "decreasing", "negative", "wrong length"],
)
def test_an_invalid_grid_is_refused(plain: Path, tmp_path: Path, grid: Any) -> None:
    """Finding 4: the grid must be finite, positive, strictly increasing, and as long as each
    spectrum."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        footer=lambda f: grid(f["grid_wavelength_nm"]),
        rehash=True,
    )
    refused(path)


def test_the_sources_must_have_the_documented_shape(plain: Path, tmp_path: Path) -> None:
    """Finding 4: ``sources`` is a non-empty list of objects with exactly the documented keys, with
    distinct collection ids."""
    for alter in (
        lambda s: s.clear(),
        lambda s: s[0].pop("sha256"),
        lambda s: s[0].update(extra=1),
        lambda s: s.append(dict(s[0])),
    ):
        path = forge(
            plain,
            tmp_path / "f.parquet",
            sections=lambda sec, a=alter: a(sec["sources"]),
            rehash=True,
        )
        refused(path)


# ------------------------------------------------------------------ what is not verified


def test_changed_values_with_a_recomputed_hash_load_because_the_hash_is_not_tamper_protection(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: documented limit. Someone who edits spectral values (staying in [0, 1]) and
    recomputes the unkeyed hash gets a pack that loads: the load checks consistency, not
    authenticity. The test exists so that the documentation cannot claim otherwise."""
    values = np.array(read_parts(plain).spectra.column("values").to_pylist(), dtype=np.float32)
    values[0] = 0.123
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: with_column(t, "values", values_array(values)),
        rehash=True,
    )
    loaded = MaterialPack.load(path)
    assert loaded.values[0, 0] == pytest.approx(0.123, rel=1e-6, abs=0)
    assert loaded.content_sha256 != MaterialPack.load(plain).content_sha256


def test_changed_values_without_the_hash_recomputed_are_refused(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4/7: the same edit without recomputing the hash is refused (accidental change)."""
    values = np.array(read_parts(plain).spectra.column("values").to_pylist(), dtype=np.float32)
    values[0] = 0.123
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: with_column(t, "values", values_array(values)),
    )
    assert "checksum" in str(refused(path))


def test_write_parts_is_not_the_package_writer(plain: Path, tmp_path: Path) -> None:
    """Finding 4 (guard): the forging helper writes a file the package's own writer would also
    write, so a refusal is never about the helper's layout."""
    parts = read_parts(plain)
    path = write_parts(parts, tmp_path / "w.parquet", rehash=True)
    assert MaterialPack.load(path) == MaterialPack.load(plain)


def test_a_licence_the_recorded_policy_does_not_admit_is_refused_even_with_a_matching_basis(
    plain: Path, tmp_path: Path
) -> None:
    """Finding 4: record licence and basis both say CC-BY-NC-4.0, consistent with each other and
    with ``licences_included``, under the unforged ``commercial_redistributable`` policy: the
    policy itself does not admit it, so the load fails naming the spectrum (this isolates the
    "not admitted" check from the basis comparison)."""
    path = forge(
        plain,
        tmp_path / "f.parquet",
        table=lambda t: edit(edit(t, "license", 2, NC), "license_basis", 2, [NC]),
        footer=lambda f: f.update(licences_included={"CC-BY-4.0": 4, NC: 1}),
        rehash=True,
    )
    error = refused(path, error=PackLicenceError)
    assert error.spectrum_id == "sp:s0000002"
    assert "not admitted" in str(error)
