"""WP-1.3j items 5, 6 and 8: what a pack file's checks protect against, the constructor, and the
integrity of the footer and the format versions."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from packfile import NEW_IN_2_1, NEW_IN_2_2, forge, read_parts, with_column, write_parts
from packkit import AXIS, GRID, collection, direct_pack, rich_collections, row

from orss.core import SpectralGrid
from orss.errors import (
    MaterialPackFormatError,
    PackIntegrityError,
    PackLicenceError,
    PackLimitError,
    PackNotFoundError,
)
from orss.materials import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    LicencePolicy,
    MaterialPack,
    PackLimits,
    build_pack,
)
from orss.materials.licence import LicenceRefPin

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def rich(tmp_path_factory: pytest.TempPathFactory) -> tuple[MaterialPack, Path]:
    directory = tmp_path_factory.mktemp("integrity")
    a, b = rich_collections(directory)
    pack = build_pack([a, b], GRID)
    return pack, pack.save(directory / "rich.parquet")


# ------------------------------------------------------------------ item 5: what policy= protects


def _relabelled(tmp_path: Path) -> tuple[MaterialPack, MaterialPack, Path, Path]:
    """A pack of non-commercial spectra, and the same pack relabelled through the public API: its
    records say CC-BY-4.0, its recorded policy is the commercial one, its counts agree."""
    original = direct_pack(3, GRID, license="CC-BY-NC-4.0", policy=ANY_STATED)
    records = [
        dataclasses.replace(r, license="CC-BY-4.0", license_basis=("CC-BY-4.0",))
        for r in original.records
    ]
    meta = original.metadata
    meta["licence_policy"] = COMMERCIAL_REDISTRIBUTABLE.to_dict()
    meta["licences_included"] = {"CC-BY-4.0": 3}
    relabelled = MaterialPack(original.grid, original.values, records, meta)
    return (
        original,
        relabelled,
        original.save(tmp_path / "original.parquet"),
        relabelled.save(tmp_path / "relabelled.parquet"),
    )


def test_policy_checks_the_files_claims_and_only_the_hash_protects_against_relabelling(
    tmp_path: Path,
) -> None:
    """Item 5: ``policy=`` re-checks the file's licence claims against the file's own stored
    definitions. The original (non-commercial) pack is refused under the commercial policy; the
    same pack relabelled through the public API (records changed to CC-BY-4.0, saved) loads under
    ``policy=COMMERCIAL_REDISTRIBUTABLE`` without ``expected_sha256``, and is refused with the
    hash of the original, which the caller got from a trusted source."""
    original, relabelled, original_path, relabelled_path = _relabelled(tmp_path)
    with pytest.raises(PackLicenceError, match=r"CC-BY-NC-4\.0"):
        MaterialPack.load(original_path, policy=COMMERCIAL_REDISTRIBUTABLE)
    loaded = MaterialPack.load(relabelled_path, policy=COMMERCIAL_REDISTRIBUTABLE)
    assert {r.license for r in loaded.records} == {"CC-BY-4.0"}  # the relabelling worked
    with pytest.raises(PackIntegrityError, match="not the pack you expected") as caught:
        MaterialPack.load(
            relabelled_path,
            policy=COMMERCIAL_REDISTRIBUTABLE,
            expected_sha256=original.content_sha256,
        )
    assert caught.value.expected == original.content_sha256
    assert caught.value.found == relabelled.content_sha256
    assert isinstance(caught.value, MaterialPackFormatError)
    assert str(relabelled_path) in str(caught.value)


def test_expected_sha256_accepts_the_right_hash_and_is_checked_before_any_data_is_read(
    rich: tuple[MaterialPack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 5: with the pack's own hash the file loads; with another it is refused from the footer,
    before a data page is read."""
    pack, path = rich
    assert MaterialPack.load(path, expected_sha256=pack.content_sha256) == pack
    import pyarrow.parquet as pq

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("data was read before the hash was compared")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", forbidden)
    with pytest.raises(PackIntegrityError):
        MaterialPack.load(path, expected_sha256="0" * 64)


@pytest.mark.parametrize("bad", ["abc", "G" * 64, "A" * 64, "0" * 63, "0" * 65, ""])
def test_expected_sha256_must_be_64_lower_case_hex_digits(
    rich: tuple[MaterialPack, Path], bad: str
) -> None:
    """Item 5: a malformed expected hash is the caller's mistake, refused as such, not reported as a
    corrupt file."""
    with pytest.raises(ValueError, match="64 lower-case hexadecimal"):
        MaterialPack.load(rich[1], expected_sha256=bad)
    with pytest.raises(TypeError, match="expected_sha256"):
        MaterialPack.load(rich[1], expected_sha256=123)  # type: ignore[arg-type]


def test_a_missing_file_is_not_a_corrupt_pack(tmp_path: Path) -> None:
    """Item 10: a path with no file raises PackNotFoundError (a MaterialError and a
    FileNotFoundError, not a MaterialPackFormatError); a directory is a format error."""
    with pytest.raises(PackNotFoundError, match=r"nothing\.parquet") as caught:
        MaterialPack.load(tmp_path / "nothing.parquet")
    assert isinstance(caught.value, FileNotFoundError)
    assert not isinstance(caught.value, MaterialPackFormatError)
    with pytest.raises(MaterialPackFormatError):
        MaterialPack.load(tmp_path)


# ------------------------------------------------------------------ item 6: the constructor


def test_every_way_of_making_a_pack_round_trips_through_save_and_load(
    rich: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Item 6: a pack made by ``build_pack``, by the constructor, by ``render_ready``, by ``load``
    (saved again) and by loading a pack of format 2.0.0 saves and loads back equal to itself, with
    the same hash."""
    built, _ = rich
    hole = [w for w in AXIS if not 900.0 < w < 1200.0]
    partial = build_pack(
        [
            collection(
                tmp_path,
                "pp",
                [
                    row("pp", 0, 0.3),
                    row(
                        "pp",
                        1,
                        wavelengths=hole,
                        values=[0.3 + 0.1 * float(np.sin(w / 300.0)) for w in hole],
                    ),
                ],
            )
        ],
        GRID,
    )
    assert not partial.is_render_ready
    constructed = direct_pack(4, GRID, n_excluded=2)
    from_meta = MaterialPack(built.grid, built.values, list(built.records), built.metadata)
    ready = built.render_ready()
    loaded_old = MaterialPack.load(FIXTURES / "pack_2_0_0.parquet")
    packs = {
        "built": built,
        "constructed": constructed,
        "from_own_metadata": from_meta,
        "render_ready": ready,
        "partial": partial,
        "partial_render_ready": partial.render_ready(),
        "upgraded_2_0": loaded_old,
    }
    for name, pack in packs.items():
        path = pack.save(tmp_path / f"{name}.parquet")
        again = MaterialPack.load(path)
        assert again == pack, name
        assert again.content_sha256 == pack.content_sha256, name
        twice = MaterialPack.load(again.save(tmp_path / f"{name}2.parquet"))
        assert twice == pack, name


def test_the_constructor_sets_the_format_version_and_refuses_another(tmp_path: Path) -> None:
    """Item 6: ``pack_format_version`` need not be given (the constructor sets it), may be the
    current one, and is refused if it is another: no way to write a pack that declares a version
    it does not follow."""
    pack = direct_pack(2, GRID)
    meta = pack.metadata
    del meta["pack_format_version"]
    again = MaterialPack(pack.grid, pack.values, list(pack.records), meta)
    assert again == pack
    assert again.metadata["pack_format_version"] == "2.2.0"
    meta["pack_format_version"] = "2.0.0"
    with pytest.raises(MaterialPackFormatError, match="pack_format_version"):
        MaterialPack(pack.grid, pack.values, list(pack.records), meta)
    meta["pack_format_version"] = "2.2.0"
    MaterialPack(pack.grid, pack.values, list(pack.records), meta)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m.update(surprise=1), "unknown \\['surprise'\\]"),
        (lambda m: m.pop("processing"), "missing \\['processing'\\]"),
        (lambda m: m.pop("exclusions"), "'exclusions' is missing"),
        (lambda m: m.update(sources=None), "'sources' is missing"),
        (lambda m: m.update(created=float("nan")), "JSON"),
        (lambda m: m.update(processing={"x": {1, 2}}), "JSON"),
        (lambda m: m.update(licences_included={"MIT": 99}), "licences_included"),
        (lambda m: m.update(licences_included={}), "licences_included"),
    ],
    ids=[
        "unknown key",
        "missing footer key",
        "missing section",
        "null section",
        "NaN",
        "not JSON",
        "wrong count",
        "no counts",
    ],
)
def test_the_constructor_refuses_metadata_that_load_would_refuse(edit: Any, message: str) -> None:
    """Item 6: unknown or missing keys, values that are not JSON and counts that disagree with the
    records are refused at construction, naming the key."""
    pack = direct_pack(2, GRID)
    meta = pack.metadata
    edit(meta)
    with pytest.raises(MaterialPackFormatError, match=message):
        MaterialPack(pack.grid, pack.values, list(pack.records), meta)


def test_the_constructor_refuses_a_licence_the_recorded_policy_does_not_admit_and_bad_accounting(
    tmp_path: Path,
) -> None:
    """Item 6: the licence re-decision and the accounting of spectra against the sources, which
    ``load`` does, are done by the constructor too, so a pack that exists is a pack that loads."""
    pack = direct_pack(3, GRID)
    nc = [
        dataclasses.replace(r, license="CC-BY-NC-4.0", license_basis=("CC-BY-NC-4.0",))
        for r in pack.records
    ]
    meta = pack.metadata
    meta["licences_included"] = {"CC-BY-NC-4.0": 3}
    with pytest.raises(MaterialPackFormatError, match="not admitted"):
        MaterialPack(pack.grid, pack.values, nc, meta)
    meta = pack.metadata
    meta["sources"][0]["num_rows"] += 1
    with pytest.raises(MaterialPackFormatError, match="source has"):
        MaterialPack(pack.grid, pack.values, list(pack.records), meta)
    meta = pack.metadata
    meta["sources"][0]["file_name"] = "other.parquet"
    with pytest.raises(MaterialPackFormatError, match="source_file"):
        MaterialPack(pack.grid, pack.values, list(pack.records), meta)


def test_a_string_with_a_lone_surrogate_is_refused_by_the_constructor() -> None:
    """Item 6: text Parquet cannot store would make ``save`` fail on a pack that exists; the
    constructor refuses it."""
    pack = direct_pack(2, GRID)
    records = [dataclasses.replace(pack.records[0], name="bad \ud800"), pack.records[1]]
    with pytest.raises(MaterialPackFormatError, match="cannot store"):
        MaterialPack(pack.grid, pack.values, records, pack.metadata)


# ------------------------------------------------------------------ item 8: footer integrity


def _raw_footer_with_duplicate(path: Path, where: str) -> bytes:
    parts = read_parts(path)
    from packfile import canonical_json

    text = canonical_json(parts.footer).decode("utf-8")
    if where == "top":
        return (text[:-1] + ',"created":null}').encode()
    marker = '"licence_policy":{'
    i = text.index(marker) + len(marker)
    return (text[:i] + '"name":"x",' + text[i:]).encode()


@pytest.mark.parametrize("where", ["top", "nested"])
def test_a_repeated_key_anywhere_in_the_footer_is_refused(
    rich: tuple[MaterialPack, Path], tmp_path: Path, where: str
) -> None:
    """Item 8: JSON with a repeated key parses to the last value, the hash (over the parsed
    value) is unchanged and the file loaded before; now a repeated key, at the top or inside the
    recorded policy, is refused naming the key."""
    pack, path = rich
    parts = read_parts(path)
    target = write_parts(
        parts, tmp_path / "dup.parquet", raw_footer=_raw_footer_with_duplicate(path, where)
    )
    with pytest.raises(MaterialPackFormatError, match="more than once") as caught:
        MaterialPack.load(target)
    assert ("'created'" if where == "top" else "'name'") in str(caught.value)
    assert MaterialPack.load(path) == pack  # the unmodified file loads


def _as_2_0(
    source: Path, target: Path, *, keep_new_columns: bool = False, edit: Any = None
) -> Path:
    """The pack re-encoded as format 2.0.0 with its hash recomputed (as the reviewer did)."""
    parts = read_parts(source)
    parts.footer["pack_format_version"] = "2.0.0"
    del parts.footer["attributions"]  # the 2.2.0 footer keys
    del parts.footer["class_rule_matches"]
    parts.spectra = parts.spectra.drop_columns(
        [c for c in parts.spectra.column_names if c in NEW_IN_2_2]
    )
    if not keep_new_columns:
        parts.spectra = parts.spectra.drop_columns(
            [c for c in parts.spectra.column_names if c in NEW_IN_2_1]
        )
    if edit is not None:
        edit(parts)
    return write_parts(parts, target, rehash=True)


def test_a_pack_re_encoded_as_2_0_0_reports_its_true_format_version(
    rich: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Item 8: a file of format 2.0.0 (here a 2.1 pack re-encoded without the 2.1 columns and
    re-hashed) loads, with the scales lost, as it must; the pack reports ``format_version``
    "2.0.0" and ``metadata["file_format_version"]`` "2.0.0" (it used to say 2.1.0), while
    ``pack_format_version`` is what a save writes (2.1.0). A pack built here reports 2.1.0, and a
    pack saved after an upgrade loads back as 2.1.0."""
    pack, path = rich
    old = MaterialPack.load(_as_2_0(path, tmp_path / "old.parquet"))
    assert old.format_version == "2.0.0"
    assert old.metadata["file_format_version"] == "2.0.0"
    assert old.metadata["pack_format_version"] == "2.2.0"
    assert {r.scale for r in old.records} == {"unknown"}
    assert {r.geometry_assumed for r in old.records} == {False}
    assert pack.format_version == pack.metadata["file_format_version"] == "2.2.0"
    saved = MaterialPack.load(old.save(tmp_path / "again.parquet"))
    assert saved.format_version == "2.2.0"
    assert saved == old


def test_a_2_0_file_must_have_exactly_the_2_0_columns_and_a_2_1_file_the_2_1_columns(
    rich: tuple[MaterialPack, Path], tmp_path: Path
) -> None:
    """Item 8, the rule: a file has exactly the columns of the minor version it declares, in order.
    A file that declares 2.0.0 but carries the 2.1-only columns (scale, simulated, ...) is refused,
    naming them and the version, even with a recomputed hash; so is a file that declares 2.1.0 and
    lacks them."""
    _, path = rich
    carrying = _as_2_0(path, tmp_path / "carry.parquet", keep_new_columns=True)
    with pytest.raises(MaterialPackFormatError, match=r"format 2\.0\.0.*unknown \[.*'scale'"):
        MaterialPack.load(carrying)
    lacking = forge(
        path,
        tmp_path / "lack.parquet",
        table=lambda t: t.drop_columns(["scale", "simulated"]),
        rehash=False,
    )
    with pytest.raises(
        MaterialPackFormatError, match=r"format 2\.2\.0.*missing \['scale', 'simulated'\]"
    ):
        MaterialPack.load(lacking)


def test_a_2_0_pack_with_step_ratio_029_and_100_finite_values_has_29_bin_means(
    tmp_path: Path,
) -> None:
    """Item 8 (a surviving mutant): 0.29 x 100 is 28.999999999999996 in floating point; the upgrade
    rounds to the nearest integer, 29 bin means and 71 point values; truncation would give 28."""
    grid = SpectralGrid(np.arange(400.0, 500.0, 1.0))
    assert grid.size == 100
    source = direct_pack(3, grid).save(tmp_path / "src.parquet")

    def edit(parts: Any) -> None:
        ratios = parts.spectra.column("step_ratio").to_pylist()
        ratios[0] = 0.29
        parts.spectra = with_column(parts.spectra, "step_ratio", pa.array(ratios, pa.float64()))

    old = MaterialPack.load(_as_2_0(source, tmp_path / "old.parquet", edit=edit))
    first = old.records[0]
    assert 0.29 * 100 < 29.0  # the point of the test: truncation would give 28
    assert (first.bin_mean_count, first.point_value_count) == (29, 71)
    assert (old.records[1].bin_mean_count, old.records[1].point_value_count) == (100, 0)


@pytest.mark.parametrize("offset", [1e-3, 1e-6, -1e-3])
def test_a_step_ratio_that_is_not_the_bin_mean_share_of_the_counts_is_refused(
    rich: tuple[MaterialPack, Path], tmp_path: Path, offset: float
) -> None:
    """Item 8 (a surviving mutant): ``step_ratio`` must equal the bin-mean share bin_mean_count /
    finite values, to rounding of a division (1e-9): a ratio off by 1e-3 or 1e-6, even with the
    hash recomputed, is refused; the unchanged file loads."""
    _, path = rich

    def edit(table: pa.Table) -> pa.Table:
        ratios = table.column("step_ratio").to_pylist()
        ratios[0] = (
            min(max(ratios[0] + offset, 0.0), 1.0)
            if ratios[0] in (0.0, 1.0)
            else ratios[0] + offset
        )
        if ratios[0] == table.column("step_ratio").to_pylist()[0]:
            ratios[0] = ratios[0] - abs(offset) if ratios[0] > 0.5 else ratios[0] + abs(offset)
        return with_column(table, "step_ratio", pa.array(ratios, pa.float64()))

    forged = forge(path, tmp_path / "ratio.parquet", table=edit, rehash=True)
    with pytest.raises(MaterialPackFormatError, match="step_ratio"):
        MaterialPack.load(forged)
    same = forge(path, tmp_path / "same.parquet", table=lambda t: t, rehash=True)
    MaterialPack.load(same)


@pytest.mark.parametrize("section", ["sources", "exclusions"])
def test_a_section_between_the_limit_and_the_limit_plus_4096_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str
) -> None:
    """Item 8 (a surviving mutant): ``max_section_bytes`` is exact. The metadata check allows 4096
    bytes of page overhead, then the section is measured: a section one byte over the limit is
    refused (it passes the metadata check, so it is read and measured), exactly at the limit it
    loads, and one 5,000 bytes over is refused from the footer before any page is read."""
    pack = direct_pack(5, GRID, n_excluded=300 if section == "exclusions" else 0)
    path = pack.save(tmp_path / "s.parquet")
    size = len(pack._sections[section])
    assert MaterialPack.load(path, limits=PackLimits(max_section_bytes=size)) == pack
    with pytest.raises(PackLimitError, match="max_section_bytes") as caught:
        MaterialPack.load(path, limits=PackLimits(max_section_bytes=size - 1))
    assert (caught.value.value, caught.value.bound) == (size, size - 1)
    if section == "sources":
        return  # 257 bytes: too small for a 5,000-byte margin
    import pyarrow.parquet as pq

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a page was read before the section limit was checked")

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", forbidden)
    with pytest.raises(PackLimitError, match="max_section_bytes"):
        MaterialPack.load(path, limits=PackLimits(max_section_bytes=size - 5_000))


def test_licence_policies_that_differ_only_in_a_pinned_reference_are_unequal() -> None:
    """Item 8 (a surviving mutant): equality of two policies compares the pinned definitions of
    their ``allowed_refs``, not just the names; unequal policies are not interchangeable, and equal
    ones hash alike."""
    pin_a = LicenceRefPin("Lab licence", None, "a" * 64, "b" * 64, "v0.3.0")
    pin_b = LicenceRefPin("Lab licence", None, "a" * 64, "c" * 64, "v0.3.0")
    one = LicencePolicy("lab", allowed_refs={"LicenseRef-lab": pin_a})
    two = LicencePolicy("lab", allowed_refs={"LicenseRef-lab": pin_b})
    same = LicencePolicy("lab", allowed_refs={"LicenseRef-lab": pin_a})
    assert one != two
    assert one == same
    assert hash(one) == hash(same)
    assert LicencePolicy("lab") != one
