"""WP-1.3 AC3: licence policies decide which per-spectrum licences a pack admits."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from synthetic import make_footer, make_row, write_collection

from orss.errors import CollectionFormatError, InvalidSelectionError
from orss.materials._spdx import LicenceSyntaxError
from orss.materials.collection import open_collection
from orss.materials.licence import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    LicenceOutcome,
    LicencePolicy,
)

USGS = "LicenseRef-USGS-PublicDomain"
USGS_NAME = "U.S. Government work, public domain"
DEFINED = {USGS: USGS_NAME}


def decide(licence: str, refs: dict[str, str] | None = None, policy: LicencePolicy | None = None):
    return (policy or COMMERCIAL_REDISTRIBUTABLE).decide(licence, refs or {})


# ------------------------------------------------------------------ default policy: admitted


@pytest.mark.parametrize("licence", sorted(COMMERCIAL_REDISTRIBUTABLE.allowed))
def test_default_admits_each_permissive_identifier(licence: str) -> None:
    """WP-1.3 AC3: every identifier in the default allowlist is admitted, with itself as basis."""
    decision = decide(licence)
    assert decision.admitted
    assert decision.outcome is LicenceOutcome.ADMITTED
    assert decision.basis == (licence,)


def test_default_allowlist_contains_no_restricted_identifier() -> None:
    """WP-1.3 AC3: no allowlisted identifier names a non-commercial, share-alike or
    no-derivatives licence (checked by the SPDX id's own markers)."""
    for licence in COMMERCIAL_REDISTRIBUTABLE.allowed:
        assert "-NC" not in licence
        assert "-SA" not in licence
        assert "-ND" not in licence
        assert not licence.startswith(("GPL", "LGPL", "AGPL", "ODbL", "MPL", "EPL"))


@pytest.mark.parametrize("ref", sorted(COMMERCIAL_REDISTRIBUTABLE.allowed_refs))
def test_default_admits_pinned_refs_with_reviewed_definition(ref: str) -> None:
    """WP-1.3 AC3: a pinned LicenseRef- is admitted when the file defines it with the reviewed
    name."""
    name = COMMERCIAL_REDISTRIBUTABLE.allowed_refs[ref]
    decision = decide(ref, {ref: name})
    assert decision.admitted
    assert decision.basis == (ref,)


# ------------------------------------------------------------------ default policy: excluded


@pytest.mark.parametrize(
    "licence",
    [
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-ND-4.0",
        "ODbL-1.0",
        "GPL-3.0-only",
        "LGPL-2.1-or-later",
        "AGPL-3.0-only",
        "MPL-2.0",
        "Unlicense-ish-1.0",
    ],
)
def test_default_excludes_restricted_and_unrecognised_identifiers(licence: str) -> None:
    """WP-1.3 AC3: non-commercial, share-alike, copyleft and unrecognised ids are excluded,
    and the decision says which licence and which policy."""
    decision = decide(licence)
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.NOT_ALLOWED
    assert decision.basis == ()
    assert licence in decision.detail
    assert COMMERCIAL_REDISTRIBUTABLE.name in decision.detail


def test_default_noassertion_is_excluded_with_reason() -> None:
    """WP-1.3 AC3: NOASSERTION is excluded by the default policy and the decision records why."""
    decision = decide("NOASSERTION")
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.NOASSERTION
    assert decision.outcome.value == "licence_noassertion"
    assert "NOASSERTION" in decision.detail


@pytest.mark.parametrize("licence", ["mit", "Mit", "cc-by-4.0", "CC-BY-4.0+", "Apache-2.0+"])
def test_default_matching_is_exact_and_case_sensitive(licence: str) -> None:
    """WP-1.3 AC3: allowlist lookup is by exact text: other case, or 'or later', is not admitted."""
    assert not decide(licence).admitted


def test_default_does_not_admit_a_with_exception_it_did_not_review() -> None:
    """WP-1.3 AC3: 'Apache-2.0 WITH LLVM-exception' is not 'Apache-2.0' to the default policy."""
    decision = decide("Apache-2.0 WITH LLVM-exception")
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.NOT_ALLOWED


def test_default_excludes_unpinned_licence_ref() -> None:
    """WP-1.3 AC3: a LicenseRef- the policy has not reviewed is excluded, even if the file
    defines it."""
    decision = decide("LicenseRef-EcoSIS-CC-NC", {"LicenseRef-EcoSIS-CC-NC": "Creative Commons NC"})
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.NOT_ALLOWED


def test_default_excludes_pinned_ref_whose_definition_differs() -> None:
    """WP-1.3 AC3: LicenseRef- ids are file-local, so a pinned id with another definition is
    excluded."""
    decision = decide(USGS, {USGS: "Research use only, no redistribution"})
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.REF_MISMATCH
    assert "Research use only" in decision.detail


def test_default_excludes_pinned_ref_with_no_definition() -> None:
    """WP-1.3 AC3: a pinned LicenseRef- that the file does not define is excluded, not admitted."""
    decision = decide(USGS, {})
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.REF_MISMATCH


def test_default_ref_with_exception_is_not_admitted() -> None:
    """WP-1.3 AC3: 'LicenseRef-X WITH E' is not covered by the pin on 'LicenseRef-X'."""
    decision = decide(f"{USGS} WITH Some-exception", DEFINED)
    assert not decision.admitted


# ------------------------------------------------------------------ expressions


def test_and_needs_every_operand_admitted() -> None:
    """WP-1.3 AC3: 'A AND B' is admitted only if both are; the basis lists both."""
    both = decide("MIT AND CC-BY-4.0")
    assert both.admitted
    assert both.basis == ("MIT", "CC-BY-4.0")
    for text in ("MIT AND CC-BY-NC-4.0", "CC-BY-NC-4.0 AND MIT", "CC-BY-NC-4.0 AND GPL-3.0-only"):
        assert not decide(text).admitted


def test_and_reports_the_first_failing_operand() -> None:
    """WP-1.3 AC3: the exclusion reason of an AND is the first operand that fails."""
    decision = decide("MIT AND CC-BY-NC-4.0 AND GPL-3.0-only")
    assert not decision.admitted
    assert "CC-BY-NC-4.0" in decision.detail


def test_or_needs_one_operand_admitted() -> None:
    """WP-1.3 AC3: 'A OR B' is admitted if either is (the licensee may choose); basis is the
    admitted one."""
    first = decide("MIT OR CC-BY-NC-4.0")
    second = decide("CC-BY-NC-4.0 OR MIT")
    assert first.admitted
    assert second.admitted
    assert first.basis == ("MIT",)
    assert second.basis == ("MIT",)
    assert not decide("CC-BY-NC-4.0 OR GPL-3.0-only").admitted


def test_or_records_first_admitted_operand_as_basis() -> None:
    """WP-1.3 AC3: with several admitted operands the first one is the basis."""
    assert decide("CC-BY-4.0 OR MIT").basis == ("CC-BY-4.0",)


def test_precedence_and_before_or() -> None:
    """WP-1.3 AC3: 'MIT OR GPL AND NC' is MIT OR (GPL AND NC): admitted; 'NC AND MIT OR GPL' is
    (NC AND MIT) OR GPL: excluded. Reading OR and AND the other way round would flip both."""
    assert decide("MIT OR GPL-3.0-only AND CC-BY-NC-4.0").admitted
    assert not decide("CC-BY-NC-4.0 AND MIT OR GPL-3.0-only").admitted
    assert decide("GPL-3.0-only OR MIT AND CC-BY-4.0").basis == ("MIT", "CC-BY-4.0")


def test_nested_parentheses() -> None:
    """WP-1.3 AC3: parentheses group: '(NC OR MIT) AND (GPL OR CC0)' admitted via MIT and CC0;
    '(NC OR GPL) AND MIT' excluded."""
    ok = decide("(CC-BY-NC-4.0 OR MIT) AND (GPL-3.0-only OR (CC0-1.0 AND Apache-2.0))")
    assert ok.admitted
    assert ok.basis == ("MIT", "CC0-1.0", "Apache-2.0")
    assert not decide("(CC-BY-NC-4.0 OR GPL-3.0-only) AND MIT").admitted
    assert not decide("((((CC-BY-NC-4.0))))").admitted
    assert decide("((((MIT))))").admitted


def test_licence_refs_inside_expressions() -> None:
    """WP-1.3 AC3: pinned refs combine with ids in AND/OR using the file's definitions."""
    assert decide(f"{USGS} AND MIT", DEFINED).admitted
    assert decide(f"{USGS} AND MIT", DEFINED).basis == (USGS, "MIT")
    assert not decide(f"{USGS} AND MIT", {USGS: "other"}).admitted
    assert decide(f"{USGS} OR CC-BY-NC-4.0", {USGS: "other"}).admitted is False
    assert decide(f"CC-BY-NC-4.0 OR {USGS}", DEFINED).basis == (USGS,)


def test_decide_refuses_invalid_syntax() -> None:
    """WP-1.3 AC3: an empty string and garbage are LicenceSyntaxError, not a silent exclusion."""
    for text in ("", "garbage here", "MIT and CC0-1.0", " MIT"):
        with pytest.raises(LicenceSyntaxError):
            decide(text)


def test_exclusion_detail_names_the_whole_expression() -> None:
    """WP-1.3 AC3: for a compound licence the detail quotes the whole field."""
    decision = decide("CC-BY-NC-4.0 OR GPL-3.0-only")
    assert "CC-BY-NC-4.0 OR GPL-3.0-only" in decision.detail


# ------------------------------------------------------------------ any_stated policy


@pytest.mark.parametrize(
    "licence",
    [
        "CC-BY-NC-4.0",
        "CC-BY-SA-4.0",
        "GPL-3.0-only",
        "Totally-Unknown-9",
        "MIT AND CC-BY-NC-4.0",
        "LicenseRef-Anything",
        "Apache-2.0 WITH LLVM-exception",
    ],
)
def test_any_stated_admits_every_stated_licence(licence: str) -> None:
    """WP-1.3 AC3: the permissive policy admits any stated licence, recording it as the basis."""
    decision = decide(licence, {"LicenseRef-Anything": "whatever"}, ANY_STATED)
    assert decision.admitted
    assert decision.basis == (licence,)


def test_any_stated_still_excludes_noassertion() -> None:
    """WP-1.3 AC3: NOASSERTION is never admitted, even by the permissive policy."""
    decision = decide("NOASSERTION", policy=ANY_STATED)
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.NOASSERTION


def test_any_stated_still_rejects_invalid_syntax() -> None:
    """WP-1.3 AC3: invalid syntax is an error under every policy."""
    with pytest.raises(LicenceSyntaxError):
        decide("not valid", policy=ANY_STATED)


# ------------------------------------------------------------------ custom policy


def test_custom_policy_admits_exactly_its_list() -> None:
    """WP-1.3 AC3: a custom policy admits what it lists and nothing from the default list."""
    policy = LicencePolicy(name="nc_ok", allowed=frozenset({"CC-BY-NC-4.0", "ODbL-1.0"}))
    assert decide("CC-BY-NC-4.0", policy=policy).admitted
    assert decide("ODbL-1.0", policy=policy).admitted
    assert not decide("MIT", policy=policy).admitted
    assert not decide("CC-BY-4.0", policy=policy).admitted
    assert decide("MIT OR ODbL-1.0", policy=policy).basis == ("ODbL-1.0",)
    assert not decide("MIT AND ODbL-1.0", policy=policy).admitted


def test_custom_policy_with_exception_and_or_later_keys() -> None:
    """WP-1.3 AC3: allowed keys may carry '+' and WITH; they match by exact text only."""
    policy = LicencePolicy(
        name="exact", allowed=frozenset({"Apache-2.0 WITH LLVM-exception", "GPL-2.0+"})
    )
    assert decide("Apache-2.0 WITH LLVM-exception", policy=policy).admitted
    assert decide("GPL-2.0+", policy=policy).admitted
    assert not decide("Apache-2.0", policy=policy).admitted
    assert not decide("GPL-2.0", policy=policy).admitted
    assert not decide("Apache-2.0 WITH Other-exception", policy=policy).admitted


def test_custom_policy_pins_refs_by_definition_name() -> None:
    """WP-1.3 AC3: a custom policy admits a LicenseRef- only with the definition name it
    reviewed."""
    policy = LicencePolicy(name="mine", allowed_refs={"LicenseRef-Lab": "Lab terms v2"})
    assert decide("LicenseRef-Lab", {"LicenseRef-Lab": "Lab terms v2"}, policy).admitted
    assert not decide("LicenseRef-Lab", {"LicenseRef-Lab": "Lab terms v3"}, policy).admitted
    assert not decide("LicenseRef-Lab", {}, policy).admitted
    assert not decide("LicenseRef-Other", {"LicenseRef-Other": "Lab terms v2"}, policy).admitted


def test_custom_policy_cannot_admit_noassertion() -> None:
    """WP-1.3 AC3: NOASSERTION is excluded by every policy; it cannot be put in an allowlist."""
    with pytest.raises(InvalidSelectionError):
        LicencePolicy(name="bad", allowed=frozenset({"NOASSERTION"}))
    assert decide("NOASSERTION", policy=LicencePolicy(name="empty")).outcome is (
        LicenceOutcome.NOASSERTION
    )


def test_empty_policy_admits_nothing() -> None:
    """WP-1.3 AC3: a policy with no allowlist and admit_any_stated False admits nothing."""
    policy = LicencePolicy(name="none")
    assert not decide("CC0-1.0", policy=policy).admitted


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "Upper"},
        {"name": "has space"},
        {"name": "-lead"},
        {"name": "x" * 65},
        {"name": "ok", "allowed": frozenset({"MIT AND Apache-2.0"})},
        {"name": "ok", "allowed": frozenset({"MIT OR Apache-2.0"})},
        {"name": "ok", "allowed": frozenset({"LicenseRef-X"})},
        {"name": "ok", "allowed": frozenset({"not valid"})},
        {"name": "ok", "allowed": frozenset({""})},
        {"name": "ok", "allowed": "MIT"},
        {"name": "ok", "allowed": frozenset({1})},
        {"name": "ok", "allowed_refs": {"NotARef": "n"}},
        {"name": "ok", "allowed_refs": {"LicenseRef-X": ""}},
        {"name": "ok", "allowed_refs": {"LicenseRef-X": "  "}},
        {"name": "ok", "allowed_refs": {"LicenseRef-X": 3}},
        {"name": "ok", "allowed_refs": ["LicenseRef-X"]},
        {"name": "ok", "admit_any_stated": "yes"},
        {"name": "ok", "description": 3},
    ],
)
def test_invalid_policies_are_refused(kwargs: dict[str, Any]) -> None:
    """WP-1.3 AC3: malformed policies raise InvalidSelectionError."""
    with pytest.raises(InvalidSelectionError):
        LicencePolicy(**kwargs)


def test_policy_allowed_refs_is_read_only_and_policy_is_frozen() -> None:
    """WP-1.3 AC3: a policy cannot be changed after construction."""
    policy = LicencePolicy(name="p", allowed_refs={"LicenseRef-X": "x"})
    with pytest.raises(TypeError):
        policy.allowed_refs["LicenseRef-Y"] = "y"  # type: ignore[index]
    with pytest.raises(AttributeError):
        policy.name = "q"  # type: ignore[misc]


def test_policy_dict_round_trip_and_equality() -> None:
    """WP-1.3 AC3: to_dict/from_dict round-trips, sorted, and equal policies compare and hash
    equal."""
    for policy in (COMMERCIAL_REDISTRIBUTABLE, ANY_STATED):
        data = policy.to_dict()
        assert data["allowed"] == sorted(data["allowed"])
        restored = LicencePolicy.from_dict(data)
        assert restored == policy
        assert hash(restored) == hash(policy)
        assert restored.to_dict() == data
    assert COMMERCIAL_REDISTRIBUTABLE != ANY_STATED
    assert COMMERCIAL_REDISTRIBUTABLE != "x"


def test_named_policies_are_what_the_docs_say() -> None:
    """WP-1.3 AC3: names and flags of the two named policies."""
    assert COMMERCIAL_REDISTRIBUTABLE.name == "commercial_redistributable"
    assert not COMMERCIAL_REDISTRIBUTABLE.admit_any_stated
    assert ANY_STATED.name == "any_stated"
    assert ANY_STATED.admit_any_stated
    assert not ANY_STATED.allowed


# ------------------------------------------------------------------ with the reader


def test_reader_refuses_row_with_undefined_licence_ref(tmp_path: Path) -> None:
    """WP-1.3 AC3: a LicenseRef- not defined in the footer is a conformance error (F11), so a
    policy never sees one."""
    path = write_collection(tmp_path / "a.parquet", [make_row(0, license="LicenseRef-Nowhere")])
    with pytest.raises(CollectionFormatError) as info:
        list(open_collection(path).rows())
    assert info.value.rule == "F11"


def test_reader_and_policy_together_on_footer_definitions(tmp_path: Path) -> None:
    """WP-1.3 AC3: refs defined in the footer reach the policy as ref_names; the same id with a
    different footer definition is excluded."""
    rows = [make_row(0, license=USGS)]
    good = write_collection(
        tmp_path / "good.parquet",
        rows,
        footer=make_footer(license_refs={USGS: {"name": USGS_NAME}}),
    )
    bad = write_collection(
        tmp_path / "bad.parquet",
        rows,
        footer=make_footer(license_refs={USGS: {"name": "Something else"}}),
    )
    for path, expected in ((good, True), (bad, False)):
        collection = open_collection(path)
        (row,) = collection.rows()
        decision = COMMERCIAL_REDISTRIBUTABLE.decide(row.license, collection.licence_ref_names)
        assert decision.admitted is expected
