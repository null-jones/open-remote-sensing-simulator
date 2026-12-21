"""WP-1.3 AC3: licence policies decide which per-spectrum licences a pack admits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from reviewed_refs import REVIEWED_DEFINITIONS, REVIEWED_RELEASE
from synthetic import make_footer, make_row, write_collection

from orss.errors import CollectionFormatError, InvalidSelectionError
from orss.materials._spdx import LicenceSyntaxError
from orss.materials.collection import open_collection
from orss.materials.licence import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    LicenceOutcome,
    LicencePolicy,
    LicenceRefPin,
    definition_sha256,
)

USGS = "LicenseRef-USGS-PublicDomain"
USGS_NAME = "U.S. Government work, public domain"
#: The reviewed definition, whole, as the v0.3.0 file has it.
DEFINED = {USGS: REVIEWED_DEFINITIONS[USGS]}


def decide(licence: str, refs: dict[str, Any] | None = None, policy: LicencePolicy | None = None):
    return (policy or COMMERCIAL_REDISTRIBUTABLE).decide(licence, refs or {})


def altered(ref: str = USGS, **changes: str | None) -> dict[str, Any]:
    """The reviewed definition of ``ref`` with some members replaced (None deletes one)."""
    definition: dict[str, Any] = dict(REVIEWED_DEFINITIONS[ref])
    for key, value in changes.items():
        if value is None:
            del definition[key]
        else:
            definition[key] = value
    return definition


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
        assert not licence.startswith(("GPL", "LGPL", "AGPL", "ODbL", "EPL"))
        # WP-1.3k: the owner admitted MPL-2.0 (file-level copyleft, commercial use allowed) for
        # SLUM and nothing else of the MPL family.
        assert not licence.startswith("MPL") or licence == "MPL-2.0"


@pytest.mark.parametrize("ref", sorted(COMMERCIAL_REDISTRIBUTABLE.allowed_refs))
def test_default_admits_pinned_refs_with_reviewed_definition(ref: str) -> None:
    """WP-1.3 AC3: a pinned LicenseRef- is admitted when the file defines it with the reviewed
    definition (name, text and url, whole)."""
    decision = decide(ref, {ref: REVIEWED_DEFINITIONS[ref]})
    assert decision.admitted
    assert decision.basis == (ref,)


@pytest.mark.parametrize("ref", sorted(COMMERCIAL_REDISTRIBUTABLE.allowed_refs))
def test_pins_record_their_release_and_match_the_reviewed_definitions(ref: str) -> None:
    """WP-1.3d finding 1: each pin of the default policy carries the release it was read from
    and hashes (name, text, url; canonical JSON, SHA-256) to the v0.3.0 definition in
    ``reviewed_refs`` (a copy of the release's footer text; ``test_pins_equal_the_release``
    checks that copy against the real files when they are available)."""
    pin = COMMERCIAL_REDISTRIBUTABLE.allowed_refs[ref]
    definition = REVIEWED_DEFINITIONS[ref]
    assert pin.release == REVIEWED_RELEASE == "v0.3.0"
    assert pin == LicenceRefPin.from_definition(definition, "v0.3.0")
    assert pin.definition_sha256 == definition_sha256(definition)
    assert len(pin.definition_sha256) == 64


def test_canonical_definition_hash_is_stable_and_exact() -> None:
    """WP-1.3d finding 1: the canonical form is JSON with sorted keys and no whitespace, the
    absent members as null, UTF-8 not escaped. Oracle: the digest computed independently here
    with hashlib on the literal bytes."""
    import hashlib

    literal = b'{"name":"N","text":"T \xc3\xa9","url":null}'
    expected = hashlib.sha256(literal).hexdigest()
    assert definition_sha256({"name": "N", "text": "T é"}) == expected
    assert definition_sha256({"text": "T é", "url": None, "name": "N"}) == expected
    # absent is not the same as empty
    assert definition_sha256({"name": "N", "text": "T é", "url": ""}) != expected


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
        "MPL-1.1",  # only MPL-2.0 is admitted (WP-1.3k); other members of the family are not
        "MPL-2.0+",  # the exact text is compared: "or later" is a different key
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
    decision = decide(USGS, {USGS: {"name": "Research use only, no redistribution"}})
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.REF_MISMATCH
    assert "Research use only" in decision.detail


def test_same_name_but_changed_text_is_excluded() -> None:
    """WP-1.3d finding 1 (the blocker): a definition that keeps the reviewed name but whose
    text says non-commercial is excluded with the definition-mismatch reason, and the message
    says the text differs and the name does not."""
    hostile = altered(text="Non-commercial use only. No redistribution.")
    assert hostile["name"] == USGS_NAME
    decision = decide(USGS, {USGS: hostile})
    assert not decision.admitted
    assert decision.outcome is LicenceOutcome.REF_MISMATCH
    assert "its text differ" in decision.detail
    assert "name" not in decision.detail.split("its ")[1].split(" differ")[0]


def test_same_name_and_text_but_changed_url_is_excluded() -> None:
    """WP-1.3d finding 1: the url is pinned too, and only the url is named as differing."""
    decision = decide(USGS, {USGS: altered(url="https://example.org/terms")})
    assert decision.outcome is LicenceOutcome.REF_MISMATCH
    assert "its url differ" in decision.detail


def test_added_or_removed_url_and_text_are_excluded() -> None:
    """WP-1.3d finding 1: a missing url or text, and an added url where the review had none
    (EcoSIS), are differences. Absent and empty are different."""
    assert decide(USGS, {USGS: altered(url=None)}).outcome is LicenceOutcome.REF_MISMATCH
    assert decide(USGS, {USGS: altered(text=None)}).outcome is LicenceOutcome.REF_MISMATCH
    assert decide(USGS, {USGS: altered(text="")}).outcome is LicenceOutcome.REF_MISMATCH
    ecosis = "LicenseRef-EcoSIS-CC-BY"
    assert "url" not in REVIEWED_DEFINITIONS[ecosis]
    with_url = decide(ecosis, {ecosis: altered(ecosis, url="https://example.org")})
    assert with_url.outcome is LicenceOutcome.REF_MISMATCH
    assert "url" in with_url.detail


def test_changed_name_with_same_text_names_only_the_name() -> None:
    """WP-1.3d finding 1: the message names the part that differs."""
    decision = decide(USGS, {USGS: altered(name="Something else")})
    assert decision.outcome is LicenceOutcome.REF_MISMATCH
    assert "its name differ" in decision.detail


def test_all_three_parts_changed_are_all_named() -> None:
    """WP-1.3d finding 1: when several parts differ the message lists them."""
    decision = decide(USGS, {USGS: {"name": "x", "text": "y", "url": "z"}})
    assert "name, url, text differ" in decision.detail


@pytest.mark.parametrize(
    "name",
    [
        USGS_NAME.upper(),
        USGS_NAME.lower(),
        USGS_NAME.swapcase(),
        "u.S. Government work, public domain",
    ],
)
def test_ref_name_comparison_is_case_exact(name: str) -> None:
    """WP-1.3d finding 1: a case variant of the reviewed name is a different definition."""
    decision = decide(USGS, {USGS: altered(name=name)})
    assert decision.outcome is LicenceOutcome.REF_MISMATCH
    assert "name" in decision.detail


@pytest.mark.parametrize(
    "change",
    [{"text": " "}, {"name": USGS_NAME + " "}, {"name": USGS_NAME + "\u200b"}],
)
def test_whitespace_and_invisible_changes_are_differences(change: dict[str, str]) -> None:
    """WP-1.3d finding 1: no trimming and no Unicode normalisation: a trailing space or a
    zero-width space makes a different definition."""
    definition = altered(**change)
    assert decide(USGS, {USGS: definition}).outcome is LicenceOutcome.REF_MISMATCH


def test_text_only_pin_check_is_not_satisfied_by_equal_text_alone() -> None:
    """WP-1.3d finding 1: text equal, name and url both wrong, is still excluded (a check on
    the text alone would admit it)."""
    definition = altered(name="Other", url="https://example.org")
    assert definition["text"] == REVIEWED_DEFINITIONS[USGS]["text"]
    assert decide(USGS, {USGS: definition}).outcome is LicenceOutcome.REF_MISMATCH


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


@pytest.mark.parametrize(
    ("expression", "basis"),
    [
        ("CC-BY-NC-4.0 OR MIT", ("MIT",)),
        ("GPL-3.0-only OR ODbL-1.0 OR Apache-2.0", ("Apache-2.0",)),
        ("(CC-BY-NC-4.0 AND MIT) OR (CC0-1.0 AND BSD-2-Clause)", ("CC0-1.0", "BSD-2-Clause")),
        ("MIT AND (CC-BY-SA-4.0 OR CC-BY-4.0)", ("MIT", "CC-BY-4.0")),
        ("(GPL-3.0-only OR (ODbL-1.0 OR CC0-1.0)) AND MIT", ("CC0-1.0", "MIT")),
    ],
)
def test_or_basis_holds_only_the_operands_that_admitted_it(
    expression: str, basis: tuple[str, ...]
) -> None:
    """WP-1.3d finding 9 (found by mutation): the basis returned through the policy is the
    admitting operands, never the whole expression and never an operand that was refused. The
    basis is what a pack records as the spectrum's licence, so naming a refused operand there
    would misstate the terms the spectrum was admitted under."""
    decision = decide(expression)
    assert decision.admitted
    assert decision.basis == basis
    assert expression not in decision.basis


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
    assert not decide(f"{USGS} AND MIT", {USGS: {"name": "other"}}).admitted
    assert decide(f"{USGS} OR CC-BY-NC-4.0", {USGS: {"name": "other"}}).admitted is False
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


LAB = {"name": "Lab terms v2", "text": "Use freely.", "url": "https://example.org/lab"}


def test_custom_policy_pins_refs_by_whole_definition() -> None:
    """WP-1.3 AC3 / WP-1.3d finding 1: a custom policy admits a LicenseRef- only with the
    whole definition it reviewed."""
    pin = LicenceRefPin.from_definition(LAB, "lab-2026")
    policy = LicencePolicy(name="mine", allowed_refs={"LicenseRef-Lab": pin})
    assert decide("LicenseRef-Lab", {"LicenseRef-Lab": LAB}, policy).admitted
    assert not decide(
        "LicenseRef-Lab", {"LicenseRef-Lab": {**LAB, "name": "Lab terms v3"}}, policy
    ).admitted
    assert not decide(
        "LicenseRef-Lab", {"LicenseRef-Lab": {**LAB, "text": "Non-commercial."}}, policy
    ).admitted
    assert not decide("LicenseRef-Lab", {}, policy).admitted
    assert not decide("LicenseRef-Other", {"LicenseRef-Other": LAB}, policy).admitted
    assert "lab-2026" in decide("LicenseRef-Lab", {}, policy).detail


def test_a_bare_name_is_not_a_pin() -> None:
    """WP-1.3d finding 1: allowed_refs no longer accepts id -> name; that is the trust-the-name
    form of the blocker, and the error says what to pass instead."""
    with pytest.raises(InvalidSelectionError, match="LicenceRefPin"):
        LicencePolicy(name="mine", allowed_refs={"LicenseRef-Lab": "Lab terms v2"})  # type: ignore[dict-item]


def test_pin_serialisation_round_trips_and_is_validated() -> None:
    """WP-1.3d finding 1: a pack records the pins; to_dict/from_dict round-trips them, and a
    malformed pin is refused."""
    pin = LicenceRefPin.from_definition(LAB, "lab-2026")
    assert LicenceRefPin.from_dict(pin.to_dict()) == pin
    assert set(pin.to_dict()) == {"name", "url", "text_sha256", "definition_sha256", "release"}
    good = pin.to_dict()
    for bad in (
        {**good, "definition_sha256": "ABC"},
        {**good, "definition_sha256": "0" * 63},
        {**good, "text_sha256": "x"},
        {**good, "release": ""},
        {**good, "name": " "},
        {**good, "url": 3},
    ):
        with pytest.raises(InvalidSelectionError):
            LicenceRefPin.from_dict(bad)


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
        {"name": "ok", "allowed_refs": {"LicenseRef-X": "a name"}},
        {"name": "ok", "allowed_refs": {"LicenseRef-X": {"name": "a name"}}},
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
    pin = LicenceRefPin.from_definition({"name": "x"}, "r")
    policy = LicencePolicy(name="p", allowed_refs={"LicenseRef-X": pin})
    with pytest.raises(TypeError):
        policy.allowed_refs["LicenseRef-Y"] = pin  # type: ignore[index]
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
        footer=make_footer(license_refs={USGS: dict(REVIEWED_DEFINITIONS[USGS])}),
    )
    bad = write_collection(
        tmp_path / "bad.parquet",
        rows,
        footer=make_footer(license_refs={USGS: altered(name="Something else")}),
    )
    same_name_other_text = write_collection(
        tmp_path / "text.parquet",
        rows,
        footer=make_footer(license_refs={USGS: altered(text="Non-commercial use only.")}),
    )
    for path, expected in ((good, True), (bad, False), (same_name_other_text, False)):
        collection = open_collection(path)
        (row,) = collection.rows()
        decision = COMMERCIAL_REDISTRIBUTABLE.decide(row.license, collection.licence_ref_names)
        assert decision.admitted is expected
