"""WP-1.3 AC3: the strict SPDX licence-expression parser (rule F11 syntax)."""

from __future__ import annotations

import pytest

from orss.materials._spdx import (
    MAX_NESTING,
    LicenceAnd,
    LicenceLeaf,
    LicenceOr,
    LicenceSyntaxError,
    licence_refs,
    parse_licence,
)


def leaf(identifier: str, *, or_later: bool = False, exception: str | None = None) -> LicenceLeaf:
    return LicenceLeaf(identifier, or_later, exception)


def test_noassertion_alone_parses_to_none() -> None:
    """WP-1.3 AC3: NOASSERTION on its own is valid and means 'no licence stated' (None)."""
    assert parse_licence("NOASSERTION") is None


def test_simple_identifier() -> None:
    """WP-1.3 AC3: a plain SPDX id is one leaf."""
    assert parse_licence("CC-BY-4.0") == leaf("CC-BY-4.0")


def test_or_later_suffix() -> None:
    """WP-1.3 AC3: a trailing '+' sets or_later and is not part of the identifier."""
    parsed = parse_licence("GPL-2.0+")
    assert parsed == leaf("GPL-2.0", or_later=True)
    assert isinstance(parsed, LicenceLeaf)
    assert parsed.key == "GPL-2.0+"


def test_with_exception() -> None:
    """WP-1.3 AC3: 'X WITH Y' is one leaf carrying the exception; key reproduces the text."""
    parsed = parse_licence("Apache-2.0 WITH LLVM-exception")
    assert parsed == leaf("Apache-2.0", exception="LLVM-exception")
    assert isinstance(parsed, LicenceLeaf)
    assert parsed.key == "Apache-2.0 WITH LLVM-exception"


def test_or_later_with_exception() -> None:
    """WP-1.3 AC3: '+' and WITH combine: 'GPL-2.0+ WITH Classpath-exception-2.0'."""
    parsed = parse_licence("GPL-2.0+ WITH Classpath-exception-2.0")
    assert parsed == leaf("GPL-2.0", or_later=True, exception="Classpath-exception-2.0")


def test_licence_ref_leaf() -> None:
    """WP-1.3 AC3: a LicenseRef- identifier is a leaf flagged as a reference."""
    parsed = parse_licence("LicenseRef-USGS-PublicDomain")
    assert isinstance(parsed, LicenceLeaf)
    assert parsed.is_licence_ref
    assert not leaf("MIT").is_licence_ref


def test_and_expression() -> None:
    """WP-1.3 AC3: A AND B is a LicenceAnd with both operands in order."""
    assert parse_licence("MIT AND Apache-2.0") == LicenceAnd((leaf("MIT"), leaf("Apache-2.0")))


def test_or_expression() -> None:
    """WP-1.3 AC3: A OR B is a LicenceOr with both operands in order."""
    assert parse_licence("MIT OR Apache-2.0") == LicenceOr((leaf("MIT"), leaf("Apache-2.0")))


def test_chains_are_flat() -> None:
    """WP-1.3 AC3: A AND B AND C is one three-operand node."""
    assert parse_licence("A-1 AND B-1 AND C-1") == LicenceAnd(
        (leaf("A-1"), leaf("B-1"), leaf("C-1"))
    )
    assert parse_licence("A-1 OR B-1 OR C-1") == LicenceOr((leaf("A-1"), leaf("B-1"), leaf("C-1")))


def test_and_binds_tighter_than_or() -> None:
    """WP-1.3 AC3: 'A OR B AND C' is A OR (B AND C), per SPDX 2.3 annex D."""
    expected = LicenceOr((leaf("A-1"), LicenceAnd((leaf("B-1"), leaf("C-1")))))
    assert parse_licence("A-1 OR B-1 AND C-1") == expected


def test_and_binds_tighter_than_or_on_the_left() -> None:
    """WP-1.3 AC3: 'A AND B OR C' is (A AND B) OR C, not A AND (B OR C)."""
    expected = LicenceOr((LicenceAnd((leaf("A-1"), leaf("B-1"))), leaf("C-1")))
    assert parse_licence("A-1 AND B-1 OR C-1") == expected


def test_with_binds_tighter_than_and() -> None:
    """WP-1.3 AC3: 'A AND B WITH E' attaches E to B only."""
    expected = LicenceAnd((leaf("A-1"), leaf("B-1", exception="E-1")))
    assert parse_licence("A-1 AND B-1 WITH E-1") == expected


def test_parentheses_override_precedence() -> None:
    """WP-1.3 AC3: '(A OR B) AND C' groups the OR first."""
    expected = LicenceAnd((LicenceOr((leaf("A-1"), leaf("B-1"))), leaf("C-1")))
    assert parse_licence("(A-1 OR B-1) AND C-1") == expected


def test_nested_parentheses() -> None:
    """WP-1.3 AC3: nested groups parse, and redundant parentheses vanish."""
    parsed = parse_licence("((A-1 OR B-1) AND (C-1 OR (D-1 AND E-1)))")
    expected = LicenceAnd(
        (
            LicenceOr((leaf("A-1"), leaf("B-1"))),
            LicenceOr((leaf("C-1"), LicenceAnd((leaf("D-1"), leaf("E-1"))))),
        )
    )
    assert parsed == expected
    assert parse_licence("((MIT))") == leaf("MIT")


def test_with_inside_parentheses() -> None:
    """WP-1.3 AC3: 'WITH' works inside a group."""
    expected = LicenceOr((leaf("A-1", exception="E-1"), leaf("B-1")))
    assert parse_licence("(A-1 WITH E-1) OR B-1") == expected


@pytest.mark.parametrize("operator", ["AND", "OR", "WITH"])
def test_operators_are_case_sensitive(operator: str) -> None:
    """WP-1.3 AC3: lower- and mixed-case operators are rejected (F11)."""
    for variant in (operator.lower(), operator.capitalize()):
        if variant == operator:
            continue
        with pytest.raises(LicenceSyntaxError):
            parse_licence(f"MIT {variant} Apache-2.0")


def test_lowercase_operator_is_not_read_as_an_identifier() -> None:
    """WP-1.3 AC3: 'MIT and Apache-2.0' fails, rather than reading 'and' as a licence."""
    with pytest.raises(LicenceSyntaxError):
        parse_licence("MIT and Apache-2.0")


@pytest.mark.parametrize(
    "text",
    [
        "noassertion",
        "Noassertion",
        "NoAssertion",
        "MIT OR noassertion",
        "MIT WITH noassertion",
        "licenseref-foo",
        "LICENSEREF-foo",
        "Licenseref-foo",
        "MIT OR licenseref-foo",
        "DOCUMENTREF-x",
    ],
)
def test_special_values_are_case_exact(text: str) -> None:
    """WP-1.3d finding 4: NOASSERTION and the LicenseRef-/DocumentRef- prefixes are
    case-exact (SPDX 2.3; spec rule F11; conformance fixtures f11_lowercase_noassertion and
    f11_lowercase_licenseref), so a case variant is a syntax error, not an ordinary id."""
    with pytest.raises(LicenceSyntaxError, match="case"):
        parse_licence(text)


def test_case_exact_special_values_still_parse() -> None:
    """WP-1.3d finding 4: the exact spellings keep working, and an id that merely starts with
    the letters of NOASSERTION is not caught by the case rule."""
    assert parse_licence("NOASSERTION") is None
    assert parse_licence("LicenseRef-foo") == leaf("LicenseRef-foo")
    assert parse_licence("MIT OR LicenseRef-foo") == LicenceOr(
        (leaf("MIT"), leaf("LicenseRef-foo"))
    )
    assert parse_licence("NoAssertionLicense-1.0") == leaf("NoAssertionLicense-1.0")


def test_nesting_limit_is_enforced_with_a_message_naming_it() -> None:
    """WP-1.3d finding 3: 400 nested parentheses used to raise RecursionError. The limit is
    MAX_NESTING (32): the boundary is exact, and the message names the nesting limit."""
    ok = "(" * MAX_NESTING + "MIT" + ")" * MAX_NESTING
    assert parse_licence(ok) == leaf("MIT")
    too_deep = "(" * (MAX_NESTING + 1) + "MIT" + ")" * (MAX_NESTING + 1)
    with pytest.raises(LicenceSyntaxError, match=r"nested more than 32 levels.*nesting limit"):
        parse_licence(too_deep)
    with pytest.raises(LicenceSyntaxError, match="nesting limit"):
        parse_licence("(" * 400 + "MIT" + ")" * 400)
    with pytest.raises(LicenceSyntaxError, match="nesting limit"):
        parse_licence("(" * 100_000)  # unbalanced and huge: refused at depth 33, not at the end


def test_sibling_groups_do_not_count_towards_nesting() -> None:
    """WP-1.3d finding 3: the depth is the nesting, not the number of groups, so a long
    flat chain of parenthesised operands is fine (a depth counter never decremented
    would refuse it)."""
    text = " AND ".join("(MIT)" for _ in range(3 * MAX_NESTING))
    assert isinstance(parse_licence(text), LicenceAnd)


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        " MIT",
        "MIT ",
        "\tMIT",
        "MIT\n",
        "MIT  AND  Apache-2.0",
        "MIT  AND Apache-2.0",
        "MIT\tAND Apache-2.0",
        "MIT\nAND Apache-2.0",
        "MIT AND",
        "AND MIT",
        "MIT OR",
        "OR MIT",
        "MIT AND AND Apache-2.0",
        "MIT AND OR Apache-2.0",
        "MIT Apache-2.0",
        "(MIT",
        "MIT)",
        "()",
        "(MIT AND)",
        "MIT WITH",
        "MIT WITH WITH X",
        "WITH X",
        "MIT WITH AND",
        "MIT WITH X WITH Y",
        "MIT WITH X+",
        "MIT WITH LicenseRef-X",
        "MIT WITH NOASSERTION",
        "MIT WITH (X)",
        "MIT+ +",
        "MIT++",
        "+MIT",
        "MIT_X",
        "MIT/X",
        "MIT,Apache-2.0",
        "MIT:X",
        "MÏT",
        "NOASSERTION AND MIT",
        "MIT OR NOASSERTION",
        "NOASSERTION WITH X",
        "DocumentRef-x:LicenseRef-y",
        "DocumentRef-x",
        "LicenseRef-X+",
        "LicenseRef-",
        "LicenseRef-bad_char",
        "garbage here",
        "a b c",
    ],
)
def test_invalid_expressions_are_rejected(text: str) -> None:
    """WP-1.3 AC3: syntactically invalid licence fields raise LicenceSyntaxError (F11)."""
    with pytest.raises(LicenceSyntaxError):
        parse_licence(text)


def test_syntax_error_is_a_value_error() -> None:
    """WP-1.3 AC3: LicenceSyntaxError is a ValueError for callers that catch broadly."""
    assert issubclass(LicenceSyntaxError, ValueError)


def test_adjacent_parentheses_without_space_are_allowed() -> None:
    """WP-1.3 AC3: F11 says tokens are separated by spaces or parentheses."""
    assert parse_licence("(MIT)AND(Apache-2.0)") == LicenceAnd((leaf("MIT"), leaf("Apache-2.0")))
    assert parse_licence("MIT AND(Apache-2.0)") == LicenceAnd((leaf("MIT"), leaf("Apache-2.0")))


@pytest.mark.parametrize(
    "identifier",
    ["MIT", "CC-BY-4.0", "GPL-2.0-only", "BSD-3-Clause", "Apache-2.0", "X11", "1.0", "a.b-c"],
)
def test_identifier_characters(identifier: str) -> None:
    """WP-1.3 AC3: letters, digits, '.' and '-' are identifier characters."""
    assert parse_licence(identifier) == leaf(identifier)


def test_licence_refs_collects_nested_references() -> None:
    """WP-1.3 AC3: licence_refs finds every LicenseRef- in a nested expression."""
    expression = parse_licence(
        "(LicenseRef-A OR MIT) AND (Apache-2.0 OR (LicenseRef-B AND LicenseRef-A))"
    )
    assert licence_refs(expression) == frozenset({"LicenseRef-A", "LicenseRef-B"})


def test_licence_refs_of_plain_and_none() -> None:
    """WP-1.3 AC3: no references in a plain id or NOASSERTION."""
    assert licence_refs(parse_licence("MIT")) == frozenset()
    assert licence_refs(parse_licence("NOASSERTION")) == frozenset()
    assert licence_refs(None) == frozenset()


def test_licence_ref_leaf_key_is_its_identifier() -> None:
    """WP-1.3 AC3: key of a LicenseRef- leaf is the identifier."""
    parsed = parse_licence("LicenseRef-Foo.bar-1")
    assert isinstance(parsed, LicenceLeaf)
    assert parsed.key == "LicenseRef-Foo.bar-1"


def test_licence_ref_may_carry_a_with_exception() -> None:
    """WP-1.3 AC3: SPDX 2.3 grammar allows WITH after any simple expression, LicenseRef-
    included."""
    parsed = parse_licence("LicenseRef-X WITH Some-exception")
    assert parsed == leaf("LicenseRef-X", exception="Some-exception")
