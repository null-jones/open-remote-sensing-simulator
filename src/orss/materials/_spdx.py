"""A strict parser for the licence fields of OpenSpecLib files (rule F11).

A licence field is ``NOASSERTION`` on its own, or an SPDX licence expression
(SPDX specification 2.3, annex D)::

    simple    = license-id ["+"] | "LicenseRef-" idstring
    compound  = simple ["WITH" exception-id] | compound "AND" compound
              | compound "OR" compound | "(" compound ")"

with ``WITH`` binding tighter than ``AND``, and ``AND`` tighter than ``OR``. OpenSpecLib adds:
operators are upper case; words are separated by single spaces or parentheses; no leading or
trailing whitespace; no ``DocumentRef-``. Identifiers are not checked against the SPDX
licence list (the format does not require it); the licence policy decides what they mean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "NOASSERTION",
    "LicenceAnd",
    "LicenceExpression",
    "LicenceLeaf",
    "LicenceOr",
    "LicenceSyntaxError",
    "licence_refs",
    "parse_licence",
]

NOASSERTION = "NOASSERTION"
_OPERATORS = frozenset({"AND", "OR", "WITH"})
_IDSTRING = re.compile(r"[A-Za-z0-9.\-]+\+?")
_LICENSE_REF = re.compile(r"LicenseRef-[A-Za-z0-9.\-]+")


class LicenceSyntaxError(ValueError):
    """A licence field is not ``NOASSERTION`` or a well-formed SPDX expression (F11)."""


@dataclass(frozen=True, slots=True)
class LicenceLeaf:
    """One licence: an SPDX id (optionally ``+``, "or later"), or a ``LicenseRef-``, with an
    optional ``WITH`` exception. ``key`` is its exact text, used for allowlist lookups."""

    identifier: str
    or_later: bool = False
    exception: str | None = None

    @property
    def is_licence_ref(self) -> bool:
        """True for a ``LicenseRef-`` identifier, whose meaning is defined in the file."""
        return self.identifier.startswith("LicenseRef-")

    @property
    def key(self) -> str:
        """The leaf as written: ``"GPL-2.0+"``, ``"Apache-2.0 WITH LLVM-exception"``."""
        text = self.identifier + ("+" if self.or_later else "")
        return f"{text} WITH {self.exception}" if self.exception else text


@dataclass(frozen=True, slots=True)
class LicenceAnd:
    """All operands apply at once."""

    operands: tuple[LicenceExpression, ...]


@dataclass(frozen=True, slots=True)
class LicenceOr:
    """The licensee may choose any one operand."""

    operands: tuple[LicenceExpression, ...]


LicenceExpression = LicenceLeaf | LicenceAnd | LicenceOr


def _words(text: str) -> list[str]:
    if not text:
        raise LicenceSyntaxError("the licence field is empty")
    if text != text.strip(" \t\r\n\v\f"):
        raise LicenceSyntaxError(f"{text!r} has leading or trailing whitespace")
    words: list[str] = []
    i = 0
    previous_space = False
    while i < len(text):
        char = text[i]
        if char == " ":
            if previous_space:
                raise LicenceSyntaxError(f"{text!r}: tokens must be separated by single spaces")
            previous_space = True
            i += 1
            continue
        previous_space = False
        if char in "()":
            words.append(char)
            i += 1
            continue
        match = _IDSTRING.match(text, i)
        if match is None:
            raise LicenceSyntaxError(
                f"{text!r}: unexpected character {char!r} at position {i}; identifiers use "
                "letters, digits, '.', '-' and an optional trailing '+'"
            )
        words.append(match.group(0))
        i = match.end()
        if i < len(text) and text[i] not in " ()":
            raise LicenceSyntaxError(f"{text!r}: unexpected character {text[i]!r} at {i}")
    return words


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.words = _words(text)
        self.pos = 0

    def _peek(self) -> str | None:
        return self.words[self.pos] if self.pos < len(self.words) else None

    def _take(self) -> str:
        word = self._peek()
        if word is None:
            raise LicenceSyntaxError(f"{self.text!r}: the expression ends too early")
        self.pos += 1
        return word

    def parse(self) -> LicenceExpression:
        result = self._or()
        if self._peek() is not None:
            raise LicenceSyntaxError(
                f"{self.text!r}: unexpected {self._peek()!r}; operators are AND, OR and WITH, "
                "in upper case"
            )
        return result

    def _or(self) -> LicenceExpression:
        operands = [self._and()]
        while self._peek() == "OR":
            self._take()
            operands.append(self._and())
        return operands[0] if len(operands) == 1 else LicenceOr(tuple(operands))

    def _and(self) -> LicenceExpression:
        operands = [self._primary()]
        while self._peek() == "AND":
            self._take()
            operands.append(self._primary())
        return operands[0] if len(operands) == 1 else LicenceAnd(tuple(operands))

    def _primary(self) -> LicenceExpression:
        word = self._take()
        if word == "(":
            inner = self._or()
            if self._take() != ")":
                raise LicenceSyntaxError(f"{self.text!r}: missing ')'")
            return inner
        leaf = self._leaf(word)
        if self._peek() == "WITH":
            self._take()
            exception = self._take()
            if (
                exception in _OPERATORS
                or exception in "()"
                or exception.endswith("+")
                or exception.startswith(("LicenseRef-", "DocumentRef-"))
                or exception == NOASSERTION
            ):
                raise LicenceSyntaxError(
                    f"{self.text!r}: WITH must be followed by a licence exception id, "
                    f"got {exception!r}"
                )
            leaf = LicenceLeaf(leaf.identifier, leaf.or_later, exception)
        return leaf

    def _leaf(self, word: str) -> LicenceLeaf:
        if word in _OPERATORS or word in "()":
            raise LicenceSyntaxError(f"{self.text!r}: expected a licence id, got {word!r}")
        if word == NOASSERTION:
            raise LicenceSyntaxError(
                f"{self.text!r}: NOASSERTION is only allowed on its own, not in an expression"
            )
        if word.startswith("DocumentRef-"):
            raise LicenceSyntaxError(f"{self.text!r}: DocumentRef- references are not allowed")
        if word.startswith("LicenseRef-"):
            if _LICENSE_REF.fullmatch(word) is None:
                raise LicenceSyntaxError(
                    f"{self.text!r}: {word!r} is not a valid LicenseRef- identifier "
                    "(no '+' is allowed after a LicenseRef-)"
                )
            return LicenceLeaf(word)
        or_later = word.endswith("+")
        return LicenceLeaf(word[:-1] if or_later else word, or_later)


def parse_licence(text: str) -> LicenceExpression | None:
    """Parse a licence field; return None for ``NOASSERTION``.

    Raises:
        LicenceSyntaxError: if ``text`` breaks rule F11's syntax.
    """
    if text == NOASSERTION:
        return None
    return _Parser(text).parse()


def licence_refs(expression: LicenceExpression | None) -> frozenset[str]:
    """Every ``LicenseRef-`` identifier used in ``expression``."""
    if expression is None:
        return frozenset()
    if isinstance(expression, LicenceLeaf):
        return frozenset({expression.identifier}) if expression.is_licence_ref else frozenset()
    found: set[str] = set()
    for operand in expression.operands:
        found |= licence_refs(operand)
    return frozenset(found)
