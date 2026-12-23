"""Licence policies: which per-spectrum licences a material pack admits.

A policy is data, not code: a name, an allowlist of exact SPDX licence keys, and an
allowlist of ``LicenseRef-`` identifiers each pinned to the whole definition the policy's
author reviewed. ``LicenseRef-`` identifiers are local to the file that defines them (SPDX
2.3, annex D), so the same identifier could mean different terms in another file, or in the
next release of the same collection. A ``LicenseRef-`` is therefore admitted only when the
file's definition (``name``, ``text`` and ``url``) is byte for byte the reviewed one: the
policy stores the SHA-256 of the canonical definition (see :class:`LicenceRefPin`), so a file
that keeps the name but changes the terms in ``text`` is excluded.

Rules (``docs/science/physics/materials.md`` section 3 explains them and tabulates the default):

* ``NOASSERTION`` (no licence stated) is never admitted, by any policy.
* A single licence is admitted when its exact text (identifier, ``+`` and ``WITH``
  exception included, case-sensitive) is in ``allowed``, or it is a pinned ``LicenseRef-``.
* ``A AND B`` is admitted when every operand is; ``A OR B`` when at least one operand is
  (the licensee may choose), and the first admitted operand is recorded as the basis.
* ``admit_any_stated`` admits every expression except ``NOASSERTION``.

This module decides what the pack's own rules admit. It is not legal advice.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from orss.errors import InvalidSelectionError
from orss.materials._spdx import (
    LicenceAnd,
    LicenceExpression,
    LicenceLeaf,
    LicenceSyntaxError,
    parse_licence,
)

__all__ = [
    "ANY_STATED",
    "COMMERCIAL_REDISTRIBUTABLE",
    "LicenceDecision",
    "LicenceOutcome",
    "LicencePolicy",
    "LicenceRefPin",
    "definition_sha256",
]

_SHA256 = re.compile(r"[0-9a-f]{64}")


def _canonical_definition(definition: Mapping[str, Any]) -> bytes:
    """The bytes that :func:`definition_sha256` hashes.

    A JSON object with exactly the members ``name``, ``text`` and ``url`` (absent members are
    ``null``), keys sorted, no insignificant whitespace, non-ASCII characters written as
    UTF-8, not escaped. Strings are compared exactly: no case folding, no Unicode
    normalisation, no whitespace trimming.
    """
    canonical = {key: definition.get(key) for key in ("name", "text", "url")}
    return json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def definition_sha256(definition: Mapping[str, Any]) -> str:
    """SHA-256 (hex) of a ``license_refs`` definition in canonical form.

    Args:
        definition: the footer's definition object: ``name`` (str), optional ``text`` and
            ``url`` (str). A missing ``text`` or ``url`` hashes as JSON ``null``, which is
            different from an empty string.

    Returns:
        64 lower-case hexadecimal characters.
    """
    return hashlib.sha256(_canonical_definition(definition)).hexdigest()


def _text_sha256(text: object) -> str | None:
    return None if text is None else hashlib.sha256(str(text).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class LicenceRefPin:
    """A reviewed ``LicenseRef-`` definition, pinned.

    A file's definition matches the pin only if :func:`definition_sha256` of it equals
    ``definition_sha256``. ``name``, ``url`` and ``text_sha256`` are stored as well, so that
    a mismatch can say which part differs; they do not loosen the match.

    Attributes:
        name: the definition's ``name`` as reviewed (compared exactly, case included).
        url: its ``url`` as reviewed, or None if the definition has none.
        text_sha256: SHA-256 (hex) of its UTF-8 ``text``, or None if the definition has none.
            The text itself is not stored.
        definition_sha256: SHA-256 (hex) of the whole canonical definition.
        release: the OpenSpecLib release the definition was read from, e.g. ``"v0.3.0"``.
    """

    name: str
    url: str | None
    text_sha256: str | None
    definition_sha256: str
    release: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidSelectionError("a LicenceRefPin needs a non-empty definition name")
        if self.url is not None and not isinstance(self.url, str):
            raise InvalidSelectionError("a LicenceRefPin url must be a string or None")
        for what, value, optional in (
            ("text_sha256", self.text_sha256, True),
            ("definition_sha256", self.definition_sha256, False),
        ):
            if value is None and optional:
                continue
            if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                raise InvalidSelectionError(
                    f"LicenceRefPin {what} must be 64 lower-case hex characters, got {value!r}"
                )
        if not isinstance(self.release, str) or not self.release.strip():
            raise InvalidSelectionError(
                "a LicenceRefPin records the release it was read from, e.g. 'v0.3.0'"
            )

    @classmethod
    def from_definition(cls, definition: Mapping[str, Any], release: str) -> LicenceRefPin:
        """Pin a footer definition (``name``, optional ``text``, optional ``url``)."""
        return cls(
            name=definition["name"],
            url=definition.get("url"),
            text_sha256=_text_sha256(definition.get("text")),
            definition_sha256=definition_sha256(definition),
            release=release,
        )

    def differing_parts(self, definition: Mapping[str, Any]) -> tuple[str, ...]:
        """The parts of ``definition`` (``name``, ``url``, ``text``) that differ from the pin.

        Empty when the definition is the pinned one.
        """
        if definition_sha256(definition) == self.definition_sha256:
            return ()
        parts = []
        if definition.get("name") != self.name:
            parts.append("name")
        if definition.get("url") != self.url:
            parts.append("url")
        if _text_sha256(definition.get("text")) != self.text_sha256:
            parts.append("text")
        return tuple(parts) or ("definition",)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, as recorded in a pack."""
        return {
            "name": self.name,
            "url": self.url,
            "text_sha256": self.text_sha256,
            "definition_sha256": self.definition_sha256,
            "release": self.release,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LicenceRefPin:
        """Inverse of :meth:`to_dict`.

        Raises:
            InvalidSelectionError: ``data`` is not a mapping, lacks a key or has another one
                (the message names it and lists the valid keys).
        """
        _check_keys(data, ("name", "url", "text_sha256", "definition_sha256", "release"), "pin")
        return cls(
            name=data["name"],
            url=data["url"],
            text_sha256=data["text_sha256"],
            definition_sha256=data["definition_sha256"],
            release=data["release"],
        )


def _pin_at(key: object, pin: Any) -> LicenceRefPin:
    """``LicenceRefPin.from_dict(pin)``, with the field path ``allowed_refs[key]`` in the error."""
    try:
        return LicenceRefPin.from_dict(pin)
    except InvalidSelectionError as exc:
        raise InvalidSelectionError(f"licence policy: allowed_refs[{key!r}]: {exc}") from None


def _check_keys(data: object, keys: tuple[str, ...], what: str) -> None:
    """Refuse a non-mapping, a missing key and an unknown key, naming them."""
    if not isinstance(data, Mapping):
        raise InvalidSelectionError(
            f"{what} must be an object with the keys {list(keys)}, got {type(data).__name__}"
        )
    missing = [key for key in keys if key not in data]
    unknown = sorted(str(key) for key in data if key not in keys)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if unknown:
            parts.append(f"unknown {unknown}")
        raise InvalidSelectionError(f"{what}: {'; '.join(parts)}; valid keys are {list(keys)}")


def _definition_of(value: Any) -> Mapping[str, Any]:
    """The full definition behind a ``ref_names`` value.

    ``CollectionFile.licence_ref_names`` values are ``str`` (the name) carrying the whole
    definition in a ``definition`` attribute, so callers that pass that mapping on get the
    full check. A plain ``str`` is a name only: it has no text and no url, so it matches only
    a pin that has none either.
    """
    if isinstance(value, Mapping):
        return value
    definition = getattr(value, "definition", None)
    if isinstance(definition, Mapping):
        return definition
    return {"name": value}


_POLICY_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")


class LicenceOutcome(StrEnum):
    """Why a licence was admitted or not."""

    ADMITTED = "admitted"
    NOASSERTION = "licence_noassertion"
    NOT_ALLOWED = "licence_not_allowed"
    REF_MISMATCH = "licence_ref_definition_mismatch"


@dataclass(frozen=True, slots=True)
class LicenceDecision:
    """The policy's verdict on one licence field.

    Attributes:
        outcome: admitted, or the reason it was not.
        basis: for an admitted licence, the licence keys that admit it (one operand of an
            ``OR``, every operand of an ``AND``); empty otherwise.
        detail: a sentence for the exclusion report.
    """

    outcome: LicenceOutcome
    basis: tuple[str, ...] = ()
    detail: str = ""

    @property
    def admitted(self) -> bool:
        """True if the policy admits the licence."""
        return self.outcome is LicenceOutcome.ADMITTED


@dataclass(frozen=True, eq=False)
class LicencePolicy:
    """A named allowlist of licences.

    Args:
        name: short lower-case name recorded in the pack (``[a-z0-9][a-z0-9_.-]*``).
        allowed: exact licence keys admitted, e.g. ``"CC-BY-4.0"``,
            ``"Apache-2.0 WITH LLVM-exception"``. Case-sensitive. Must not contain
            ``LicenseRef-`` identifiers (use ``allowed_refs``) or ``NOASSERTION``.
        allowed_refs: ``LicenseRef-`` identifier -> the :class:`LicenceRefPin` its definition
            in the file's footer (``collection.license_refs``) must match, whole, to be
            admitted. A bare name is not accepted: it would trust the name alone.
        admit_any_stated: admit every licence except ``NOASSERTION``.
        description: one sentence recorded with the pack.

    Raises:
        InvalidSelectionError: on a malformed name or key.
    """

    name: str
    allowed: frozenset[str] = frozenset()
    allowed_refs: Mapping[str, LicenceRefPin] = field(default_factory=dict)
    admit_any_stated: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _POLICY_NAME.fullmatch(self.name) is None:
            raise InvalidSelectionError(
                f"licence policy name must match [a-z0-9][a-z0-9_.-]{{0,63}}, got {self.name!r}"
            )
        allowed = _string_set(self.allowed, "allowed")
        for key in sorted(allowed):
            try:
                parsed = parse_licence(key)
            except LicenceSyntaxError as exc:
                raise InvalidSelectionError(f"licence policy {self.name!r}: {exc}") from exc
            if not isinstance(parsed, LicenceLeaf) or parsed.is_licence_ref:
                raise InvalidSelectionError(
                    f"licence policy {self.name!r}: allowed entry {key!r} must be one SPDX "
                    "licence (no AND/OR, no NOASSERTION, LicenseRef- goes in allowed_refs)"
                )
        if not isinstance(self.allowed_refs, Mapping):
            raise InvalidSelectionError("allowed_refs must be a mapping of id -> LicenceRefPin")
        refs: dict[str, LicenceRefPin] = {}
        for key in sorted(self.allowed_refs):
            value = self.allowed_refs[key]
            if not isinstance(key, str) or re.fullmatch(r"LicenseRef-[A-Za-z0-9.\-]+", key) is None:
                raise InvalidSelectionError(
                    f"licence policy {self.name!r}: allowed_refs key {key!r} is not a "
                    "LicenseRef- identifier"
                )
            if not isinstance(value, LicenceRefPin):
                raise InvalidSelectionError(
                    f"licence policy {self.name!r}: allowed_refs[{key!r}] must be a "
                    "LicenceRefPin (the reviewed definition's name, url, text hash and "
                    "definition hash; build one with LicenceRefPin.from_definition(...)); "
                    f"a name alone would trust the definition's name and nothing else, "
                    f"got {value!r}"
                )
            refs[key] = value
        if not isinstance(self.admit_any_stated, bool):
            raise InvalidSelectionError("admit_any_stated must be a bool")
        if not isinstance(self.description, str):
            raise InvalidSelectionError("description must be a string")
        object.__setattr__(self, "allowed", allowed)
        object.__setattr__(self, "allowed_refs", MappingProxyType(refs))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LicencePolicy):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash((self.name, self.allowed, tuple(sorted(self.allowed_refs.items()))))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, with sorted lists, as recorded in a pack."""
        return {
            "name": self.name,
            "allowed": sorted(self.allowed),
            "allowed_refs": {key: pin.to_dict() for key, pin in sorted(self.allowed_refs.items())},
            "admit_any_stated": self.admit_any_stated,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LicencePolicy:
        """Inverse of :meth:`to_dict`.

        Raises:
            InvalidSelectionError: ``data`` is not a mapping, lacks a key or has another one
                (the message names it and lists the valid keys), or a value is invalid.
        """
        _check_keys(
            data,
            ("name", "allowed", "allowed_refs", "admit_any_stated", "description"),
            "licence policy",
        )
        if not isinstance(data["allowed_refs"], Mapping):
            raise InvalidSelectionError(
                f"licence policy: allowed_refs must be an object {{LicenseRef-name: pin}}, got "
                f"{type(data['allowed_refs']).__name__}"
            )
        return cls(
            name=data["name"],
            allowed=data["allowed"],
            allowed_refs={key: _pin_at(key, pin) for key, pin in data["allowed_refs"].items()},
            admit_any_stated=data["admit_any_stated"],
            description=data["description"],
        )

    def decide(self, licence: str, ref_names: Mapping[str, Any]) -> LicenceDecision:
        """Apply the policy to one licence field.

        Args:
            licence: the row's ``license`` value, already valid under rule F11.
            ref_names: the file's ``LicenseRef-`` identifier -> its definition. Use
                ``CollectionFile.licence_ref_definitions`` (identifier -> ``name``/``text``/
                ``url`` mapping), or ``licence_ref_names``, whose values are the names
                carrying the whole definition. A plain name string carries no text or url.

        Raises:
            LicenceSyntaxError: if ``licence`` is not valid (the reader checks this first).
        """
        expression = parse_licence(licence)
        if expression is None:
            return LicenceDecision(
                LicenceOutcome.NOASSERTION,
                detail="no licence is stated (NOASSERTION); all rights are reserved by default",
            )
        if self.admit_any_stated:
            return LicenceDecision(LicenceOutcome.ADMITTED, basis=(licence,))
        decision = self._decide(expression, ref_names)
        if decision.admitted:
            return decision
        return LicenceDecision(
            decision.outcome,
            detail=f"licence {licence!r} is not admitted by policy {self.name!r}: "
            + decision.detail,
        )

    def _decide(
        self, expression: LicenceExpression, ref_names: Mapping[str, Any]
    ) -> LicenceDecision:
        if isinstance(expression, LicenceLeaf):
            return self._leaf(expression, ref_names)
        decisions = [self._decide(op, ref_names) for op in expression.operands]
        if isinstance(expression, LicenceAnd):
            for decision in decisions:
                if not decision.admitted:
                    return decision
            basis = tuple(key for decision in decisions for key in decision.basis)
            return LicenceDecision(LicenceOutcome.ADMITTED, basis=basis)
        for decision in decisions:
            if decision.admitted:
                return decision
        return decisions[0]

    def _leaf(self, leaf: LicenceLeaf, ref_names: Mapping[str, Any]) -> LicenceDecision:
        key = leaf.key
        if leaf.is_licence_ref and leaf.exception is None:
            pin = self.allowed_refs.get(key)
            if pin is None:
                return LicenceDecision(
                    LicenceOutcome.NOT_ALLOWED, detail=f"{key} is not in the policy"
                )
            if key not in ref_names:
                return LicenceDecision(
                    LicenceOutcome.REF_MISMATCH,
                    detail=f"{key} is not defined in this file, but the policy admits it only "
                    f"with the definition reviewed in release {pin.release} "
                    f"(name {pin.name!r})",
                )
            actual = _definition_of(ref_names[key])
            differing = pin.differing_parts(actual)
            if differing:
                return LicenceDecision(
                    LicenceOutcome.REF_MISMATCH,
                    detail=f"{key} is defined in this file with name {actual.get('name')!r}, "
                    f"and its {', '.join(differing)} differ(s) from the definition the policy "
                    f"reviewed in release {pin.release} (reviewed name {pin.name!r}, "
                    f"definition SHA-256 {pin.definition_sha256[:12]}...); the policy admits "
                    "it only with the reviewed definition",
                )
            return LicenceDecision(LicenceOutcome.ADMITTED, basis=(key,))
        if key in self.allowed:
            return LicenceDecision(LicenceOutcome.ADMITTED, basis=(key,))
        return LicenceDecision(LicenceOutcome.NOT_ALLOWED, detail=f"{key} is not in the policy")


def _string_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise InvalidSelectionError(f"{name} must be a set of strings, got {values!r}")
    try:
        result = frozenset(values)
    except TypeError:
        raise InvalidSelectionError(f"{name} must contain only strings, got {values!r}") from None
    if not all(isinstance(v, str) for v in result):
        raise InvalidSelectionError(f"{name} must contain only strings")
    return result


#: The default: licences that permit commercial use and redistribution of adapted data
#: without share-alike, non-commercial or no-derivatives conditions. See
#: ``docs/science/physics/materials.md`` section 3 for the reasoning per identifier.
COMMERCIAL_REDISTRIBUTABLE = LicencePolicy(
    name="commercial_redistributable",
    allowed=frozenset(
        {
            "CC0-1.0",
            "PDDL-1.0",
            "CC-BY-1.0",
            "CC-BY-2.0",
            "CC-BY-2.5",
            "CC-BY-3.0",
            "CC-BY-4.0",
            "ODC-By-1.0",
            "CDLA-Permissive-1.0",
            "CDLA-Permissive-2.0",
            "MIT",
            "BSD-2-Clause",
            "BSD-3-Clause",
            "Apache-2.0",
            # SLUM (WP-1.3k, owner decision 2026-12-21): file-level copyleft; commercial use
            # and redistribution are allowed, the notice and licence travel with the data (see
            # ``orss.materials.attributions``, which every such pack records).
            "MPL-2.0",
        }
    ),
    allowed_refs={
        "LicenseRef-USGS-PublicDomain": LicenceRefPin(
            name="U.S. Government work, public domain",
            url="https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
            text_sha256="9536359328ff5359b44fb223bb7f3441252c3aeaa69c43d40f1f236cf683b377",
            definition_sha256="0026932b0f0d52858d3fd498d4285d3380c33836c72d17440689c034de4bddc8",
            release="v0.3.0",  # read from usgs_splib07.parquet
        ),
        "LicenseRef-NASA-EOSDIS-Open": LicenceRefPin(
            name="NASA EOSDIS data: openly shared, without restriction",
            url=(
                "https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/"
                "data-use-guidance"
            ),
            text_sha256="da5b14a9100664fc59ddf813f50feff225e063fb76822e65237ad7e9ef00d7ca",
            definition_sha256="eb41074fbd927695bbb915512c50a4c26bbebf7fe43da1830bdba4638ea75707",
            release="v0.3.0",  # read from ghisa.parquet
        ),
        "LicenseRef-EcoSIS-CC-BY": LicenceRefPin(
            name="Creative Commons Attribution (version not stated)",
            url=None,
            text_sha256="08c3a503e593e672229a589b6c846e67e01735f1d64d2ae3995cda25222114ac",
            definition_sha256="2ac1b034761b6fdfc4750d3e98b36cb078f9072bb77db99d624fc0642988c457",
            release="v0.3.0",  # read from ecosis.parquet
        ),
        # The ECOSTRESS library's own terms of use (WP-1.3k, owner decision 2026-12-21): free
        # use with citation; no standard licence is attached. The citation travels with every
        # pack that holds such spectra (``orss.materials.attributions``).
        "LicenseRef-ECOSTRESS-Terms": LicenceRefPin(
            name="ECOSTRESS Spectral Library terms of use (NASA JPL)",
            url="https://speclib.jpl.nasa.gov",
            text_sha256="67bd1ad72031354910f8b8ec0d376340dd81b107b4b217fafb8412dba147ba20",
            definition_sha256="1e6ece31d7cfa451a169b2810020a58171293c3b3a248c8febccf58b4a3746cf",
            release="v0.3.0",  # read from ecostress.parquet
        ),
    },
    description=(
        "Commercial use and redistribution of adapted data allowed; attribution at most; "
        "no share-alike, non-commercial or no-derivatives terms. Not legal advice."
    ),
)

#: Every stated licence (everything except NOASSERTION), including non-commercial and
#: share-alike terms. The licences still travel with every spectrum; the user is
#: responsible for complying with them.
ANY_STATED = LicencePolicy(
    name="any_stated",
    admit_any_stated=True,
    description=(
        "Any stated licence, including non-commercial and share-alike terms; only "
        "NOASSERTION is excluded. The user must comply with each spectrum's licence."
    ),
)
