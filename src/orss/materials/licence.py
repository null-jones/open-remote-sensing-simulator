"""Licence policies: which per-spectrum licences a material pack admits.

A policy is data, not code: a name, an allowlist of exact SPDX licence keys, and an
allowlist of ``LicenseRef-`` identifiers each pinned to the definition name the policy's
author reviewed. ``LicenseRef-`` identifiers are local to the file that defines them (SPDX
2.3, annex D), so the same identifier could mean different terms in another file; a
``LicenseRef-`` is admitted only when the file defines it with exactly the reviewed name.

Rules (``docs/physics/materials.md`` section 3 explains them and tabulates the default):

* ``NOASSERTION`` (no licence stated) is never admitted, by any policy.
* A single licence is admitted when its exact text (identifier, ``+`` and ``WITH``
  exception included, case-sensitive) is in ``allowed``, or it is a pinned ``LicenseRef-``.
* ``A AND B`` is admitted when every operand is; ``A OR B`` when at least one operand is
  (the licensee may choose), and the first admitted operand is recorded as the basis.
* ``admit_any_stated`` admits every expression except ``NOASSERTION``.

This module decides what the pack's own rules admit. It is not legal advice.
"""

from __future__ import annotations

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
]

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
        allowed_refs: ``LicenseRef-`` identifier -> the exact ``name`` its definition must
            have in the file's footer (``collection.license_refs``) to be admitted.
        admit_any_stated: admit every licence except ``NOASSERTION``.
        description: one sentence recorded with the pack.

    Raises:
        InvalidSelectionError: on a malformed name or key.
    """

    name: str
    allowed: frozenset[str] = frozenset()
    allowed_refs: Mapping[str, str] = field(default_factory=dict)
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
            raise InvalidSelectionError("allowed_refs must be a mapping of id -> name")
        refs: dict[str, str] = {}
        for key in sorted(self.allowed_refs):
            value = self.allowed_refs[key]
            if not isinstance(key, str) or re.fullmatch(r"LicenseRef-[A-Za-z0-9.\-]+", key) is None:
                raise InvalidSelectionError(
                    f"licence policy {self.name!r}: allowed_refs key {key!r} is not a "
                    "LicenseRef- identifier"
                )
            if not isinstance(value, str) or not value.strip():
                raise InvalidSelectionError(
                    f"licence policy {self.name!r}: allowed_refs[{key!r}] must be the "
                    "non-empty definition name the reference must carry"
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
        return hash((self.name, self.allowed, tuple(self.allowed_refs.items())))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, with sorted lists, as recorded in a pack."""
        return {
            "name": self.name,
            "allowed": sorted(self.allowed),
            "allowed_refs": dict(sorted(self.allowed_refs.items())),
            "admit_any_stated": self.admit_any_stated,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LicencePolicy:
        """Inverse of :meth:`to_dict`."""
        return cls(
            name=data["name"],
            allowed=frozenset(data["allowed"]),
            allowed_refs=dict(data["allowed_refs"]),
            admit_any_stated=data["admit_any_stated"],
            description=data["description"],
        )

    def decide(self, licence: str, ref_names: Mapping[str, str]) -> LicenceDecision:
        """Apply the policy to one licence field.

        Args:
            licence: the row's ``license`` value, already valid under rule F11.
            ref_names: the file's ``LicenseRef-`` identifier -> definition ``name``.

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
        self, expression: LicenceExpression, ref_names: Mapping[str, str]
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

    def _leaf(self, leaf: LicenceLeaf, ref_names: Mapping[str, str]) -> LicenceDecision:
        key = leaf.key
        if leaf.is_licence_ref and leaf.exception is None:
            expected = self.allowed_refs.get(key)
            if expected is None:
                return LicenceDecision(
                    LicenceOutcome.NOT_ALLOWED, detail=f"{key} is not in the policy"
                )
            actual = ref_names.get(key)
            if actual != expected:
                return LicenceDecision(
                    LicenceOutcome.REF_MISMATCH,
                    detail=f"{key} is defined in this file as {actual!r}, but the policy "
                    f"admits it only with the reviewed definition {expected!r}",
                )
            return LicenceDecision(LicenceOutcome.ADMITTED, basis=(key,))
        if key in self.allowed:
            return LicenceDecision(LicenceOutcome.ADMITTED, basis=(key,))
        return LicenceDecision(LicenceOutcome.NOT_ALLOWED, detail=f"{key} is not in the policy")


def _string_set(values: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise InvalidSelectionError(f"{name} must be a set of strings, got {values!r}")
    result = frozenset(values)
    if not all(isinstance(v, str) for v in result):
        raise InvalidSelectionError(f"{name} must contain only strings")
    return result


#: The default: licences that permit commercial use and redistribution of adapted data
#: without share-alike, non-commercial or no-derivatives conditions. See
#: ``docs/physics/materials.md`` section 3 for the reasoning per identifier.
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
        }
    ),
    allowed_refs={
        "LicenseRef-USGS-PublicDomain": "U.S. Government work, public domain",
        "LicenseRef-NASA-EOSDIS-Open": "NASA EOSDIS data: openly shared, without restriction",
        "LicenseRef-EcoSIS-CC-BY": "Creative Commons Attribution (version not stated)",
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
