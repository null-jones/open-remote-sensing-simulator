"""The exclusion report: every spectrum left out of a pack, with a reason code."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

__all__ = ["Exclusion", "ExclusionReport", "ReasonCode"]

#: Longest detail sentence kept per exclusion (characters).
MAX_DETAIL = 400


class ReasonCode(StrEnum):
    """Why a spectrum is not in a pack. Checks run in this order; the first failure counts.

    ``insufficient_coverage`` covers a spectrum that does not reach ``min_measured_fraction``
    of the pack range or leaves a required range unmeasured; its detail gives the fraction.
    ``out_of_range`` now means that more than ``max_out_of_range_fraction`` of the samples are
    out of range (isolated bad samples are marked missing instead).
    """

    QUANTITY_NOT_SELECTED = "quantity_not_selected"
    GEOMETRY_NOT_ALLOWED = "geometry_not_allowed"
    SIMULATED_EXCLUDED = "simulated_excluded"
    CATEGORY_NOT_SELECTED = "category_not_selected"
    NAME_NOT_SELECTED = "name_not_selected"
    LICENCE_NOASSERTION = "licence_noassertion"
    LICENCE_NOT_ALLOWED = "licence_not_allowed"
    LICENCE_REF_DEFINITION_MISMATCH = "licence_ref_definition_mismatch"
    UNSUPPORTED_WAVELENGTH_UNIT = "unsupported_wavelength_unit"
    INSUFFICIENT_COVERAGE = "insufficient_coverage"
    SCALE_SUSPECT = "scale_suspect"
    CONSTANT_VALUES = "constant_values"
    OUT_OF_RANGE = "out_of_range"
    TOO_FEW_SAMPLES = "too_few_samples"
    GAP_TOO_WIDE = "gap_too_wide"  # no longer produced: wide gaps stay missing (WP-1.3e)
    AXIS_UNUSABLE = "axis_unusable"
    UNFILLED_GAP = "unfilled_gap"


@dataclass(frozen=True, slots=True)
class Exclusion:
    """One spectrum left out, and why.

    Attributes:
        spectrum_id: the OpenSpecLib ``id``.
        collection_id: the collection it came from.
        reason: the first check it failed.
        license: its licence field, so excluded licences can be audited.
        detail: a sentence with the numbers behind the decision.
    """

    spectrum_id: str
    collection_id: str
    reason: ReasonCode
    license: str
    detail: str

    def to_list(self) -> list[str]:
        """Compact JSON form: ``[id, collection, reason, license, detail]``."""
        return [self.spectrum_id, self.collection_id, str(self.reason), self.license, self.detail]

    @classmethod
    def from_list(cls, item: Sequence[str]) -> Exclusion:
        """Inverse of :meth:`to_list`."""
        spectrum_id, collection_id, reason, license_, detail = item
        return cls(spectrum_id, collection_id, ReasonCode(reason), license_, detail)


@dataclass(frozen=True)
class ExclusionReport:
    """Every excluded spectrum, sorted by id, with totals by reason.

    Attributes:
        entries: the exclusions, sorted by ``spectrum_id``.
    """

    entries: tuple[Exclusion, ...]

    @classmethod
    def from_entries(cls, entries: Iterable[Exclusion]) -> ExclusionReport:
        """Sort ``entries`` by spectrum id (then collection) and wrap them."""
        return cls(tuple(sorted(entries, key=lambda e: (e.spectrum_id, e.collection_id))))

    @property
    def totals(self) -> dict[str, int]:
        """Number of exclusions per reason code, sorted by code."""
        counts = Counter(str(entry.reason) for entry in self.entries)
        return dict(sorted(counts.items()))

    @property
    def excluded_licences(self) -> dict[str, int]:
        """Licence -> number of spectra excluded by the licence policy."""
        licence_reasons = {
            ReasonCode.LICENCE_NOASSERTION,
            ReasonCode.LICENCE_NOT_ALLOWED,
            ReasonCode.LICENCE_REF_DEFINITION_MISMATCH,
        }
        counts = Counter(e.license for e in self.entries if e.reason in licence_reasons)
        return dict(sorted(counts.items()))

    def by_reason(self, reason: ReasonCode | str) -> tuple[Exclusion, ...]:
        """The exclusions with this reason code."""
        code = ReasonCode(reason)
        return tuple(e for e in self.entries if e.reason is code)

    def __len__(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form stored in a pack's footer."""
        return {
            "totals": self.totals,
            "excluded_licences": self.excluded_licences,
            "entries": [entry.to_list() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExclusionReport:
        """Inverse of :meth:`to_dict` (totals are recomputed and must agree)."""
        report = cls(tuple(Exclusion.from_list(item) for item in data["entries"]))
        if report.totals != data["totals"] or report.excluded_licences != data["excluded_licences"]:
            raise ValueError("exclusion totals do not match the entries")
        return report


def truncate(detail: str) -> str:
    """Cap a detail sentence at :data:`MAX_DETAIL` characters."""
    return detail if len(detail) <= MAX_DETAIL else detail[: MAX_DETAIL - 1] + "…"
