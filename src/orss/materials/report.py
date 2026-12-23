"""The exclusion report: every spectrum left out of a pack, with a reason code."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from orss.errors import MaterialPackFormatError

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
    GAP_TOO_WIDE = "gap_too_wide"  # legacy: nothing produces it; read from old packs (WP-1.3e)
    AXIS_UNUSABLE = "axis_unusable"
    UNFILLED_GAP = "unfilled_gap"

    @property
    def description(self) -> str:
        """One sentence saying what the reason means, for a person or a language model."""
        return _DESCRIPTIONS[self]

    @property
    def is_legacy(self) -> bool:
        """True for a reason that no code produces any more but that old packs may contain
        (:attr:`GAP_TOO_WIDE`: wide gaps are kept as missing values since WP-1.3e)."""
        return self is ReasonCode.GAP_TOO_WIDE


_DESCRIPTIONS = {
    ReasonCode.QUANTITY_NOT_SELECTED: "the spectrum measures a quantity the selection did not "
    "ask for (the pack holds reflectance)",
    ReasonCode.GEOMETRY_NOT_ALLOWED: "its measurement geometry is not in the selection's "
    "allowed geometries",
    ReasonCode.SIMULATED_EXCLUDED: "it is a simulated spectrum and the selection excludes "
    "simulated ones",
    ReasonCode.CATEGORY_NOT_SELECTED: "its material category is not in the selection",
    ReasonCode.NAME_NOT_SELECTED: "its material name is not in the selection, or its id is "
    "not in the list of a subset",
    ReasonCode.LICENCE_NOASSERTION: "its licence is not stated (NOASSERTION), so it cannot be "
    "redistributed",
    ReasonCode.LICENCE_NOT_ALLOWED: "its licence is not allowed by the pack's licence policy",
    ReasonCode.LICENCE_REF_DEFINITION_MISMATCH: "its licence reference is defined differently "
    "in the file than in the pinned list, so it is not trusted",
    ReasonCode.UNSUPPORTED_WAVELENGTH_UNIT: "its wavelength unit is not nm or um and is not "
    "converted",
    ReasonCode.INSUFFICIENT_COVERAGE: "it does not measure enough of the pack range, or leaves "
    "a required range unmeasured",
    ReasonCode.SCALE_SUSPECT: "its values look like percent or scaled integers, not fractions",
    ReasonCode.CONSTANT_VALUES: "every value is the same, which is a placeholder, not a "
    "measurement",
    ReasonCode.OUT_OF_RANGE: "too many values lie outside 0 to 1 beyond the clip tolerance",
    ReasonCode.TOO_FEW_SAMPLES: "it has too few valid samples to interpolate",
    ReasonCode.GAP_TOO_WIDE: "legacy: an old pack left it out for a gap too wide to fill; "
    "such gaps now stay as missing values",
    ReasonCode.AXIS_UNUSABLE: "its wavelength axis is not usable (not strictly increasing or "
    "not finite)",
    ReasonCode.UNFILLED_GAP: "it has missing values and a render-ready pack allows none",
}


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
        """Inverse of :meth:`to_list`.

        Raises:
            MaterialPackFormatError: ``item`` is not a list of five strings
                ``[id, collection, reason, license, detail]`` or its reason is not a
                :class:`ReasonCode` value.
        """
        if (
            isinstance(item, str | bytes | Mapping)
            or not isinstance(item, Sequence)
            or len(item) != 5
            or not all(isinstance(part, str) for part in item)
        ):
            raise MaterialPackFormatError(
                "an exclusion entry must be a list of five strings "
                f"[spectrum_id, collection_id, reason, license, detail], got {item!r}"
            )
        spectrum_id, collection_id, reason, license_, detail = item
        try:
            code = ReasonCode(reason)
        except ValueError:
            raise MaterialPackFormatError(
                f"exclusion reason {reason!r} is not one of {[str(c) for c in ReasonCode]}"
            ) from None
        return cls(spectrum_id, collection_id, code, license_, detail)


@dataclass(frozen=True)
class ExclusionReport:
    """Every excluded spectrum, sorted by id, with totals by reason.

    Attributes:
        entries: the exclusions, sorted by ``spectrum_id``.
        not_examined: rows of the sources that are neither in the pack nor in ``entries``
            because the pack was built from a list of ids that does not name them. Why they
            would have been kept or left out was not looked at.
    """

    entries: tuple[Exclusion, ...]
    not_examined: int = 0

    @classmethod
    def from_entries(cls, entries: Iterable[Exclusion], not_examined: int = 0) -> ExclusionReport:
        """Sort ``entries`` by spectrum id (then collection) and wrap them."""
        ordered = sorted(entries, key=lambda e: (e.spectrum_id, e.collection_id))
        return cls(tuple(ordered), not_examined)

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
        """JSON-ready form stored in a pack's footer. ``not_examined`` is there only when it
        is not 0, so that a report of a build that examined everything is as it always was."""
        data: dict[str, Any] = {
            "totals": self.totals,
            "excluded_licences": self.excluded_licences,
            "entries": [entry.to_list() for entry in self.entries],
        }
        if self.not_examined:
            data["not_examined"] = self.not_examined
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExclusionReport:
        """Inverse of :meth:`to_dict` (totals are recomputed and must agree).

        Raises:
            MaterialPackFormatError: ``data`` is not a mapping with exactly the keys ``totals``,
                ``excluded_licences`` and ``entries`` (and, if not 0, ``not_examined``), an
                entry is invalid, or the totals do not match the entries.
        """
        keys = ("totals", "excluded_licences", "entries")
        if not isinstance(data, Mapping):
            raise MaterialPackFormatError(
                f"the exclusion report must be an object with the keys {list(keys)}, got "
                f"{type(data).__name__}"
            )
        missing = [key for key in keys if key not in data]
        unknown = sorted(str(key) for key in data if key not in (*keys, "not_examined"))
        if missing or unknown:
            raise MaterialPackFormatError(
                f"exclusion report: missing {missing}, unknown {unknown}; valid keys are "
                f"{list(keys)}"
            )
        entries = data["entries"]
        if isinstance(entries, str | bytes | Mapping) or not isinstance(entries, Sequence):
            raise MaterialPackFormatError(
                f"exclusion report entries must be a list, got {type(entries).__name__}"
            )
        not_examined = data.get("not_examined", 0)
        if type(not_examined) is not int or not_examined < 0:
            raise MaterialPackFormatError(
                f"exclusion report: not_examined must be a whole number from 0, got "
                f"{not_examined!r}"
            )
        report = cls(tuple(Exclusion.from_list(item) for item in entries), not_examined)
        if report.totals != data["totals"] or report.excluded_licences != data["excluded_licences"]:
            raise MaterialPackFormatError("exclusion totals do not match the entries")
        return report


def truncate(detail: str) -> str:
    """Cap a detail sentence at :data:`MAX_DETAIL` characters."""
    return detail if len(detail) <= MAX_DETAIL else detail[: MAX_DETAIL - 1] + "…"
