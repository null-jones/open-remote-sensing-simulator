"""Attributions a pack must carry: the citations and notices that some licences require.

A licence in a pack's spectra can come with a condition that is not a property of one spectrum
but of every pack that holds it: a citation to print, or a notice that the data stay under their
licence. :func:`required_attributions` derives those from the pack's own records and sources, so
the pack records them in its footer (format 2.2.0, key ``attributions``) and ``load`` checks that
the footer says what the records require (a pack whose attribution was removed is refused).

The table of rules (:data:`ATTRIBUTION_RULES`) is data, keyed by the licence key that admitted a
spectrum (``license_basis`` of its record): it is independent of the licence policy, so a pack
built with ``ANY_STATED`` carries the same attributions as one built with the default.

* ``LicenseRef-ECOSTRESS-Terms``: the ECOSTRESS spectral library's terms of use ask for a
  citation. The pack records the library's own citation, as its OpenSpecLib footer gives it
  (Meerdink et al. 2019), and Baldridge et al. 2009 (the ASTER spectral library, which ECOSTRESS
  consolidates).
* ``MPL-2.0``: the Mozilla Public License 2.0 is a file-level copyleft licence. The spectra stay
  under it; the notice says so, gives the licence URL and where the source form is.

``docs/science/physics/materials.md`` section 3.1 explains the rules. This is not legal advice.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from orss.materials._spdx import (
    LicenceExpression,
    LicenceLeaf,
    LicenceSyntaxError,
    parse_licence,
)

__all__ = [
    "ATTRIBUTION_RULES",
    "BALDRIDGE_2009",
    "AttributionRule",
    "required_attributions",
]

#: Baldridge et al. (2009) describe the ASTER spectral library, which the ECOSTRESS library
#: contains. OpenSpecLib's footer names only Meerdink et al. (2019); this project adds the
#: earlier paper to that citation, not instead of it.
BALDRIDGE_2009: Final = (
    "Baldridge, A.M., Hook, S.J., Grove, C.I., Rivera, G., 2009. The ASTER spectral library "
    "version 2.0. Remote Sensing of Environment, 113, 711-715. "
    "https://doi.org/10.1016/j.rse.2008.11.007."
)


@dataclass(frozen=True, slots=True)
class AttributionRule:
    """What a licence requires a pack to carry.

    Attributes:
        licence: the licence key (``MPL-2.0``, ``LicenseRef-ECOSTRESS-Terms``) that triggers it.
        licence_url: where the licence or terms are published.
        extra_citations: citations required in addition to those of the collections' footers.
        notice: the notice, a template with ``{collections}`` (the collections whose spectra
            are in the pack) and ``{sources}`` (their source URLs).
    """

    licence: str
    licence_url: str
    extra_citations: tuple[str, ...]
    notice: str


ATTRIBUTION_RULES: Final[Mapping[str, AttributionRule]] = {
    "LicenseRef-ECOSTRESS-Terms": AttributionRule(
        licence="LicenseRef-ECOSTRESS-Terms",
        licence_url="https://speclib.jpl.nasa.gov",
        extra_citations=(BALDRIDGE_2009,),
        notice=(
            "Spectra of {collections} come from the ECOSTRESS Spectral Library (NASA Jet "
            "Propulsion Laboratory), which is free to use under the terms published at "
            "https://speclib.jpl.nasa.gov and asks for a citation. Cite every publication "
            "listed in 'citations' wherever these spectra, or results derived from them, are "
            "published or redistributed."
        ),
    ),
    "MPL-2.0": AttributionRule(
        licence="MPL-2.0",
        licence_url="https://www.mozilla.org/en-US/MPL/2.0/",
        extra_citations=(),
        notice=(
            "Spectra of {collections} remain under the Mozilla Public License 2.0 "
            "(https://www.mozilla.org/en-US/MPL/2.0/). MPL-2.0 is a file-level copyleft "
            "licence: this pack file contains those spectra, so a file that contains them must "
            "be distributed under MPL-2.0 with this notice kept, and recipients must be told "
            "where the source form is available ({sources}). Files distributed alongside it, "
            "such as other packs, are not affected. Cite the publications listed in "
            "'citations'."
        ),
    ),
}


def _leaf_keys(expression: LicenceExpression | None) -> set[str]:
    if expression is None:
        return set()
    if isinstance(expression, LicenceLeaf):
        return {expression.identifier}  # 'MPL-2.0+' and 'MPL-2.0' both need the notice
    keys: set[str] = set()
    for operand in expression.operands:
        keys |= _leaf_keys(operand)
    return keys


def _basis_keys(basis: Sequence[str]) -> set[str]:
    keys: set[str] = set()
    for item in basis:
        try:
            keys |= _leaf_keys(parse_licence(item))
        except LicenceSyntaxError:
            keys.add(item)
    # SPDX identifiers are case-insensitive (``mpl-2.0`` under ANY_STATED needs the notice too).
    known = {key.casefold(): key for key in ATTRIBUTION_RULES}
    return {known.get(key.casefold(), key) for key in keys}


def required_attributions(
    rows: Iterable[tuple[str, Sequence[str]]], sources: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The attributions the spectra of a pack require, sorted by licence key.

    Args:
        rows: ``(collection_id, license_basis)`` of every spectrum in the pack.
        sources: the pack's ``sources`` section: each with ``collection_id`` and the
            collection's OpenSpecLib ``footer`` (``footer["collection"]["citation"]`` and
            ``["url"]``).

    Returns:
        One JSON-ready entry per rule that applies, with ``licence``, ``licence_url``,
        ``collections`` (sorted ids), ``spectra`` (the number of spectra admitted under the
        licence), ``citations`` (each collection's citation, then the rule's extra ones; no
        repeats), ``source_urls`` (the collections' URLs) and ``notice``. Empty if no rule
        applies.

    Raises:
        KeyError, TypeError: a source lacks the footer shape (the caller checks that first).
    """
    footers = {s["collection_id"]: s["footer"]["collection"] for s in sources}
    counts: dict[str, dict[str, int]] = {}
    for collection_id, basis in rows:
        for key in _basis_keys(basis):
            if key in ATTRIBUTION_RULES:
                per_collection = counts.setdefault(key, {})
                per_collection[collection_id] = per_collection.get(collection_id, 0) + 1
    result: list[dict[str, Any]] = []
    for key in sorted(counts):
        rule = ATTRIBUTION_RULES[key]
        collections = sorted(counts[key])
        citations: list[str] = []
        for collection_id in collections:
            citation = footers[collection_id]["citation"]
            if citation not in citations:
                citations.append(citation)
        citations += [c for c in rule.extra_citations if c not in citations]
        urls: list[str] = []
        for collection_id in collections:
            url = footers[collection_id].get("url")
            if isinstance(url, str) and url not in urls:
                urls.append(url)
        result.append(
            {
                "licence": key,
                "licence_url": rule.licence_url,
                "collections": collections,
                "spectra": sum(counts[key].values()),
                "citations": citations,
                "source_urls": urls,
                "notice": rule.notice.format(
                    collections=", ".join(collections), sources=", ".join(urls)
                ),
            }
        )
    return result
