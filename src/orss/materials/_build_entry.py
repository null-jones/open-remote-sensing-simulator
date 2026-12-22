"""``orss.materials.build_pack``: the entry point that takes either the dataclass arguments or a
:class:`~orss.materials.BuildRequest` (WP-1.3j item 7).

The processing itself is :func:`orss.materials.build.build_pack` (unchanged); this wrapper only
turns a request, given as a model, a mapping or a JSON string, into its arguments.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from orss.errors import InvalidBuildRequestError
from orss.materials._progress import ProgressCallback
from orss.materials.build import build_pack as _build_pack
from orss.materials.licence import COMMERCIAL_REDISTRIBUTABLE, LicencePolicy
from orss.materials.request import BuildRequest, parse_build_request
from orss.materials.selection import ClassRule, ProcessingOptions, Selection

if TYPE_CHECKING:
    from orss.core import SpectralGrid
    from orss.materials.pack import MaterialPack

__all__ = ["build_pack"]


def build_pack(
    paths: Sequence[str | os.PathLike[str]],
    grid: SpectralGrid,
    *,
    selection: Selection | None = None,
    policy: LicencePolicy | None = None,
    processing: ProcessingOptions | None = None,
    class_rules: Sequence[ClassRule] = (),
    created: str | None = None,
    request: BuildRequest | dict[str, object] | str | bytes | None = None,
    progress: ProgressCallback | None = None,
    spectrum_ids: Iterable[str] | None = None,
    examine_all: bool = False,
) -> MaterialPack:
    """Build a material pack from OpenSpecLib Format v1 collection files.

    The processing is described on :func:`orss.materials.build.build_pack`. The options come
    either as the dataclasses (``selection``, ``policy``, ``processing``, ``class_rules``,
    ``created``: Python callers) or as ``request`` (services: a :class:`BuildRequest`, a mapping
    or a JSON string; its ``created`` is used unless the ``created`` argument is given), not
    both.

    Raises:
        InvalidBuildRequestError: ``request`` is invalid (``issues`` lists every field path), or
            is given together with the dataclass arguments.
        CollectionFormatError, UnsupportedFormatVersionError, DuplicateCollectionError,
        InvalidSelectionError: see :func:`orss.materials.build.build_pack`.
    """
    if request is None:
        return _build_pack(
            paths,
            grid,
            selection=selection,
            policy=COMMERCIAL_REDISTRIBUTABLE if policy is None else policy,
            processing=processing,
            class_rules=class_rules,
            created=created,
            progress=progress,
            spectrum_ids=spectrum_ids,
            examine_all=examine_all,
        )
    clash = [
        name
        for name, value in (
            ("selection", selection),
            ("policy", policy),
            ("processing", processing),
            ("class_rules", tuple(class_rules) or None),
        )
        if value is not None
    ]
    if clash:
        raise InvalidBuildRequestError(
            f"give either request or {clash}, not both: put them in the request",
            issues=tuple(f"{name}: also given as an argument" for name in clash),
        )
    arguments = parse_build_request(request).to_arguments()
    return _build_pack(
        paths,
        grid,
        selection=arguments.selection,
        policy=arguments.policy,
        processing=arguments.processing,
        class_rules=arguments.class_rules,
        created=created if created is not None else arguments.created,
        progress=progress,
        spectrum_ids=spectrum_ids,
        examine_all=examine_all,
    )
