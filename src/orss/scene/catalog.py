"""Check a scene's material classes and library spectrum ids against what exists.

A :class:`MaterialCatalog` lists the classes and spectrum ids of a material pack,
or the classes of a taxonomy. Without one, library ids cannot be checked and each
material using them gets an ``unverified_reference`` warning; class materials are
accepted on their syntax alone.
"""

import difflib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from orss.scene.spec.models import surface_parts
from orss.specs.base import Problem, name_listing
from orss.specs.codes import IssueCode, Severity

__all__ = ["MaterialCatalog", "catalog_problems"]

_MAX_SUGGESTED = 50


@dataclass(frozen=True, slots=True)
class MaterialCatalog:
    """What a taxonomy or material pack holds; ``None`` means "not known, do not check"."""

    classes: frozenset[str] | None = None
    spectrum_ids: frozenset[str] | None = None

    @classmethod
    def of(
        cls, *, classes: Iterable[str] | None = None, spectrum_ids: Iterable[str] | None = None
    ) -> "MaterialCatalog":
        """A catalog from any iterables; for a pack pass ``pack.classes`` and ``pack.ids``."""
        return cls(
            None if classes is None else frozenset(classes),
            None if spectrum_ids is None else frozenset(spectrum_ids),
        )


def _close(name: str, known: list[str]) -> list[str]:
    close = difflib.get_close_matches(name[:128], known, n=3)
    if close:
        return close
    branch = name.split(".")[0] + "."
    return [c for c in known if c.startswith(branch)][:12]


def _spectra(
    data: Mapping[str, Any], materials: Mapping[Any, Any]
) -> Iterator[tuple[tuple[str | int, ...], Mapping[str, Any]]]:
    """Every spectrum source in raw scene data: the materials' reflectances, and the classes
    named inside layered surfaces and as dirt."""

    def named(
        path: tuple[str | int, ...], part: object
    ) -> Iterator[tuple[tuple[str | int, ...], Mapping[str, Any]]]:
        if isinstance(part, Mapping) and part.get("class") is not None:
            yield path, {"type": "class", "class": part["class"]}

    for name, material in materials.items():
        if not isinstance(name, str) or not isinstance(material, Mapping):
            continue
        reflectance = material.get("reflectance")
        if isinstance(reflectance, Mapping):
            yield ("materials", name, "reflectance"), reflectance
        for path, part in surface_parts(material):
            yield from named(("materials", name, *path), part)
    for table in ("objects", "scatter"):
        entries = data.get(table)
        for key, entry in entries.items() if isinstance(entries, Mapping) else ():
            if not isinstance(key, str) or not isinstance(entry, Mapping):
                continue
            yield from named((table, key, "dirt"), entry.get("dirt"))
            choices = entry.get("choices")
            for index, choice in enumerate(choices if isinstance(choices, list) else ()):
                if isinstance(choice, Mapping):
                    yield from named((table, key, "choices", index, "dirt"), choice.get("dirt"))


def catalog_problems(
    data: Mapping[str, Any], catalog: MaterialCatalog | None, limit: int = 1000
) -> list[Problem]:
    """Problems with the material references in raw scene data (tolerant of bad fields).

    Stops after ``limit`` + 1 problems.
    """
    materials = data.get("materials")
    if not isinstance(materials, Mapping):
        return []
    catalog = catalog or MaterialCatalog()
    classes = None if catalog.classes is None else sorted(catalog.classes)
    problems: list[Problem] = []
    searches = 0
    for path, spectrum in _spectra(data, materials):
        if len(problems) > limit:
            break
        if spectrum.get("type") == "class" and classes is not None:
            wanted = spectrum.get("class")
            if not isinstance(wanted, str) or wanted in catalog.classes:  # type: ignore[operator]
                continue
            if wanted.endswith(".*") and any(c.startswith(wanted[:-1]) for c in classes):
                continue
            searches += 1
            hint = ""
            if searches <= _MAX_SUGGESTED and (near := _close(wanted, classes)):
                hint = f"; did you mean {name_listing(near)}?"
            problems.append(
                Problem(
                    (*path, "class"),
                    IssueCode.UNKNOWN_REFERENCE,
                    f"there is no material class {wanted[:80]!r}{hint} Classes are "
                    f"{name_listing(classes)}",
                    wanted,
                )
            )
        elif spectrum.get("type") == "library":
            ids = spectrum.get("spectrum_ids")
            if not isinstance(ids, list | tuple):
                continue
            if catalog.spectrum_ids is None:
                problems.append(
                    Problem(
                        (*path, "spectrum_ids"),
                        IssueCode.UNVERIFIED_REFERENCE,
                        "library spectrum ids cannot be checked without a material pack, so they "
                        "may not exist; check the run with a pack, or bind a material class "
                        "{type: class, class: ...}",
                        severity=Severity.WARNING,
                    )
                )
                continue
            for index, spectrum_id in enumerate(ids):
                if len(problems) > limit:
                    break
                if not isinstance(spectrum_id, str) or spectrum_id in catalog.spectrum_ids:
                    continue
                searches += 1
                hint = ""
                if searches <= 5:  # a pack has thousands of ids
                    near = difflib.get_close_matches(
                        spectrum_id[:256], sorted(catalog.spectrum_ids), n=3
                    )
                    hint = f"; did you mean {name_listing(near)}?" if near else ""
                problems.append(
                    Problem(
                        (*path, "spectrum_ids", index),
                        IssueCode.UNKNOWN_REFERENCE,
                        f"there is no spectrum {spectrum_id[:80]!r} in the material "
                        f"pack{hint} Give an id 'collection:local_id' that the pack holds, or "
                        "bind a material class {type: class, class: ...}",
                        spectrum_id,
                    )
                )
    return problems
