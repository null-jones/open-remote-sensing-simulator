"""Credit for what a run was made from: 3D models and library spectra.

A mesh is credited from the files that lie beside it: ``asset.yaml`` (the manifest of Open
Remote Sensing Assets, whose ``provenance`` gives title, author, licence and source) and
``ATTRIBUTION.md``. The scene recipes copy both with the mesh. A mesh with neither is taken to
be the user's own and gets no entry. Spectra are credited from the run's provenance, which
holds licence and citation for each, and the measured sun and the gas table from
:mod:`orss.services.data_files`.

The result goes into the product's provenance and, as ``ATTRIBUTION.md``, beside the picture:
CC BY asks for the credit to travel with the image.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from orss.io import SpectrumSource, group_sources
from orss.scene.recipes.assets import load_manifest
from orss.scene.spec.models import Mesh, SceneProvenance, SceneSpec, slot_maps
from orss.services.data_files import ECOSTRESS_CREDIT, DataFile
from orss.services.specs.files import FileProblem, read_relative_file

__all__ = [
    "ATTRIBUTION_NAME",
    "AssetCredit",
    "asset_credits",
    "attribution_text",
    "used_attributions",
]

ATTRIBUTION_NAME = "ATTRIBUTION.md"
MAX_CREDIT_BYTES = 256 * 1024
MAX_FIELD = 500
MAX_CREDITS = 1000


@dataclass(frozen=True)
class AssetCredit:
    """One 3D model. Empty strings are what its files do not say."""

    directory: str
    """Where it lies, relative to the scene document."""
    title: str
    author: str
    licence: str
    licence_url: str
    source_url: str
    attribution: str
    """The text of its ``ATTRIBUTION.md``, which lists the changes made."""

    def to_dict(self) -> dict[str, str]:
        return {
            "path": self.directory,
            "title": self.title,
            "author": self.author,
            "licence": self.licence,
            "licence_url": self.licence_url,
            "source_url": self.source_url,
        }


def _clean(value: object, limit: int = MAX_FIELD) -> str:
    """One printable line."""
    text = str(value) if isinstance(value, str | int | float) else ""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:limit]


def _read(directory: Path, relative: str) -> bytes | None:
    try:
        data = read_relative_file(directory, relative, MAX_CREDIT_BYTES + 1)
    except FileProblem:
        return None
    return data[:MAX_CREDIT_BYTES]


def _manifest(data: bytes | None) -> tuple[str, Mapping[str, Any]]:
    """``(name, provenance)`` of an asset manifest; empty where it cannot be read."""
    if data is None:
        return "", {}
    try:
        loaded = load_manifest(data)
    except (yaml.YAMLError, ValueError, RecursionError):
        return "", {}
    if not isinstance(loaded, Mapping):
        return "", {}
    source = loaded.get("provenance")
    return _clean(loaded.get("name")), source if isinstance(source, Mapping) else {}


def asset_credits(scene: SceneSpec, directory: Path) -> tuple[AssetCredit, ...]:
    """The credits of the meshes and maps of ``scene``, whose paths start at ``directory``."""
    paths = [o.geometry.path for o in scene.objects.values() if isinstance(o.geometry, Mesh)]
    paths += [
        chosen.path
        for obj in scene.objects.values()
        for entry in slot_maps(scene, obj.detail).values()
        for _, chosen in entry.maps()
    ]
    folders = sorted({path.rpartition("/")[0] for path in paths})
    found = []
    for folder in folders[:MAX_CREDITS]:
        prefix = f"{folder}/" if folder else ""
        manifest = _read(directory, f"{prefix}asset.yaml")
        notice = _read(directory, f"{prefix}{ATTRIBUTION_NAME}")
        if manifest is None and notice is None:
            continue
        name, source = _manifest(manifest)
        text = "" if notice is None else notice.decode("utf-8", "replace")
        found.append(
            AssetCredit(
                directory=_clean(folder),
                title=_clean(source.get("title")) or name or _clean(folder.rpartition("/")[2]),
                author=_clean(source.get("author")),
                licence=_clean(source.get("licence")),
                licence_url=_clean(source.get("licence_url")),
                source_url=_clean(source.get("source_url")),
                attribution="".join(c for c in text if c.isprintable() or c == "\n"),
            )
        )
    return tuple(found)


def used_attributions(notices: Sequence[Any], spectra: Sequence[SpectrumSource]) -> tuple[Any, ...]:
    """Of the ``attributions`` of material packs, which list every library a pack has, those
    that a spectrum in ``spectra`` came from (a spectrum's id starts with its library's)."""
    libraries = {str(spectrum.id).partition(":")[0] for spectrum in spectra}
    return tuple(n for n in notices if libraries.intersection(n.get("collections", ())))


def attribution_text(
    assets: Sequence[AssetCredit],
    spectra: Sequence[SpectrumSource],
    notices: Sequence[object],
    constants: Sequence[tuple[str, str]] = (),
    data: SceneProvenance | None = None,
    elevation: tuple[str, str] | None = None,
    data_files: Sequence[DataFile] = (),
    water: str | None = None,
) -> str:
    """The Markdown that goes beside a run's picture; empty if there is nobody to credit."""
    if not (assets or spectra or notices or constants or data or elevation or data_files or water):
        return ""
    lines = [
        "# Attribution",
        "",
        "What the picture and data in this directory were made from. Keep this file with them.",
    ]
    if elevation is not None:
        text, sha256 = elevation
        lines += ["", "## Elevation", ""]
        lines += [_clean(line, 4000) for line in text.splitlines()]
        lines += [f"File SHA-256: {sha256}"]
    if data_files:
        lines += ["", "## Data files", ""]
        lines += [f"- {_clean(file.line(), 6000)}" for file in data_files]
    if data is not None:
        line = (
            f"- {_clean(data.source, 200)}: {_clean(data.attribution, 500)}. Licence: "
            f"{_clean(data.licence, 100)}"
        )
        if data.licence_url:
            line += f" ({_clean(data.licence_url, 500)})"
        line += "."
        if data.extract_time:
            line += f" Data as of {_clean(data.extract_time, 40)}."
        lines += ["", "## Scene data", "", line]
    if assets:
        lines += ["", "## 3D models"]
        for asset in assets:
            by = f" by {asset.author}" if asset.author else ""
            licence = asset.licence or "not stated"
            url = f" ({asset.licence_url})" if asset.licence_url else ""
            source = f" Source: {asset.source_url}" if asset.source_url else ""
            lines += ["", f'### "{asset.title}"{by}', "", f"Licence: {licence}{url}.{source}"]
            if asset.attribution:
                # quoted, so that its headings stay below this one
                lines += ["", *(f"> {line}".rstrip() for line in asset.attribution.splitlines())]
    if spectra:
        lines += ["", "## Material spectra", ""]
        lines += [
            f"- {citation} Licence: {licence}. Spectra: {', '.join(ids)}."
            for citation, licence, ids in group_sources(spectra)
        ]
    if constants:
        lines += [
            "",
            "## Optical constants of glass and metals",
            "",
            "From the refractiveindex.info database (M. N. Polyanskiy, Sci. Data 11, 94, 2024), "
            "CC0 1.0.",
            "",
        ]
        lines += [f"- {what}: {citation}." for what, citation in constants]
    if water is not None:
        lines += ["", "## Water", "", _clean(water, 1000)]
    if notices:
        lines += ["", "## Notices of the spectral libraries"]
        for notice in notices:
            if not isinstance(notice, Mapping):
                continue
            lines += ["", _clean(notice.get("notice"), 4000)]
            if notice.get("licence") == "LicenseRef-ECOSTRESS-Terms":
                lines += [f"Credit: {ECOSTRESS_CREDIT}."]
            lines += [f"- {_clean(c, 4000)}" for c in notice.get("citations") or ()]
    return "\n".join(lines) + "\n"
