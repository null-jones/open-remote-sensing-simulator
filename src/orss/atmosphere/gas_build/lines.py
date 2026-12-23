"""Downloading the line lists and collision files once, with a manifest.

HITRAN states no terms for redistribution, so what is downloaded stays in the data directory
(ignored by git) and is never committed or uploaded.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orss import _os
from orss._fsutil import atomic_write
from orss.atmosphere.gas_build.cia import read_cia
from orss.atmosphere.gas_build.hitran import HitranClient, NoLinesError
from orss.errors import GasBuildError

__all__ = [
    "CIA_FILES",
    "MOLECULES",
    "NUMAX_CM1",
    "NUMIN_CM1",
    "REDISTRIBUTION_NOTICE",
    "Molecule",
    "download_all",
    "read_manifest",
]

REDISTRIBUTION_NOTICE = (
    "HITRAN's terms on redistribution are unknown: do not commit or upload the line lists, "
    "the collision files or the table built from them."
)

#: Requested range, cm-1: the default cells, 399.5 to 2529.5 nm, plus the 25 cm-1 wings.
NUMIN_CM1 = 3928.0
NUMAX_CM1 = 25060.0

#: HITRAN's collision files (no key needed): O2 with dry air (1300 to 13839 cm-1) and O2 with
#: O2, which also covers the visible O4 bands (to 33670 cm-1).
CIA_FILES = ("O2-air_2024.cia", "O2-O2_2024.cia")


@dataclass(frozen=True)
class Molecule:
    """A molecule to download: HITRAN molecule number and the global isotopologue ids of the
    isotopologues with a natural abundance above about 1e-6."""

    name: str
    number: int
    iso_ids: tuple[int, ...]


MOLECULES = (
    Molecule("H2O", 1, (1, 2, 3, 4)),
    Molecule("CO2", 2, (7, 8, 9, 10, 11, 12)),
    Molecule("N2O", 4, (21, 22, 23, 24, 25)),
    Molecule("CO", 5, (26, 27, 28, 29, 30, 31)),
    Molecule("CH4", 6, (32, 33, 34, 35)),
    Molecule("O2", 7, (36, 37, 38)),
)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest(directory: Path) -> dict[str, Any]:
    """The manifest of ``directory``; empty when there is none yet.

    Raises:
        GasBuildError: the manifest cannot be read.
    """
    path = directory / "manifest.json"
    if not path.exists():
        return {"files": {}}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document["files"], dict):
            raise TypeError
    except (OSError, ValueError, KeyError, TypeError):
        raise GasBuildError(f"{path} is damaged; delete it and the files it describes") from None
    return dict(document)


def _write_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    manifest["notice"] = REDISTRIBUTION_NOTICE
    manifest["source"] = "HITRANonline (https://hitran.org), API v2"
    manifest["edition"] = "as served on the download date; the server states no edition"
    text = json.dumps(manifest, indent=2, sort_keys=True)
    atomic_write(directory, "manifest.json", text.encode(), overwrite=True)


def _have(directory: Path, manifest: dict[str, Any], name: str) -> bool:
    entry = manifest["files"].get(name)
    path = directory / name
    if entry is None or not path.is_file():
        return False
    if _sha256(path) != entry["sha256"]:
        raise GasBuildError(
            f"{path} does not match its manifest checksum; delete it to download it again"
        )
    return True


def _check_lines(
    path: Path, molecule: Molecule, numin_cm1: float, numax_cm1: float
) -> tuple[int, float, float]:
    """Rows and first and last wavenumber of a ``.par`` file.

    Raises:
        GasBuildError: empty, or a row that is not a 160-character record of the molecule in
            the requested range.
    """
    rows, low, high = 0, float("inf"), float("-inf")
    with path.open(encoding="ascii", errors="replace") as handle:
        for line in handle:
            record = line.rstrip("\r\n")
            if not record:
                continue
            try:
                number, wavenumber = int(record[:2]), float(record[3:15])
            except ValueError:
                number, wavenumber = -1, 0.0
            if (
                len(record) != 160
                or number != molecule.number
                or not numin_cm1 - 1 <= wavenumber <= numax_cm1 + 1
            ):
                raise GasBuildError(f"{path}: row {rows + 1} is not a {molecule.name} line record")
            rows += 1
            low, high = min(low, wavenumber), max(high, wavenumber)
    if rows == 0:
        raise GasBuildError(f"{path} holds no lines")
    return rows, low, high


def _write_header(path: Path, name: str, rows: int) -> None:
    """The HAPI header beside a ``.par`` file, which SASKTRAN2 and HAPI read it through."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        import hapi

        header = hapi.prepareHeader(hapi.prepareParlist(dotpar=True))
    header["table_name"] = name
    header["number_of_rows"] = rows
    atomic_write(path.parent, f"{name}.header", json.dumps(header).encode(), overwrite=True)


def _extend(
    directory: Path,
    manifest: dict[str, Any],
    molecule: Molecule,
    low: float,
    high: float,
    client: HitranClient,
    results_dir: str,
    report: Callable[[str], None],
) -> None:
    """Fetch ``low`` to ``high`` cm-1 and merge it into the molecule's file, keeping each record
    once; a range without lines only widens what the manifest says was asked for."""
    name = f"{molecule.name}.data"
    entry = manifest["files"][name]
    target = directory / name
    piece = directory / f"{name}.extension"
    _os.remove_file(piece, missing_ok=True)
    report(f"{molecule.name}: requesting {low:g} to {high:g} cm-1 to extend the file")
    added = 0
    try:
        client.transitions(molecule.iso_ids, low, high, results_dir, piece)
    except NoLinesError:
        report(f"{molecule.name}: HITRAN has no lines in {low:g} to {high:g} cm-1")
    else:
        try:
            _check_lines(piece, molecule, low, high)
        except GasBuildError:
            _os.remove_file(piece)
            raise
        old = target.read_text(encoding="ascii").splitlines()
        have = set(old)
        new = [r for r in piece.read_text(encoding="ascii").splitlines() if r and r not in have]
        added = len(new)
        records = sorted(old + new, key=lambda record: float(record[3:15]))
        atomic_write(directory, name, ("\n".join(records) + "\n").encode(), overwrite=True)
    _os.remove_file(piece, missing_ok=True)
    asked = entry["requested_cm1"]
    entry["requested_cm1"] = [min(asked[0], low), max(asked[1], high)]
    rows, first, last = _check_lines(target, molecule, *entry["requested_cm1"])
    _write_header(target, molecule.name, rows)
    entry.update(
        sha256=_sha256(target),
        bytes=target.stat().st_size,
        rows=rows,
        found_cm1=[first, last],
        extended=datetime.datetime.now(tz=datetime.UTC).date().isoformat(),
    )
    _write_manifest(directory, manifest)
    report(f"{molecule.name}: {added} lines added, {rows} in all")


def download_all(
    directory: Path,
    client: HitranClient | None = None,
    report: Callable[[str], None] = print,
    *,
    numin_cm1: float = NUMIN_CM1,
    numax_cm1: float = NUMAX_CM1,
    check: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Fetch every line list and collision file not already in ``directory``.

    A new file holds ``numin_cm1`` to ``numax_cm1``; a file that was asked for less is
    extended by the missing part only. Each range is requested once. The first failure stops
    the run; nothing is retried (a range without lines, HTTP 404, is not a failure when a
    file is being extended).

    ``check`` is called before each file and may raise to stop. A new file that cannot be
    used is deleted, so that the next run asks for it again.

    Raises:
        GasBuildError: no key, a failed request, or an unusable file.
    """
    client = HitranClient() if client is None else client
    directory.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(directory)
    today = datetime.datetime.now(tz=datetime.UTC).date().isoformat()
    report(REDISTRIBUTION_NOTICE)
    results_dir: str | None = None
    for molecule in MOLECULES:
        check()
        name = f"{molecule.name}.data"
        if _have(directory, manifest, name):
            low, high = manifest["files"][name]["requested_cm1"]
            pieces = [(numin_cm1, low)] if numin_cm1 < low else []
            pieces += [(high, numax_cm1)] if numax_cm1 > high else []
            if not pieces:
                report(f"{molecule.name}: already downloaded")
                continue
            if results_dir is None:
                results_dir = client.results_dir()
            for piece_low, piece_high in pieces:
                _extend(
                    directory, manifest, molecule, piece_low, piece_high, client, results_dir,
                    report,
                )  # fmt: skip
            continue
        target = directory / name
        if not target.exists():
            if results_dir is None:
                results_dir = client.results_dir()
            report(f"{molecule.name}: requesting {numin_cm1:g} to {numax_cm1:g} cm-1")
            client.transitions(molecule.iso_ids, numin_cm1, numax_cm1, results_dir, target)
        try:
            rows, low, high = _check_lines(target, molecule, numin_cm1, numax_cm1)
        except GasBuildError:
            _os.remove_file(target)
            raise
        _write_header(target, molecule.name, rows)
        manifest["files"][name] = {
            "date": today,
            "sha256": _sha256(target),
            "bytes": target.stat().st_size,
            "rows": rows,
            "requested_cm1": [numin_cm1, numax_cm1],
            "found_cm1": [low, high],
            "isotopologue_ids": list(molecule.iso_ids),
        }
        _write_manifest(directory, manifest)
        report(f"{molecule.name}: {rows} lines, {low:.1f} to {high:.1f} cm-1")
    for name in CIA_FILES:
        check()
        if _have(directory, manifest, name):
            report(f"{name}: already downloaded")
            continue
        target = directory / name
        if not target.exists():
            client.cia_file(name, target)
        try:
            if not read_cia(target):
                raise GasBuildError(f"{target} is not a HITRAN CIA file: it holds no bands")
        except GasBuildError:
            _os.remove_file(target)
            raise
        manifest["files"][name] = {
            "date": today,
            "sha256": _sha256(target),
            "bytes": target.stat().st_size,
        }
        _write_manifest(directory, manifest)
        report(f"{name}: downloaded")
    return manifest
