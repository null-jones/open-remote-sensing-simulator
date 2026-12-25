"""Fetch the files of the Sentinel-2 comparison by list, checking sizes and checksums, and cut the
study's windows from the bands, deleting each band after it is cut.

    mise exec -- uv run python -m validation.l5.fetch --out data/sentinel2-again

About 1.15 GB of transfer, at most about 0.1 GB on disk at a time, plus about 2 MB kept: the
crops, the HYPERNETS files and the AERONET files. The list is ``downloads.json`` beside this file
(Copernicus Sentinel-2 from Google Cloud's public bucket, Zenodo record 8039303, AERONET).

The Utrecht crops are **sealed** (crops.py): they are written without any value of them being
shown, and nothing here prints a statistic of any image.

Credit: contains modified Copernicus Sentinel data 2022 and 2025; HYPERNETS data of Zenodo
record 8039303 (De Vis, Bialek, Sinclair; CC BY 4.0); AERONET data with thanks to the principal
investigators of the sites and their staff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from orss._net import LocalOnly
from validation.l5 import crops
from validation.l5.metadata import BANDS, read_product, read_tile

LIST = Path(__file__).with_name("downloads.json")
_BLOCK = 1 << 20
_KINDS = ("metadata", "mask", "band", "mast", "air")
_USER_AGENT = "orss-validation"


class FetchError(RuntimeError):
    """A download that is missing, too long, or not the file the list names."""


@dataclass(frozen=True)
class Entry:
    """One file of the list."""

    site: str
    name: str
    kind: str
    url: str
    bytes: int
    sha256: str


def read_list(path: Path = LIST) -> list[Entry]:
    """The entries of a download list, checked."""
    entries = [Entry(**item) for item in json.loads(path.read_text("utf-8"))]
    for e in entries:
        if e.kind not in _KINDS or Path(e.name).name != e.name or e.name in ("", ".", ".."):
            raise FetchError(f"bad entry: {e.name!r}")
    return entries


def download(entry: Entry, target: Path) -> None:
    """Download ``entry`` to ``target``. A file of another size or checksum is deleted and
    refused."""
    request = urllib.request.Request(entry.url, headers={"User-Agent": _USER_AGENT})  # noqa: S310
    opener = urllib.request.build_opener(LocalOnly())
    digest, size = hashlib.sha256(), 0
    try:
        with opener.open(request, timeout=120) as response, target.open("wb") as handle:
            while block := response.read(_BLOCK):
                size += len(block)
                if size > entry.bytes:
                    raise FetchError(f"{entry.name}: longer than the {entry.bytes} bytes listed")
                digest.update(block)
                handle.write(block)
    except OSError as error:
        target.unlink(missing_ok=True)
        raise FetchError(f"{entry.name}: {error}") from error
    except FetchError:
        target.unlink(missing_ok=True)
        raise
    if size != entry.bytes or digest.hexdigest() != entry.sha256:
        target.unlink()
        raise FetchError(
            f"{entry.name}: {size} bytes, SHA-256 {digest.hexdigest()}; the list says "
            f"{entry.bytes} bytes, {entry.sha256}. Not used."
        )


def _band_of(name: str) -> str:
    stem = name.rsplit(".", 1)[0]
    band = stem.rsplit("_", 1)[-1]
    if band not in BANDS:
        raise FetchError(f"{name}: no band in the name")
    return band


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")


def _folder(entry: Entry) -> str:
    return {"mast": "hypernets", "air": "aeronet"}.get(entry.kind, entry.site)


def _had(have: Path | None, entry: Entry) -> Path | None:
    """The copy of ``entry`` that the user already has, checked; ``None`` if there is none.

    A copy with another size or checksum is refused, not replaced."""
    if have is None:
        return None
    path = have / _folder(entry) / entry.name
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_BLOCK):
            digest.update(block)
    if path.stat().st_size != entry.bytes or digest.hexdigest() != entry.sha256:
        raise FetchError(f"{path}: not the file the list names (size or SHA-256)")
    return path


def fetch(out: Path, entries: Sequence[Entry], *, have: Path | None = None) -> dict[str, str]:
    """Fetch ``entries`` into ``out``; returns the SHA-256 of each crop written.

    Metadata, mast and air files are kept under ``out/<folder>/``; bands and masks are fetched
    one at a time into a temporary directory, cut, and deleted. A file that is under ``have``
    (the same folders) with the listed size and checksum is used from there instead of being
    downloaded. Only files that this call downloaded are ever deleted.
    """
    out.mkdir(parents=True, exist_ok=True)
    sums: dict[str, str] = {}
    metadata: dict[tuple[str, str], Path] = {}
    with tempfile.TemporaryDirectory(dir=out, prefix="fetch-") as temporary:
        scratch = Path(temporary)
        for entry in entries:
            if entry.kind in ("band", "mask"):
                continue
            path = _had(have, entry)
            if path is None:
                folder = out / _folder(entry)
                folder.mkdir(exist_ok=True)
                download(entry, scratch / entry.name)
                path = folder / entry.name
                shutil.move(scratch / entry.name, path)
            metadata[entry.site, entry.name] = path
            _say(f"{entry.name}: checked")
        for site in sorted({e.site for e in entries if e.kind in ("band", "mask")}):
            tile = read_tile(metadata[site, "MTD_TL.xml"])
            product = read_product(metadata[site, "MTD_MSIL1C.xml"])
            cutter = crops.Cutter(tile, crops.site_windows(site, tile))
            for entry in entries:
                if entry.site != site or entry.kind not in ("band", "mask"):
                    continue
                path = _had(have, entry)
                downloaded = path is None
                if path is None:
                    path = scratch / entry.name
                    download(entry, path)
                band = _band_of(entry.name)
                cutter.add(
                    path,
                    band=band,
                    resolution_m=product.responses[band].resolution_m,
                    mask=entry.kind == "mask",
                )
                if downloaded:
                    path.unlink()
                _say(f"{entry.name}: checked, cut" + (", deleted" if downloaded else ""))
            for name, checksum in cutter.write(out / "crops").items():
                sums[name] = checksum
                sealed = " (SEALED: not to be opened)" if name in crops.SEALED_SITES else ""
                _say(f"crops/{name}.json: SHA-256 {checksum}{sealed}")
    return sums


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Fetch the data of the Sentinel-2 comparison.")
    parser.add_argument("--out", type=Path, required=True, help="directory for what is kept")
    parser.add_argument("--list", type=Path, default=LIST, help="the list of files")
    parser.add_argument("--have", type=Path, help="files already fetched, used when they check")
    given = parser.parse_args(arguments)
    fetch(given.out, read_list(given.list), have=given.have)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
