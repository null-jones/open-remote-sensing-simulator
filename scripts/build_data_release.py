"""Make the folder of the data release ``data-v1`` from the data on this computer.

    mise exec -- uv run python scripts/build_data_release.py --data data --out <new folder>

The folder holds the gas table (with its notice in ``source_terms``), the measured sun as the
publisher gives it, the starter spectra in one pack per source group, the leaf transmittances,
a notice beside each of those files and ``SHA256SUMS``. ``--without-ecostress`` leaves that
file out. The same input gives the same bytes. Nothing is uploaded.

``--data`` holds ``hitran/gas_table.npz``, ``solar/`` and ``openspeclib/v0.3.0/``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from orss.atmosphere.gas import load_gas_table, save_gas_table
from orss.errors import OrssError
from orss.materials import (
    LEAVES_FILE,
    SPECTRA_FILES,
    MaterialPack,
    merge_packs,
    starter_pack,
    starter_transmittance_pack,
)
from orss.services.data_files import (
    GAS_FILE,
    SUN_FILE,
    SUN_SHA256,
    notice_name,
    notice_of,
)

SUMS_FILE = "SHA256SUMS"
#: of the table data-v1 is made from: the notice describes this table and no other
GAS_INPUT_SHA256 = "12bb3b9b5fad0008f58467dec9425afd163fd0eaca35c8908b3d308cd372d35f"
_ECOSTRESS = "spectra_ecostress.parquet"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build(
    out: Path,
    *,
    gas_table: Path,
    sun: Path,
    packs: Mapping[str, MaterialPack],
    leaves: MaterialPack,
) -> None:
    """Write the release folder ``out``, which must be new or empty.

    Args:
        gas_table: the table to publish; only its ``source_terms`` changes.
        sun: the publisher's file, copied byte for byte.
        packs: file name (of ``SPECTRA_FILES``) to the pack to save there.
        leaves: the leaf transmittance pack.
    """
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: give a new folder")
    table = replace(load_gas_table(gas_table), source_terms=notice_of(GAS_FILE))
    save_gas_table(table, out / GAS_FILE)
    shutil.copyfile(sun, out / SUN_FILE)
    for name, pack in {**packs, LEAVES_FILE: leaves}.items():
        pack.save(out / name)
    for path in sorted(out.iterdir()):
        (out / notice_name(path.name)).write_bytes(notice_of(path.name).encode("utf-8"))
    sums = "".join(f"{_sha256(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / SUMS_FILE).write_bytes(sums.encode("utf-8"))


def _licences_named(notice: str) -> set[str]:
    """The identifiers on the ``Licence: <identifier>`` lines of a notice."""
    lines = (line for line in notice.splitlines() if line.startswith("Licence: "))
    return {line.split()[1].rstrip(".,") for line in lines}


def check(folder: Path) -> list[str]:
    """What is wrong with a release folder: a file without its notice or its checksum, or a
    spectrum whose licence its file's notice does not name. Empty if nothing is."""
    problems: list[str] = []
    files = sorted(p for p in folder.iterdir() if p.name != SUMS_FILE)
    sums = folder / SUMS_FILE
    listed = {}
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            digest, _, name = line.partition("  ")
            listed[name] = digest
    if listed != {p.name: _sha256(p) for p in files}:
        problems.append(f"{SUMS_FILE} does not list exactly the files of the folder")
    for path in files:
        if path.name.endswith(".NOTICE.txt"):
            continue
        notice = folder / notice_name(path.name)
        if not notice.is_file() or not notice.read_text(encoding="utf-8").strip():
            problems.append(f"{path.name} has no notice")
            continue
        if path.suffix == ".parquet":
            named = _licences_named(notice.read_text(encoding="utf-8"))
            for record in MaterialPack.load(path).records:
                unnamed = sorted({record.license, *record.license_basis} - named)
                if unnamed:
                    problems.append(
                        f"{path.name}: {record.spectrum_id} is under {', '.join(unnamed)}, "
                        f"which {notice.name} does not name"
                    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--without-ecostress", action="store_true")
    args = parser.parse_args(argv)
    gas, sun = args.data / "hitran" / GAS_FILE, args.data / "solar" / SUN_FILE
    release = args.data / "openspeclib" / "v0.3.0"
    try:
        if load_gas_table(gas).content_sha256 != GAS_INPUT_SHA256:
            raise SystemExit(
                f"{gas} is not the table the notice of data-v1 describes: a new table needs "
                "its own notice and data version"
            )
        if _sha256(sun) != SUN_SHA256:
            raise SystemExit(f"{sun} is not the publisher's file of 2022-11-30")
        packs = {name: starter_pack(release, collections=c) for name, c in SPECTRA_FILES.items()}
        if merge_packs(list(packs.values())).content_sha256 != starter_pack(release).content_sha256:
            raise SystemExit("the pack files together are not the starter pack")
        if args.without_ecostress:
            del packs[_ECOSTRESS]
        build(
            args.out,
            gas_table=gas,
            sun=sun,
            packs=packs,
            leaves=starter_transmittance_pack(release),
        )
    except (OrssError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if problems := check(args.out):
        raise SystemExit("\n".join(problems))
    for path in sorted(args.out.iterdir()):
        sys.stdout.write(f"{path.stat().st_size:>10}  {path.name}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
