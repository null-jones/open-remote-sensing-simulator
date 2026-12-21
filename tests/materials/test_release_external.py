"""WP-1.3d: the reader and the default licence policy against a real OpenSpecLib release.

Set ``ORSS_OPENSPECLIB_DIR`` to the directory of an OpenSpecLib release (the pins were read
from v0.3.0) and run ``mise exec -- uv run pytest -m external tests/materials``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from orss.materials import COMMERCIAL_REDISTRIBUTABLE, open_collection
from orss.materials.licence import definition_sha256

pytestmark = pytest.mark.external

_DIRECTORY = os.environ.get("ORSS_OPENSPECLIB_DIR")


def collection_files() -> list[Path]:
    if not _DIRECTORY:
        return []
    found = []
    for path in sorted(Path(_DIRECTORY).glob("*.parquet")):
        metadata = pq.read_schema(path).metadata or {}
        if b"openspeclib" in metadata and b"openspeclib_index" not in metadata:
            found.append(path)
    return found


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
def test_pins_equal_the_definitions_in_the_release() -> None:
    """WP-1.3d finding 1: every pinned definition equals the definition in the release files that
    define that identifier (read from v0.3.0), by hash, name and release tag; each pinned
    identifier is found in at least one file."""
    found: set[str] = set()
    for path in collection_files():
        collection = open_collection(path)
        for ref, definition in collection.licence_ref_definitions.items():
            pin = COMMERCIAL_REDISTRIBUTABLE.allowed_refs.get(ref)
            if pin is None:
                continue
            found.add(ref)
            assert pin.definition_sha256 == definition_sha256(definition), (path.name, ref)
            assert pin.name == definition["name"]
            assert COMMERCIAL_REDISTRIBUTABLE.decide(ref, collection.licence_ref_names).admitted
    assert found == set(COMMERCIAL_REDISTRIBUTABLE.allowed_refs)


@pytest.mark.skipif(not _DIRECTORY, reason="ORSS_OPENSPECLIB_DIR is not set")
@pytest.mark.parametrize("path", collection_files() or [Path("<unset>")], ids=lambda p: p.name)
def test_every_real_collection_file_reads_completely(path: Path) -> None:
    """WP-1.3d: the hardened reader still accepts every real collection file of the release and
    yields every row (the limits do not refuse real data)."""
    collection = open_collection(path)
    count = sum(1 for _ in collection.rows())
    assert count == collection.num_rows
