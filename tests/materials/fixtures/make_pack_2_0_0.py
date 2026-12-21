"""Regenerates ``pack_2_0_0.parquet`` and ``pack_2_0_0.json``: a pack in format 2.0.0 written by
the 2.0.0 code, with the values that code reported.

Provenance: the files were generated at commit ``684a9a2`` (the parent of ``eb64e6f``, which added
format 2.1.0 and these files) by this script, run from the root of a checkout of that commit::

    git worktree add /tmp/orss-2-0-0 684a9a2
    cd /tmp/orss-2-0-0
    mise exec -- uv run python <this file> <output directory>

It builds the ``rich_collections`` of ``tests/materials/packkit.py`` into a pack on ``GRID`` (with
``created`` fixed) and writes the pack and the expected values. Run at that commit, the output is
byte-identical to the two files here (checked when this script was added). Not run by the tests
and not runnable on the current code (which writes format 2.1.x): it is the record of how the
fixture was made.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "tests" / "materials"))

from packkit import GRID, rich_collections

from orss.materials import MaterialPack, build_pack


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        a, b = rich_collections(Path(scratch))
        pack = build_pack([a, b], GRID, created="2026-12-21T00:00:00Z")
        saved = pack.save(out / "pack_2_0_0.parquet", overwrite=True)
    assert MaterialPack.load(saved) == pack
    expected = {
        "version": pack.metadata["pack_format_version"],
        "content_sha256": pack.content_sha256,
        "grid": [GRID.start_nm, GRID.stop_nm, GRID.size],
        "ids": list(pack.ids),
        "classes": {name: list(pack.members(name)) for name in pack.classes},
        "geometry": {r.spectrum_id: r.geometry for r in pack.records},
        "step_ratio": {r.spectrum_id: r.step_ratio for r in pack.records},
        "has_missing": {r.spectrum_id: r.has_missing for r in pack.records},
    }
    (out / "pack_2_0_0.json").write_text(
        json.dumps(expected, indent=1, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
