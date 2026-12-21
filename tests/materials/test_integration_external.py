"""WP-1.3 AC12: build a pack from real OpenSpecLib collection files.

Set ``ORSS_OPENSPECLIB_DIR`` to a directory of OpenSpecLib Format v1 collection files (the
``*.parquet`` files of an OpenSpecLib release; index files are skipped) and run
``mise exec -- uv run pytest -m external tests/materials/test_integration_external.py``.
Without the variable the test is skipped. It is excluded from the default run by its marker.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from orss.core import SpectralGrid
from orss.materials import COMMERCIAL_REDISTRIBUTABLE, MaterialPack, build_pack, open_collection

ENVIRONMENT_VARIABLE = "ORSS_OPENSPECLIB_DIR"


def collection_files(directory: Path) -> list[Path]:
    """The OpenSpecLib collection files in ``directory`` (not index files), sorted."""
    found = []
    for path in sorted(directory.glob("*.parquet")):
        metadata = pq.read_schema(path).metadata or {}
        if b"openspeclib" in metadata and b"openspeclib_index" not in metadata:
            found.append(path)
    return found


@pytest.mark.external
def test_real_collections_build_a_sane_pack(tmp_path: Path) -> None:
    """WP-1.3 AC12: a 400 to 2500 nm pack at 1 nm from real OpenSpecLib files with the default
    policy has spectra; every admitted licence is in the policy; the render-ready values are in
    [0, 1] without NaN; the exclusion report accounts for every row; the pack saves and loads."""
    directory = os.environ.get(ENVIRONMENT_VARIABLE)
    if not directory:
        pytest.skip(f"{ENVIRONMENT_VARIABLE} is not set")
    files = collection_files(Path(directory))
    if not files:
        pytest.skip(f"no OpenSpecLib collection files in {directory}")

    grid = SpectralGrid.regular(400.0, 2500.0, 1.0)
    pack = build_pack(files, grid)

    assert len(pack) > 0
    total_rows = sum(open_collection(path).num_rows for path in files)
    assert len(pack) + len(pack.exclusions) == total_rows
    assert pack.exclusions.totals  # a real library has something the default rules refuse

    definitions = pack.metadata["licence_definitions"]
    for record in pack.records:
        # the whole definitions: the policy pins name, text and url (WP-1.3d)
        decision = COMMERCIAL_REDISTRIBUTABLE.decide(
            record.license, definitions[record.collection_id]
        )
        assert decision.admitted, (record.spectrum_id, record.license)
        assert record.license != "NOASSERTION"

    ready = pack.render_ready()
    assert np.isfinite(ready.values).all()
    assert ready.values.min() >= 0.0
    assert ready.values.max() <= 1.0
    assert len(ready.classes) >= 1
    assert all(ready.members(name) for name in ready.classes)

    loaded = MaterialPack.load(pack.save(tmp_path / "real.parquet"))
    assert loaded == pack
