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
    assert len(ready) < len(pack)  # WP-1.3e: partly measured spectra are in the pack, not the view
    assert np.isfinite(ready.values).all()
    assert ready.values.min() >= 0.0
    assert ready.values.max() <= 1.0
    assert len(ready.classes) >= 1
    assert all(ready.members(name) for name in ready.classes)

    loaded = MaterialPack.load(pack.save(tmp_path / "real.parquet"))
    assert loaded == pack


@pytest.mark.external
def test_dlr_axis_holes_are_missing_not_bridged() -> None:
    """WP-1.3e blocker A: DLR urban spectra omit 1329-1390 and 1776-2086 nm from their axis. On
    a 400 to 2500 nm grid at 5 nm, with the default options and licence policy ignored:

    * no pack value is finite at a grid point more than ``max_gap_nm`` (10 nm) away from a
      source sample (the old code bridged 310 nm with a straight line);
    * the measured fraction is between 0.70 and 0.85 (measured 0.752 to 0.774: the holes are
      61 + 310 = 371 nm of 2100, 0.823 by axis alone, less the bins touching them and the ends).
    """
    from orss.materials import ANY_STATED
    from orss.materials.collection import open_collection
    from orss.materials.processing import axis_to_nm

    directory = os.environ.get(ENVIRONMENT_VARIABLE)
    if not directory:
        pytest.skip(f"{ENVIRONMENT_VARIABLE} is not set")
    dlr = [p for p in collection_files(Path(directory)) if "dlr" in p.name.lower()]
    if not dlr:
        pytest.skip(f"no DLR collection file in {directory}")

    grid = SpectralGrid.regular(400.0, 2500.0, 5.0)
    pack = build_pack(dlr, grid, policy=ANY_STATED)
    assert len(pack) > 1000
    fractions = np.array([r.measured_fraction for r in pack.records])
    assert fractions.min() > 0.70
    assert fractions.max() < 0.85

    source_axes = {}
    for batch in open_collection(dlr[0]).rows():
        axis_nm, _ = axis_to_nm(
            batch.wavelengths, batch.values, batch.wavelength_unit, "reflectance"
        )
        source_axes[batch.id] = axis_nm
        if len(source_axes) >= 50:
            break
    wavelength = pack.grid.wavelength_nm
    checked = 0
    for spectrum_id, axis in source_axes.items():
        if spectrum_id not in pack.ids:
            continue
        values = pack.get(spectrum_id).values
        nearest = np.abs(wavelength[:, None] - axis[None, :]).min(axis=1)
        finite = np.isfinite(values)
        assert (nearest[finite] <= 10.0 + 1e-9).all(), spectrum_id
        checked += 1
    assert checked >= 20
