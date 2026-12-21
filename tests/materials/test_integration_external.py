"""WP-1.3 AC12: build a pack from real OpenSpecLib collection files.

Set ``ORSS_OPENSPECLIB_DIR`` to a directory of OpenSpecLib Format v1 collection files (the
``*.parquet`` files of an OpenSpecLib release; index files are skipped) and run
``mise exec -- uv run pytest -m external tests/materials/test_integration_external.py``.
Without the variable the test is skipped. It is excluded from the default run by its marker.
"""

from __future__ import annotations

import os
import re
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
    * the measured fraction follows from the holes. By axis alone 371 nm of 2100 are missing
      (0.823); with the bins touching the holes and the ends, 0.75 to 0.78 for an ordinary
      spectrum. The default rules then also blank 1340-1450 nm in sunlit spectra, about 0.036
      more. The noise and spike rules lower a small tail, never below the 0.55 floor.
    """
    from orss.materials import ANY_STATED, ProcessingOptions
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
    unmasked = build_pack(
        dlr, grid, policy=ANY_STATED, processing=ProcessingOptions(sunlit_water_bands_nm=())
    )
    by_axis = np.array([r.measured_fraction for r in unmasked.records])
    assert 0.75 < np.median(by_axis) < 0.78
    assert by_axis.max() < 0.80
    assert 0.02 < np.median(by_axis) - np.median(fractions) < 0.05
    assert fractions.min() >= 0.55
    assert (fractions < 0.70).mean() < 0.15  # measured 0.079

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


# ------------------------------------------------------------------ WP-1.3g finding 8
#
# An oracle for the licence rule that shares no code with the package: a denylist written here,
# applied to the licence of each admitted spectrum as read from the source files with pyarrow.

#: The LicenseRef- identifiers the default policy pins (the only ones a default pack may hold):
#: three reviewed in WP-1.3d and the ECOSTRESS terms admitted by the owner in WP-1.3k.
REVIEWED_REFS = frozenset(
    {
        "LicenseRef-USGS-PublicDomain",
        "LicenseRef-NASA-EOSDIS-Open",
        "LicenseRef-EcoSIS-CC-BY",
        "LicenseRef-ECOSTRESS-Terms",
    }
)
#: An SPDX token (split at '-', '.', '+' and spaces) that is a non-commercial, share-alike or
#: no-derivatives marker, in any case (CC-BY-NC-4.0, CC-BY-SA-3.0, CC-BY-ND-4.0, GPL-style SA).
MARKER_TOKENS = frozenset({"NC", "SA", "ND"})
#: Whole-identifier substrings that are refused whatever the tokens: unknown, database-share-alike
#: and weak-copyleft licences. ``MPL-2.0`` itself is admitted since WP-1.3k (SLUM): see
#: ``ADMITTED_COPYLEFT``.
DENIED_SUBSTRINGS = ("NOASSERTION", "ODBL", "MPL")
#: The one weak-copyleft licence the owner admitted (2026-12-21), exact text.
ADMITTED_COPYLEFT = frozenset({"MPL-2.0"})


def alternative_is_denied(alternative: str) -> bool:
    """True if one OR-alternative (possibly ``A AND B``, possibly parenthesised) is on the
    denylist. Case-insensitive."""
    for part in re.split(r"\s+AND\s+", alternative.strip(" ()")):
        part = part.strip(" ()")
        upper = part.upper()
        if part in ADMITTED_COPYLEFT:
            continue
        if any(bad in upper for bad in DENIED_SUBSTRINGS):
            return True
        if upper.startswith("LICENSEREF-") and part not in REVIEWED_REFS:
            return True
        if MARKER_TOKENS & set(re.split(r"[-.+\s]+", upper)):
            return True
    return False


def denied(licence: str) -> bool:
    """True if every OR-alternative of ``licence`` is on the denylist: no way to take the data
    under a licence outside it. (A licence expression ``A OR B`` is open to a user who takes the
    allowed one of the two.)"""
    return all(alternative_is_denied(a) for a in re.split(r"\s+OR\s+", licence))


def test_the_denylist_oracle_itself() -> None:
    """WP-1.3g finding 8: the test's own denylist flags what it should and passes what it should."""
    for bad in (
        "CC-BY-NC-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-NC-SA-4.0",
        "NOASSERTION",
        "ODbL-1.0",
        "MPL-1.1",
        "LicenseRef-EcoSIS-CC-NC",
        "CC0-1.0 AND CC-BY-NC-4.0",
        "CC-BY-NC-4.0 OR MPL-1.1",
    ):
        assert denied(bad), bad
    for good in (
        "CC-BY-4.0",
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "ODC-By-1.0",
        "PDDL-1.0",
        "CDLA-Permissive-2.0",
        "LicenseRef-USGS-PublicDomain",
        "LicenseRef-ECOSTRESS-Terms",
        "MPL-2.0",
        "CC0-1.0 OR CC-BY-NC-4.0",
    ):
        assert not denied(good), good


@pytest.mark.external
def test_no_admitted_spectrum_has_a_denylisted_licence() -> None:
    """WP-1.3g finding 8: the licence check of the real-data test is independent of the policy's
    own code. A default-policy pack built from the full release (grid 400 to 2500 nm at 50 nm: the
    licence rule does not depend on the grid) admits no spectrum whose licence, read directly from
    the source files with pyarrow (not through the package's reader), is on this test's denylist;
    and the pack's recorded licence of every spectrum is the one in its source row."""
    directory = os.environ.get(ENVIRONMENT_VARIABLE)
    if not directory:
        pytest.skip(f"{ENVIRONMENT_VARIABLE} is not set")
    files = collection_files(Path(directory))
    if not files:
        pytest.skip(f"no OpenSpecLib collection files in {directory}")

    source_licence: dict[str, str] = {}
    for path in files:
        table = pq.read_table(path, columns=["id", "license"])
        source_licence.update(
            zip(table["id"].to_pylist(), table["license"].to_pylist(), strict=True)
        )
    assert len(source_licence) == sum(pq.read_metadata(p).num_rows for p in files)

    pack = build_pack(files, SpectralGrid.regular(400.0, 2500.0, 50.0))
    assert len(pack) > 1000
    admitted_denied = [
        (r.spectrum_id, source_licence[r.spectrum_id])
        for r in pack.records
        if denied(source_licence[r.spectrum_id])
    ]
    assert admitted_denied == []
    assert [r.spectrum_id for r in pack.records if r.license != source_licence[r.spectrum_id]] == []

    # the oracle is not vacuous: the release does contain licences it denies, and they were all
    # excluded (the pack and the exclusion report together account for every source row)
    refused = {i: lic for i, lic in source_licence.items() if denied(lic)}
    assert refused
    kept = {r.spectrum_id for r in pack.records}
    assert not (set(refused) & kept)
