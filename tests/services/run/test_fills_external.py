"""WP-2.0e on the starter pack of the OpenSpecLib v0.3.0 release (``ORSS_OPENSPECLIB_DIR``)."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pytest

from orss.instrument.spec.models import CORE_SUPPORT_LOG2
from orss.materials import MaterialPack, starter_pack, starter_transmittance_pack
from orss.services.run.materials import RunSpectra
from orss.services.specs.presets import load_preset

pytestmark = [pytest.mark.external, pytest.mark.slow]

if not os.environ.get("ORSS_OPENSPECLIB_DIR"):
    pytest.skip("ORSS_OPENSPECLIB_DIR is not set", allow_module_level=True)

GRID = np.arange(400.0, 2501.0, 5.0)

# the classes that each preset lost before WP-2.0e
FAILING = {
    "generic_vnir_swir_10nm": {
        "surface.lawn",
        "surface.pasture",
        "surface.dry_grassland",
        "vegetation.leaf_broadleaf",
    },
    "sentinel2a_msi": {"surface.dry_grassland"},
    "sentinel2b_msi": {"surface.dry_grassland"},
    "sentinel2c_msi": {"surface.dry_grassland"},
    "landsat8_oli": set[str](),
}


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    return starter_pack()


@pytest.fixture(scope="module")
def leaves() -> MaterialPack:
    return starter_transmittance_pack()


def resolver(
    sensor_id: str, pack: MaterialPack, leaves: MaterialPack, *, strict: bool = False
) -> RunSpectra:
    sensor = load_preset("sensor", sensor_id)
    needed: Sequence[tuple[float, float]] = [
        b.support_nm(CORE_SUPPORT_LOG2) for b in sensor.band_table()
    ]
    return RunSpectra(GRID, pack, needed, lambda: leaves, strict=strict)


def classes(spectra: RunSpectra) -> set[str]:
    return {r.class_name for r in spectra._run_view().records}


@pytest.mark.parametrize("sensor_id", sorted(FAILING))
def test_every_class_runs_with_the_presets_and_strict_refuses_as_before(
    pack: MaterialPack, leaves: MaterialPack, sensor_id: str
) -> None:
    assert classes(resolver(sensor_id, pack, leaves)) == set(pack.classes)
    lost = set(pack.classes) - classes(resolver(sensor_id, pack, leaves, strict=True))
    assert FAILING[sensor_id] <= lost
    if sensor_id != "generic_vnir_swir_10nm":
        assert lost == FAILING[sensor_id]


def test_filled_leaves_conserve_energy_without_a_step(
    pack: MaterialPack, leaves: MaterialPack
) -> None:
    spectra = resolver("generic_vnir_swir_10nm", pack, leaves)
    ids = [i for c in pack.classes if c.startswith("vegetation.leaf_") for i in pack.members(c)]
    assert len(ids) >= 30
    measured = GRID <= 2400.0
    last = int(np.flatnonzero(measured)[-1])
    for spectrum_id in ids:
        reflectance = spectra.spectrum(spectrum_id)
        transmittance = spectra.transmittance(reflectance)
        assert transmittance is not None
        total = reflectance.values + transmittance.values
        assert np.isfinite(total).all()
        assert total.max() <= 1.0 + 1e-6, spectrum_id
        absorbed = 1.0 - total
        # The noise of the measured data is its own change from one 5 nm point to the next in
        # the last 100 nm; the join is one such step. 1.2: the step at the join is one draw, the
        # largest of 20 measured steps another (measured: at most 1.06 of it, median step
        # 0.0054 against a median measured rms step of 0.0053).
        noise = float(np.abs(np.diff(absorbed[(GRID >= 2300.0) & measured])).max())
        assert abs(absorbed[last + 1] - absorbed[last]) <= 1.2 * noise, spectrum_id
    fills = spectra.gap_fills
    by_quantity = {
        q: {str(f["spectrum_id"]): f["range_nm"] for f in fills if f["quantity"] == q}
        for q in ("reflectance", "transmittance")
    }
    assert len(by_quantity["transmittance"]) == len(ids)
    assert list(by_quantity["reflectance"].values()) == [[2402.5, 2500.0]] * len(ids)
    assert list(by_quantity["transmittance"].values()) == [[2402.5, 2500.0]] * len(ids)
