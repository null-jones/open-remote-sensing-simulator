"""Measured spectra for the 3D view: the material pack of the server, drawn as a run draws it.

``class`` and ``library`` spectra are taken through the run service's resolver and the
renderer's seeding (seed, material id, instance id), so an object has in the view the spectrum
the run would give it. Its colour is then taken from the same spectrum of the pack over the
visible, whatever wavelengths the sensor has.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from orss.core import SpectralGrid
from orss.errors import OrssError
from orss.instrument.spec.models import CORE_SUPPORT_LOG2
from orss.render.scene import draw_spectrum
from orss.scene.layered import CompiledMaterial
from orss.services.material_library import MaterialLibraryBuilding, building
from orss.services.pack_cache import PackBeingBuilt, starter_pack_cached
from orss.services.run.materials import RunSpectra
from orss.services.run.plan import MATERIAL_PACK_VARIABLE, open_materials
from orss.services.specs.crosscheck import RunBundle

__all__ = ["VISIBLE_NM", "PackSpectra", "configured_pack", "pack_identity", "run_draws"]

#: the grid colours are computed on, and the range a spectrum must be measured over
VISIBLE_NM = np.arange(400.0, 701.0, 5.0)
_OPENSPECLIB = "ORSS_OPENSPECLIB_DIR"


def pack_identity() -> tuple[str, ...]:
    """What the configured pack is taken from; changes when another pack would be opened."""
    path = os.environ.get(MATERIAL_PACK_VARIABLE, "")
    stamp = ""
    if path:
        try:
            found = Path(path).stat()
            stamp = f"{found.st_size}:{found.st_mtime_ns}"
        except OSError:
            stamp = "missing"
    return path, stamp, os.environ.get(_OPENSPECLIB, "")


_opening = threading.Lock()


def _will_build(identity: tuple[str, ...]) -> bool:
    """Whether opening the pack takes the minute of a build, not the moment of a read."""
    if identity[0] or not identity[2]:
        return False
    try:
        return not starter_pack_cached()
    except (OrssError, OSError):
        return False  # opening it says what is wrong


@functools.lru_cache(maxsize=2)
def _open(identity: tuple[str, ...]) -> object:
    with building() if _will_build(identity) else contextlib.nullcontext():
        return open_materials(None, wait=False)


def configured_pack() -> tuple[object | None, str | None]:
    """The server's material pack and ``None``, or ``None`` and, if one is configured but
    cannot be read, why. Neither is set: ``(None, None)``.

    One thread opens at a time, so that a pack is built once however many views ask for it.

    Raises:
        MaterialLibraryBuilding: another thread is opening the pack; ask again shortly.
    """
    if not _opening.acquire(blocking=False):
        raise MaterialLibraryBuilding
    try:
        return _open(pack_identity()), None
    except PackBeingBuilt:  # by another process
        raise MaterialLibraryBuilding from None
    except (OrssError, OSError) as exc:
        return None, str(exc)
    finally:
        _opening.release()


def run_draws(
    bundle: RunBundle,
) -> tuple[int, np.ndarray, list[tuple[float, float]], bool]:
    """The seed, transfer grid (nm), needed ranges (nm) and ``strict_spectra`` a run draws its
    spectra with, as
    :func:`orss.services.run.plan.plan_run` sets them."""
    grid = SpectralGrid(np.array(bundle.spectral_grid.wavelengths_nm()))
    step = bundle.run.transfer_step_nm
    steps = math.ceil((grid.stop_nm - grid.start_nm) / step - 1e-9)
    transfer = np.round(grid.start_nm + step * np.arange(max(steps, 1) + 1), 9)
    needed = [b.support_nm(CORE_SUPPORT_LOG2) for b in bundle.sensor.band_table()]
    return bundle.run.seed, transfer, needed, bundle.run.strict_spectra


class PackSpectra:
    """A :data:`~orss.services.scene3d.view.SpectrumLookup` over a material pack.

    Args:
        pack: the material pack.
        seed: the run's seed (0 for a scene without a run).
        transfer_nm: the run's transfer grid, nm; decides which spectra cover the run.
        needed_nm: the run's ranges a spectrum must be measured over, nm.
        strict: the run's ``strict_spectra``.
    """

    def __init__(
        self,
        pack: object,
        seed: int = 0,
        transfer_nm: np.ndarray | None = None,
        needed_nm: Sequence[tuple[float, float]] | None = None,
        strict: bool = False,
    ) -> None:
        from orss.materials import OPAQUE_WATER_VAPOUR_NM
        from orss.materials.pack import MaterialPack

        assert isinstance(pack, MaterialPack)  # noqa: S101 - configured_pack's result
        self._pack = pack
        self._resolver = RunSpectra(
            VISIBLE_NM if transfer_nm is None else transfer_nm,
            pack,
            [(400.0, 700.0)] if needed_nm is None else needed_nm,
            lambda: None,
            strict=strict,
        )
        self._leave_out = OPAQUE_WATER_VAPOUR_NM
        self._seed = seed
        self._visible: dict[str, np.ndarray] | None = None
        self._estimated: set[str] = set()
        #: ids of the materials whose colour uses a visible value that was estimated
        self.estimated_materials: set[str] = set()

    def __call__(
        self, material: CompiledMaterial, instance_id: int
    ) -> tuple[np.ndarray, np.ndarray] | str:
        source = material.spectrum
        try:
            self._resolver.check(source, "scene", "")
            curve = draw_spectrum(
                material.material_id,
                source,
                seed=self._seed,
                resolver=self._resolver,
                instance_id=instance_id,
            )
            spectrum_id = curve.key.removeprefix("pack:")
            values = self._values().get(spectrum_id)
        except OrssError as exc:
            return str(exc)
        if values is None:
            return f"spectrum {spectrum_id!r} is not measured over the visible (400 to 700 nm)"
        if spectrum_id in self._estimated:
            self.estimated_materials.add(material.material_id)
        return VISIBLE_NM, values

    def _values(self) -> dict[str, np.ndarray]:
        """Every spectrum of the pack that covers the visible, on :data:`VISIBLE_NM`."""
        if self._visible is None:
            from orss.materials import GapBridge

            low, high = self._pack.grid.start_nm, self._pack.grid.stop_nm
            view = self._pack.for_run(
                SpectralGrid(VISIBLE_NM),
                [(max(400.0, low), min(700.0, high))],
                leave_out_nm=self._leave_out,
                fill="linear",
                bridge=None if self._resolver.strict else GapBridge(),
            )
            self._visible = {
                record.spectrum_id: np.clip(np.asarray(view.values[row], float), 0.0, 1.0)
                for row, record in enumerate(view.records)
            }
            self._estimated = {
                record.spectrum_id
                for record, parts in zip(view.records, view.bridged, strict=True)
                if parts
            }
        return self._visible
