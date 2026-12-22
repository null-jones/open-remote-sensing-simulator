"""HITRAN collision-induced absorption (CIA) of O2, as a cross-section per O2 molecule.

The absorption coefficient of a collision pair is ``k = A(nu, T) n1 n2`` (cm-1, with ``A`` in
cm5 per molecule2 and ``n`` in molecules per cm3; Karman et al. 2019, Icarus 328, 160,
doi:10.1016/j.icarus.2019.02.034). Divided by the O2 density it is a cross-section per O2
molecule that is proportional to pressure, so it fits a table of cross-sections on a (p, T) grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import GasBuildError

__all__ = ["CiaBand", "o2_cia_cross_section", "read_cia"]

FloatArray = NDArray[np.float64]

#: Dry-air mole fraction of O2, used for O2-O2 pairs where no O2-air file reaches.
O2_FRACTION = 0.20946
_BOLTZMANN_J_K = 1.380649e-23
#: Blocks whose ends agree this closely (cm-1) are one band at different temperatures.
_SAME_BAND_CM1 = 300.0


@dataclass(frozen=True)
class CiaBand:
    """One band: ``coefficient[i]`` (cm5 molecule-2) at ``temperature_k[i]``, each on its own
    wavenumbers."""

    temperature_k: FloatArray
    wavenumber_cm1: tuple[FloatArray, ...]
    coefficient: tuple[FloatArray, ...]

    @property
    def low(self) -> float:
        return float(min(w[0] for w in self.wavenumber_cm1))

    @property
    def high(self) -> float:
        return float(max(w[-1] for w in self.wavenumber_cm1))

    def at(self, wavenumber_cm1: FloatArray, temperature_k: float) -> FloatArray:
        """``A`` interpolated linearly in wavenumber and temperature; the nearest temperature
        outside the tabulated range, zero outside the band."""
        rows = np.array(
            [
                np.interp(wavenumber_cm1, w, c, left=0.0, right=0.0)
                for w, c in zip(self.wavenumber_cm1, self.coefficient, strict=True)
            ]
        )
        t = self.temperature_k
        if t.size == 1:
            return np.asarray(rows[0], dtype=np.float64)
        value = float(np.clip(temperature_k, t[0], t[-1]))
        i = int(np.clip(np.searchsorted(t, value) - 1, 0, t.size - 2))
        f = (value - t[i]) / (t[i + 1] - t[i])
        return np.asarray((1 - f) * rows[i] + f * rows[i + 1], dtype=np.float64)


def read_cia(path: Path) -> tuple[CiaBand, ...]:
    """The bands of a HITRAN ``.cia`` file, ordered by their lowest wavenumber. Negative
    values (noise of the measurements) are set to zero.

    Raises:
        GasBuildError: the file is not in the HITRAN CIA format.
    """
    blocks: list[tuple[float, FloatArray, FloatArray]] = []
    try:
        lines = path.read_text(encoding="ascii", errors="replace").splitlines()
        index = 0
        while index < len(lines):
            if not lines[index].strip():
                index += 1
                continue
            head = lines[index][20:].split()
            count, temperature = int(head[2]), float(head[3])
            rows = np.array(
                [line.split()[:2] for line in lines[index + 1 : index + 1 + count]], dtype=float
            )
            if rows.shape != (count, 2) or count < 2:
                raise ValueError
            order = np.argsort(rows[:, 0], kind="stable")
            blocks.append((temperature, rows[order, 0], np.maximum(rows[order, 1], 0.0)))
            index += count + 1
    except (OSError, ValueError, IndexError):
        raise GasBuildError(f"{path} is not a HITRAN CIA file") from None
    groups: list[list[tuple[float, FloatArray, FloatArray]]] = []
    for block in sorted(blocks, key=lambda b: (b[1][0], b[1][-1])):
        for group in groups:
            first = group[0]
            if (
                abs(first[1][0] - block[1][0]) < _SAME_BAND_CM1
                and abs(first[1][-1] - block[1][-1]) < _SAME_BAND_CM1
            ):
                group.append(block)
                break
        else:
            groups.append([block])
    bands = []
    for group in groups:
        by_t = {b[0]: b for b in group}  # one block per temperature
        ordered = [by_t[t] for t in sorted(by_t)]
        bands.append(
            CiaBand(
                np.array([b[0] for b in ordered]),
                tuple(b[1] for b in ordered),
                tuple(b[2] for b in ordered),
            )
        )
    return tuple(sorted(bands, key=lambda b: b.low))


def _coefficient(bands: tuple[CiaBand, ...], nu: FloatArray, temperature_k: float) -> FloatArray:
    """Each wavenumber takes the first band that covers it (overlapping bands repeat the same
    absorption from different sources, so they are not added)."""
    total = np.zeros(nu.size)
    taken = np.zeros(nu.size, dtype=bool)
    for band in bands:
        use = (nu >= band.low) & (nu <= band.high) & ~taken
        if use.any():
            total[use] = band.at(nu[use], temperature_k)
            taken |= use
    return total


def o2_cia_cross_section(
    air: tuple[CiaBand, ...],
    o2: tuple[CiaBand, ...],
    wavenumber_cm1: ArrayLike,
    pressure_hpa: float,
    temperature_k: float,
) -> FloatArray:
    """CIA cross-section per O2 molecule, cm2: ``A_air n_air`` where the O2-air file reaches,
    elsewhere ``A_O2O2 x_O2 n_air`` (O2-N2 pairs are then missing).

    ``n_air = p / (k T)``. Humidity (which dilutes O2 and air by a few per cent) is ignored.
    """
    nu = np.asarray(wavenumber_cm1, dtype=np.float64)
    density = pressure_hpa * 100.0 / (_BOLTZMANN_J_K * temperature_k) * 1e-6  # cm-3
    air_high = max((band.high for band in air), default=0.0)
    value = np.where(
        nu <= air_high,
        _coefficient(air, nu, temperature_k),
        O2_FRACTION * _coefficient(o2, nu, temperature_k),
    )
    return np.asarray(value * density, dtype=np.float64)
