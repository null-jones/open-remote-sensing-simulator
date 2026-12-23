"""The absorption table: representative points per spectral cell and their cross-sections.

File format ``orss.gas-table`` version 1: a NumPy ``.npz`` (read with ``allow_pickle=False``)
holding the arrays named after the fields of :class:`GasTable`, one ``cross_section_cm2_<GAS>``
array per gas, and ``metadata``, a JSON string with ``format``, ``version``,
``wavelength_medium``, ``provenance``, ``source_terms``, ``absent``, ``water_line_wings`` (absent
in files made before it: "unrecorded") and ``sha256``.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss._fsutil import atomic_write
from orss.atmosphere.gas.profiles import GASES
from orss.errors import InvalidGasTableError

__all__ = [
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "WATER_LINE_WINGS",
    "GasTable",
    "load_gas_table",
    "save_gas_table",
]

FloatArray = NDArray[np.float64]

FORMAT_NAME = "orss.gas-table"
FORMAT_VERSION = 1

#: Cross-sections below this (cm2) are treated as this, so that their logarithm exists; a column
#: of 1e25 molecules per cm2 then has an optical depth of 1e-15.
CROSS_SECTION_FLOOR_CM2 = 1e-40

#: What the H2O cross-sections hold of each line: the whole Voigt profile to 25 cm-1
#: ("cut_25cm"), or that less its value at 25 cm-1 ("cut_25cm_minus_pedestal"), the "local
#: line" the MT_CKD continuum is defined to be added to.
WATER_LINE_WINGS = ("unrecorded", "cut_25cm", "cut_25cm_minus_pedestal")

_AXES = ("cell_edges_nm", "point_cell", "wavelength_nm", "weight", "pressure_hpa",
         "temperature_k", "water_mole_fraction")  # fmt: skip
_XS = "cross_section_cm2_"


def _array(name: str, value: ArrayLike) -> FloatArray:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise InvalidGasTableError(f"{name} must hold real numbers, got dtype {array.dtype}")
    result = np.array(array, dtype=np.float64)
    if not np.isfinite(result).all():
        raise InvalidGasTableError(f"{name} must be finite")
    result.flags.writeable = False
    return result


def _increasing(name: str, value: FloatArray, *, minimum_size: int) -> None:
    if value.ndim != 1 or value.size < minimum_size or not (np.diff(value) > 0).all():
        raise InvalidGasTableError(
            f"{name} must be 1-D and strictly increasing with at least {minimum_size} values"
        )


@dataclass(frozen=True, eq=False)
class GasTable:
    """Representative points of narrow spectral cells with cross-sections on a (p, T) grid.

    A band-model mean over cell ``c`` of any monochromatic quantity ``f`` is
    ``sum(weight[k] * f(k))`` over the points ``k`` with ``point_cell[k] == c``.

    Attributes:
        cell_edges_nm: ``n_cells + 1`` increasing cell boundaries, nm.
        point_cell: cell index of each point, non-decreasing, every cell at least once.
        wavelength_nm: wavelength of each point, nm, inside its cell.
        weight: weight of each point, >= 0, summing to 1 within each cell.
        pressure_hpa: increasing pressure nodes, hPa, > 0, at least 4.
        temperature_k: increasing temperature nodes, K, > 0, at least 4.
        water_mole_fraction: increasing water-vapour nodes (self-broadening of H2O), starting at
            0; a single node ``[0]`` means self-broadening is not tabulated.
        cross_section_cm2: gas name to cm2 per molecule. ``H2O`` has shape
            ``(n_water, n_p, n_T, n_points)``, other gases ``(n_p, n_T, n_points)``.
        wavelength_medium: ``"vacuum"`` or ``"air"``, the convention of every wavelength here.
        provenance: how the table was made (line list and version, code, line shape, cut-offs).
        source_terms: the terms of use of the sources.
        absent: physics the table does not contain, for example ``"H2O continuum"``.
        water_line_wings: one of ``WATER_LINE_WINGS``. A water-vapour continuum of the MT_CKD
            kind may be added only to ``"cut_25cm_minus_pedestal"``; on any other form it
            would count the pedestal twice.

    Raises:
        InvalidGasTableError: any condition above fails.
    """

    cell_edges_nm: FloatArray
    point_cell: NDArray[np.int64]
    wavelength_nm: FloatArray
    weight: FloatArray
    pressure_hpa: FloatArray
    temperature_k: FloatArray
    water_mole_fraction: FloatArray
    cross_section_cm2: Mapping[str, FloatArray]
    wavelength_medium: str
    provenance: str
    source_terms: str
    absent: tuple[str, ...] = field(default=())
    water_line_wings: str = "unrecorded"

    def __post_init__(self) -> None:
        for name in _AXES:
            object.__setattr__(self, name, _array(name, getattr(self, name)))
        _increasing("cell_edges_nm", self.cell_edges_nm, minimum_size=2)
        _increasing("pressure_hpa", self.pressure_hpa, minimum_size=4)
        _increasing("temperature_k", self.temperature_k, minimum_size=4)
        _increasing("water_mole_fraction", self.water_mole_fraction, minimum_size=1)
        if self.cell_edges_nm[0] <= 0 or self.pressure_hpa[0] <= 0 or self.temperature_k[0] <= 0:
            raise InvalidGasTableError("wavelengths, pressures and temperatures must be positive")
        if self.water_mole_fraction[0] != 0.0 or self.water_mole_fraction[-1] > 1:
            raise InvalidGasTableError("water_mole_fraction must start at 0 and not exceed 1")

        n_cells = self.cell_edges_nm.size - 1
        n = self.wavelength_nm.size
        cell = self.point_cell.astype(np.int64)
        cell.flags.writeable = False
        if (
            self.wavelength_nm.ndim != 1
            or cell.shape != (n,)
            or self.weight.shape != (n,)
            or n == 0
            or not np.array_equal(cell, self.point_cell)
            or not np.array_equal(np.unique(cell), np.arange(n_cells))
            or (np.diff(cell) < 0).any()
        ):
            raise InvalidGasTableError(
                "point_cell, wavelength_nm and weight must be 1-D of equal length, with "
                f"point_cell non-decreasing and covering every cell 0..{n_cells - 1}"
            )
        object.__setattr__(self, "point_cell", cell)
        low, high = self.cell_edges_nm[cell], self.cell_edges_nm[cell + 1]
        if ((self.wavelength_nm < low) | (self.wavelength_nm > high)).any():
            raise InvalidGasTableError("every wavelength_nm must lie inside its cell")
        sums = np.bincount(cell, weights=self.weight, minlength=n_cells)
        if (self.weight < 0).any() or not np.allclose(sums, 1.0, rtol=0, atol=1e-9):
            raise InvalidGasTableError("weight must be >= 0 and sum to 1 within each cell")

        shape = (self.pressure_hpa.size, self.temperature_k.size, n)
        cross: dict[str, FloatArray] = {}
        for gas, values in self.cross_section_cm2.items():
            if gas not in GASES:
                raise InvalidGasTableError(f"unknown gas {gas!r}; valid: {', '.join(GASES)}")
            array = _array(_XS + gas, values)
            expected = (self.water_mole_fraction.size, *shape) if gas == "H2O" else shape
            if array.shape != expected:
                raise InvalidGasTableError(
                    f"{_XS}{gas} must have shape {expected}, got {array.shape}"
                )
            # An optical depth per molecule above 1e-12 cm2 is a unit error, not a line.
            if (array < 0).any() or (array > 1e-12).any():
                raise InvalidGasTableError(f"{_XS}{gas} must be in [0, 1e-12] cm2 per molecule")
            cross[gas] = array
        if not cross:
            raise InvalidGasTableError("a table needs at least one gas")
        object.__setattr__(self, "cross_section_cm2", MappingProxyType(cross))
        if self.wavelength_medium not in ("vacuum", "air"):
            raise InvalidGasTableError("wavelength_medium must be 'vacuum' or 'air'")
        for name in ("provenance", "source_terms"):
            text = getattr(self, name)
            if not isinstance(text, str) or not text.strip():
                raise InvalidGasTableError(f"{name} must be a non-empty string")
        if not all(isinstance(item, str) for item in self.absent):
            raise InvalidGasTableError("absent must be a sequence of strings")
        object.__setattr__(self, "absent", tuple(self.absent))
        if self.water_line_wings not in WATER_LINE_WINGS:
            raise InvalidGasTableError(
                f"water_line_wings must be one of {', '.join(WATER_LINE_WINGS)}"
            )

    @property
    def n_cells(self) -> int:
        """Number of spectral cells."""
        return int(self.cell_edges_nm.size - 1)

    @property
    def n_points(self) -> int:
        """Number of representative points."""
        return int(self.wavelength_nm.size)

    @cached_property
    def log_cross_section(self) -> Mapping[str, FloatArray]:
        """Natural logarithms of the (floored) cross-sections."""
        return {
            gas: np.log(np.maximum(v, CROSS_SECTION_FLOOR_CM2))
            for gas, v in self.cross_section_cm2.items()
        }

    @cached_property
    def content_sha256(self) -> str:
        """SHA-256 of what :func:`save_gas_table` writes: its return value, and the ``sha256``
        in the file's metadata. (A file made before ``water_line_wings`` existed holds a
        checksum without it, which differs.)"""
        return _checksum(self._header(), self._stored())

    def _stored(self) -> dict[str, NDArray[np.generic]]:
        arrays: dict[str, NDArray[np.generic]] = {n: getattr(self, n) for n in _AXES}
        for gas in sorted(self.cross_section_cm2):
            # float32 keeps 7 digits; the floor is above its smallest subnormal (1.4e-45).
            arrays[_XS + gas] = self.cross_section_cm2[gas].astype(np.float32)
        return arrays

    def _header(self) -> dict[str, object]:
        return {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "wavelength_medium": self.wavelength_medium,
            "provenance": self.provenance,
            "source_terms": self.source_terms,
            "absent": list(self.absent),
            "water_line_wings": self.water_line_wings,
        }


def _checksum(header: Mapping[str, object], arrays: Mapping[str, NDArray[np.generic]]) -> str:
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    for name in sorted(arrays):
        array = arrays[name]
        digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_gas_table(table: GasTable, path: str | Path) -> str:
    """Write ``table`` to ``path`` atomically and return the file's content checksum.

    Raises:
        InvalidGasTableError: the file cannot be written.
    """
    arrays = table._stored()
    header = table._header()
    checksum = _checksum(header, arrays)
    buffer = io.BytesIO()
    entries: dict[str, NDArray[np.generic]] = dict(arrays)
    entries["metadata"] = np.array(json.dumps({**header, "sha256": checksum}))
    np.savez_compressed(buffer, allow_pickle=False, **entries)
    target = Path(path)
    try:
        atomic_write(target.parent, target.name, buffer.getvalue(), overwrite=True)
    except OSError as exc:
        raise InvalidGasTableError(f"cannot write a gas table to {path}: {exc}") from exc
    return checksum


def load_gas_table(path: str | Path) -> GasTable:
    """Read and validate a table file.

    Raises:
        InvalidGasTableError: unreadable, truncated, another format or version, a checksum
            mismatch, or invalid content.
    """
    try:
        # Opened here so that it is closed even when NumPy rejects the archive.
        with Path(path).open("rb") as handle, np.load(handle, allow_pickle=False) as data:
            entries = {name: data[name] for name in data.files}
        header = json.loads(str(entries.pop("metadata")[()]))
        stored = header.pop("sha256")
        kind, version = header["format"], header["version"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError,
        zlib.error,
            zipfile.BadZipFile) as exc:  # fmt: skip
        raise InvalidGasTableError(f"cannot read a gas table from {path}: {exc}") from exc
    if kind != FORMAT_NAME or version != FORMAT_VERSION:
        raise InvalidGasTableError(
            f"{path} is {kind!r} version {version!r}; this ORSS reads {FORMAT_NAME!r} "
            f"version {FORMAT_VERSION}"
        )
    if _checksum(header, entries) != stored:
        raise InvalidGasTableError(f"{path} fails its checksum: the file is damaged")
    cross = {n.removeprefix(_XS): entries.pop(n) for n in list(entries) if n.startswith(_XS)}
    if set(entries) != set(_AXES):
        raise InvalidGasTableError(f"{path} must hold the arrays {', '.join(_AXES)}")
    return GasTable(
        **entries,
        cross_section_cm2=cross,
        wavelength_medium=header.get("wavelength_medium", ""),
        provenance=header.get("provenance", ""),
        source_terms=header.get("source_terms", ""),
        absent=tuple(header.get("absent", ())),
        water_line_wings=header.get("water_line_wings", "unrecorded"),
    )
