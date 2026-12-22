"""Line-by-line cross-sections: SASKTRAN2's Voigt lines, HITRAN conventions on top.

**Line wings.** Every line is a Voigt profile cut 25 cm-1 from its centre, with no line mixing.
No water-vapour continuum is loaded, and the table keeps the whole profile inside the cut
(``water_line_wings="cut_25cm"``): taking away the wing value at 25 cm-1 without the continuum
that replaces it would leave water bands too clear. A continuum of the MT_CKD kind is defined to
be added to lines that have had that value subtracted (Mlawer et al. 2012, Phil. Trans. R. Soc. A
370, 2520, doi:10.1098/rsta.2011.0295); the engine makes that form when asked
(``water_line_wings="cut_25cm_minus_pedestal"``), and the table records which it holds.

SASKTRAN2 returns m2 per molecule; everything here is cm2 per molecule.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.gas_build.cia import CiaBand, o2_cia_cross_section, read_cia
from orss.atmosphere.gas_build.lines import CIA_FILES, MOLECULES
from orss.atmosphere.gas_build.ozone import (
    OzoneData,
    ozone_cross_section,
    ozone_path,
    read_ozone,
)
from orss.errors import GasBuildError

__all__ = [
    "WING_CM1",
    "Engine",
    "LineList",
    "SasktranEngine",
    "hapi_cross_section",
    "pedestal",
    "read_lines",
]

FloatArray = NDArray[np.float64]

WING_CM1 = 25.0
_C2_CM_K = 1.4387768775  # second radiation constant h c / k
_T_REF_K = 296.0
_P_REF_PA = 101325.0


class Engine(Protocol):
    """Anything that gives cross-sections for the table build."""

    @property
    def water_line_wings(self) -> str:
        """The form of the H2O cross-sections, one of ``gas.table.WATER_LINE_WINGS``."""
        ...

    def cross_sections(
        self,
        gas: str,
        wavenumber_cm1: FloatArray,
        pressure_hpa: FloatArray,
        temperature_k: FloatArray,
        water_mole_fraction: FloatArray,
    ) -> FloatArray:
        """``(n_states, n_wavenumbers)``, cm2 per molecule. ``wavenumber_cm1`` increases."""
        ...


@dataclass(frozen=True)
class LineList:
    """The columns of a HITRAN ``.par`` file that the wing subtraction needs."""

    isotopologue: NDArray[np.int64]
    wavenumber_cm1: FloatArray
    intensity: FloatArray
    gamma_air: FloatArray
    gamma_self: FloatArray
    lower_energy_cm1: FloatArray
    n_air: FloatArray
    delta_air: FloatArray


def read_lines(path: Path) -> LineList:
    """Parse the fixed-width HITRAN 2004+ 160-character records.

    Raises:
        GasBuildError: the file cannot be read or parsed.
    """
    codes = {str(i): i for i in range(1, 10)} | {"0": 10, "A": 11, "B": 12}
    iso: list[int] = []
    columns: list[tuple[float, ...]] = []
    spans = ((3, 15), (15, 25), (35, 40), (40, 45), (45, 55), (55, 59), (59, 67))
    try:
        with path.open(encoding="ascii") as handle:
            for line in handle:
                if line.strip():
                    iso.append(codes[line[2]])
                    columns.append(tuple(float(line[a:b]) for a, b in spans))
    except (OSError, ValueError, KeyError):
        raise GasBuildError(f"cannot parse the line list {path}") from None
    if not iso:
        raise GasBuildError(f"{path} holds no lines")
    table = np.array(columns)
    order = np.argsort(table[:, 0], kind="stable")
    return LineList(np.array(iso, dtype=np.int64)[order], *table[order].T)


def pedestal(
    lines: LineList,
    partition_ratio: dict[int, float],
    wavenumber_cm1: FloatArray,
    pressure_hpa: float,
    temperature_k: float,
    water_mole_fraction: float,
) -> FloatArray:
    """The sum over lines of the Lorentz wing value at 25 cm-1, each over its own window.

    ``S(T) = S(296) Q(296)/Q(T) exp(-c2 E (1/T - 1/296)) (1 - exp(-c2 nu/T)) /
    (1 - exp(-c2 nu/296))``, ``gamma = (296/T)^n (gamma_air (p - p_s) + gamma_self p_s)`` with
    pressures in atm, value ``S gamma / (pi (25^2 + gamma^2))`` for ``|nu - nu0 - delta p| <=
    25`` cm-1. ``partition_ratio[i]`` is ``Q(296)/Q(T)`` of isotopologue ``i``.
    """
    nu = wavenumber_cm1
    first = int(np.searchsorted(lines.wavenumber_cm1, nu[0] - WING_CM1 - 1))
    last = int(np.searchsorted(lines.wavenumber_cm1, nu[-1] + WING_CM1 + 1))
    total = np.zeros(nu.size + 1)
    if first == last:
        return total[:-1]
    nu0 = lines.wavenumber_cm1[first:last]
    ratio = np.zeros(int(lines.isotopologue.max()) + 1)
    for iso, q in partition_ratio.items():
        if iso < ratio.size:
            ratio[iso] = q
    t = temperature_k
    p = pressure_hpa * 100.0 / _P_REF_PA
    p_self = water_mole_fraction * p
    strength = (
        lines.intensity[first:last]
        * ratio[lines.isotopologue[first:last]]
        * np.exp(-_C2_CM_K * lines.lower_energy_cm1[first:last] * (1 / t - 1 / _T_REF_K))
        * np.expm1(-_C2_CM_K * nu0 / t)
        / np.expm1(-_C2_CM_K * nu0 / _T_REF_K)
    )
    gamma = (_T_REF_K / t) ** lines.n_air[first:last] * (
        lines.gamma_air[first:last] * (p - p_self) + lines.gamma_self[first:last] * p_self
    )
    value = strength * gamma / (np.pi * (WING_CM1**2 + gamma**2))
    centre = nu0 + lines.delta_air[first:last] * p
    start = np.searchsorted(nu, centre - WING_CM1, side="left")
    stop = np.searchsorted(nu, centre + WING_CM1, side="right")
    total += np.bincount(start, weights=value, minlength=total.size)
    total -= np.bincount(stop, weights=value, minlength=total.size)
    return np.asarray(np.cumsum(total[:-1]), dtype=np.float64)


def _import_hapi() -> Any:
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import hapi
        except ImportError:
            raise GasBuildError(
                "install the build tools: uv sync --inexact --extra gas-table"
            ) from None
    return hapi


class _Folder:
    """What SASKTRAN2's ``LineAbsorber`` asks of a database: the folder of the ``.data``
    files. (Its own database class would download them itself, over HTTP.)"""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def path(self, key: str) -> Path:
        if not (self.folder / f"{key}.data").is_file():
            raise GasBuildError(f"{self.folder / key}.data is missing; run the download")
        return self.folder


class SasktranEngine:
    """Cross-sections from the downloaded line lists and collision files in ``directory``."""

    def __init__(
        self, directory: Path, *, cia: bool = True, water_line_wings: str = "cut_25cm"
    ) -> None:
        if water_line_wings not in ("cut_25cm", "cut_25cm_minus_pedestal"):
            raise GasBuildError("water_line_wings must be cut_25cm or cut_25cm_minus_pedestal")
        self.directory = directory
        self.cia = cia
        self.water_line_wings = water_line_wings
        self._absorbers: dict[str, Any] = {}
        self._numbers = {m.name: m.number for m in MOLECULES}

    def _absorber(self, gas: str) -> Any:
        if gas not in self._absorbers:
            hapi = _import_hapi()
            try:
                from sasktran2._core_rust import LineDatabaseType
                from sasktran2.optical.hitran import LineAbsorber
            except ImportError:
                raise GasBuildError(
                    "install the build tools: uv sync --inexact --extra gas-table"
                ) from None
            del hapi
            self._absorbers[gas] = LineAbsorber(
                LineDatabaseType.HITRAN,
                _Folder(self.directory),
                gas,
                line_contribution_width=WING_CM1,
            )
        return self._absorbers[gas]

    @cached_property
    def _water_lines(self) -> LineList:
        return read_lines(self.directory / "H2O.data")

    @cached_property
    def _cia(self) -> tuple[tuple[CiaBand, ...], tuple[CiaBand, ...]]:
        air, o2 = (read_cia(self.directory / name) for name in CIA_FILES)
        return air, o2

    @cached_property
    def _ozone(self) -> OzoneData:
        return read_ozone(ozone_path(self.directory))

    def cross_sections(
        self,
        gas: str,
        wavenumber_cm1: FloatArray,
        pressure_hpa: FloatArray,
        temperature_k: FloatArray,
        water_mole_fraction: FloatArray,
    ) -> FloatArray:
        if gas == "O3":  # measured cross-sections, not lines
            return ozone_cross_section(self._ozone, wavenumber_cm1, temperature_k)
        # SASKTRAN2 panics on arrays that are not contiguous.
        nu = np.ascontiguousarray(wavenumber_cm1, dtype=np.float64)
        t_k = np.ascontiguousarray(temperature_k, dtype=np.float64)
        pa = np.ascontiguousarray(pressure_hpa * 100.0, dtype=np.float64)
        p_self = np.ascontiguousarray(water_mole_fraction * pa, dtype=np.float64)
        result = np.array(
            self._absorber(gas)._internal.cross_section(nu, t_k, pa, p_self),
            dtype=np.float64,
        )
        result *= 1e4  # m2 to cm2
        if gas == "H2O" and self.water_line_wings == "cut_25cm_minus_pedestal":
            hapi = _import_hapi()
            lines = self._water_lines
            isotopologues = np.unique(lines.isotopologue)
            number = self._numbers[gas]
            q_ref = {int(i): hapi.partitionSum(number, int(i), _T_REF_K) for i in isotopologues}
            for m in range(result.shape[0]):
                t = float(temperature_k[m])
                ratio = {i: q / hapi.partitionSum(number, i, t) for i, q in q_ref.items()}
                result[m] -= pedestal(
                    lines,
                    ratio,
                    wavenumber_cm1,
                    float(pressure_hpa[m]),
                    t,
                    float(water_mole_fraction[m]),
                )
        np.maximum(result, 0.0, out=result)
        if gas == "O2" and self.cia:
            air, o2 = self._cia
            for m in range(result.shape[0]):
                result[m] += o2_cia_cross_section(
                    air, o2, wavenumber_cm1, float(pressure_hpa[m]), float(temperature_k[m])
                )
        return result


def hapi_cross_section(
    directory: Path,
    gas: str,
    numin_cm1: float,
    numax_cm1: float,
    step_cm1: float,
    pressure_hpa: float,
    temperature_k: float,
    scratch: Path,
    *,
    mole_fraction: float = 0.0,
) -> tuple[FloatArray, FloatArray]:
    """The same lines through HAPI's Voigt routine (no pedestal, no CIA), as an independent
    check of the numerics: ``(wavenumber_cm1, cm2 per molecule)``. ``mole_fraction`` is that of
    the absorbing gas, for self-broadening.

    ``scratch`` receives a copy of the lines near the range, which is all HAPI then loads.
    """
    hapi = _import_hapi()
    scratch.mkdir(parents=True, exist_ok=True)
    low, high = numin_cm1 - WING_CM1 - 1, numax_cm1 + WING_CM1 + 1
    with (directory / f"{gas}.data").open(encoding="ascii") as source:
        kept = [line for line in source if low <= float(line[3:15]) <= high]
    (scratch / "check.data").write_text("".join(kept), encoding="ascii")
    (scratch / "check.header").write_bytes((directory / f"{gas}.header").read_bytes())
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hapi.db_begin(str(scratch))
        nu, value = hapi.absorptionCoefficient_Voigt(
            SourceTables="check",
            Environment={"T": temperature_k, "p": pressure_hpa / 1013.25},
            Diluent={"air": 1.0 - mole_fraction, "self": mole_fraction},
            WavenumberRange=[numin_cm1, numax_cm1],
            WavenumberStep=step_cm1,
            WavenumberWing=WING_CM1,
            WavenumberWingHW=0.0,
            HITRAN_units=True,
        )
    return np.asarray(nu, dtype=np.float64), np.asarray(value, dtype=np.float64)
