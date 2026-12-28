"""Tabulated sky shapes: the angular basis of the multiple-scattering backend.

**Table format** (the render backend relies on it). A shape is a table ``radiance[i][k]`` of
13 zenith by 36 azimuth bins, dimensionless and >= 0, constant within a bin:

* zenith bin ``i`` covers ``[SKY_ZENITH_EDGES_DEG[i], SKY_ZENITH_EDGES_DEG[i + 1])`` degrees of
  the direction the light comes *from* (the last bin includes 90); the bins narrow towards the
  horizon;
* azimuth bin ``k`` is centred ``10 k`` degrees clockwise from the sun's azimuth and is 10
  degrees wide: it covers ``[10 k - 5, 10 k + 5)`` of ``azimuth - solar_azimuth_deg``, modulo
  360, so bin 0 faces the sun and bin 18 faces away.

A renderer that accumulates, per pixel, the response ``H[i][k]`` to unit radiance from each bin
(cosine weight and visibility included) gets the response to any shape as
``sum_ik radiance[i][k] H[i][k]``; :func:`sky_bin_indices` gives the bin of a direction. Every
shape a backend produces is scaled to ``horizontal_irradiance_factor = pi``, like the isotropic
one, and is symmetric about the sun's vertical plane.

**Mirror lookups.** A mirror shows the sky's radiance in one direction, so it would show the
edges of the bins as steps. A shape may therefore also carry ``mirror_samples``: the same sky at
:data:`MIRROR_ZENITH_DEG` by :data:`MIRROR_AZIMUTH_DEG` (azimuth from the sun, one half of the
sky, as the other mirrors it), ``float32``, scaled like the bins.
:meth:`TabulatedSky.evaluate_mirror` interpolates them linearly in zenith angle and azimuth; the
first row is the zenith itself, one value, repeated; beyond the last row and column the value is
held. A shape without samples answers with its bins. The bins stay what matt surfaces and the
sampling of the sky use: they hold each bin's irradiance exactly, which interpolation does not.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere._common import real_scalar
from orss.atmosphere.model import SkyBasis, register_sky_basis
from orss.errors import InvalidGeometryError, InvalidSkyBasisSpecError

__all__ = [
    "MIRROR_AZIMUTH_DEG",
    "MIRROR_ZENITH_DEG",
    "SKY_AZIMUTH_BINS",
    "SKY_ZENITH_EDGES_DEG",
    "MirrorLookup",
    "TabulatedSky",
    "provenance_spec",
    "sky_bin_indices",
    "sky_bin_irradiance_factors",
]

FloatArray = NDArray[np.float64]

#: Edges of the zenith bins, degrees, narrow near the horizon.
SKY_ZENITH_EDGES_DEG: tuple[float, ...] = (
    0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 68.0, 74.0, 79.0, 83.0, 86.0, 88.0, 90.0,
)  # fmt: skip
#: Number of azimuth bins (each ``360 / SKY_AZIMUTH_BINS`` degrees wide).
SKY_AZIMUTH_BINS = 36
_SHAPE = (len(SKY_ZENITH_EDGES_DEG) - 1, SKY_AZIMUTH_BINS)
_AZIMUTH_WIDTH_DEG = 360.0 / SKY_AZIMUTH_BINS
#: Gauss points in each direction of a bin at which a backend evaluates its sky.
POINTS_PER_BIN = 3


def _gauss(low: float, high: float, n: int) -> tuple[FloatArray, FloatArray]:
    """Gauss-Legendre points and weights of ``[low, high]``."""
    x, w = leggauss(n)
    return 0.5 * (low + high) + 0.5 * (high - low) * x, 0.5 * (high - low) * w


def _mirror_nodes() -> tuple[FloatArray, FloatArray]:
    cosines = np.cos(np.radians(SKY_ZENITH_EDGES_DEG))
    mu = np.concatenate(
        [_gauss(cosines[i + 1], cosines[i], POINTS_PER_BIN)[0] for i in range(_SHAPE[0])]
    )
    width = 2.0 * math.pi / SKY_AZIMUTH_BINS
    phi = np.concatenate(
        [
            _gauss(max((k - 0.5) * width, 0.0), min((k + 0.5) * width, math.pi), POINTS_PER_BIN)[0]
            for k in range(SKY_AZIMUTH_BINS // 2 + 1)
        ]
    )
    zenith = np.concatenate([[0.0], np.sort(np.degrees(np.arccos(mu)))])
    return zenith, np.degrees(phi)


_ZENITH_NODES, _AZIMUTH_NODES = _mirror_nodes()
#: Zenith angles of the rows of ``mirror_samples``, degrees, increasing: the zenith, then the
#: points of the bins.
MIRROR_ZENITH_DEG: tuple[float, ...] = tuple(float(v) for v in _ZENITH_NODES)
#: Azimuths from the sun of the columns of ``mirror_samples``, degrees, increasing, in [0, 180].
MIRROR_AZIMUTH_DEG: tuple[float, ...] = tuple(float(v) for v in _AZIMUTH_NODES)
_MIRROR_SHAPE = (len(MIRROR_ZENITH_DEG), len(MIRROR_AZIMUTH_DEG))


#: steps from the lower node of a cell of mirror samples to its four corners
_CORNERS = (0, 1, _AZIMUTH_NODES.size, _AZIMUTH_NODES.size + 1)


def _interval(nodes: FloatArray, values: FloatArray) -> tuple[NDArray[np.int64], FloatArray]:
    """The interval of each value among ``nodes`` and its share of the upper node, held at the
    ends."""
    low = np.clip(np.searchsorted(nodes, values, side="right") - 1, 0, nodes.size - 2)
    part = np.clip((values - nodes[low]) / (nodes[low + 1] - nodes[low]), 0.0, 1.0)
    return low, part


def _node_weights(
    nodes: FloatArray, top: float, weight: Callable[[FloatArray], FloatArray]
) -> FloatArray:
    """The integral of ``weight`` times each node's share of the interpolation, from 0 to
    ``top`` (radians) with the value held beyond the last nodes."""
    edges = np.concatenate([[0.0], nodes[(nodes > 0.0) & (nodes < top)], [top]])
    total = np.zeros(nodes.size)
    for low, high in itertools.pairwise(edges):
        x, w = _gauss(low, high, 4)
        i, u = _interval(nodes, x)
        np.add.at(total, i, w * weight(x) * (1.0 - u))
        np.add.at(total, i + 1, w * weight(x) * u)
    return total


#: ``zenith @ samples @ azimuth`` is the horizontal irradiance of samples read as a sky, sr
_ZENITH_IRRADIANCE = _node_weights(
    np.radians(_ZENITH_NODES), math.pi / 2.0, lambda z: np.cos(z) * np.sin(z)
)
_AZIMUTH_IRRADIANCE = 2.0 * _node_weights(np.radians(_AZIMUTH_NODES), math.pi, np.ones_like)
#: How far the irradiance of a basis's samples may lie from that of its bins, as a share of the
#: latter. Solved skies agree to about 1 % and to 18 % at the sharpest forward peak the solver
#: takes (asymmetry 0.95, sun overhead); samples of another scale are off by far more.
IRRADIANCE_TOLERANCE = 0.5


def _check_irradiance(samples: NDArray[np.float32], factor: float) -> None:
    table = samples.reshape(_MIRROR_SHAPE)
    implied = float(_ZENITH_IRRADIANCE @ table @ _AZIMUTH_IRRADIANCE)
    if abs(implied - factor) > IRRADIANCE_TOLERANCE * factor:
        raise InvalidSkyBasisSpecError(
            f"mirror_samples carry a horizontal irradiance factor of {implied:.4g} sr and the "
            f"radiance bins {factor:.4g} sr: they must agree within "
            f"{IRRADIANCE_TOLERANCE:.0%}, so scale the samples as the bins are"
        )


def sky_bin_indices(
    zenith_deg: ArrayLike, azimuth_deg: ArrayLike, solar_azimuth_deg: float
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The zenith and azimuth bin of each direction (arguments broadcast).

    Args:
        zenith_deg: zenith angle the light comes from, degrees, finite, in [0, 90].
        azimuth_deg: its azimuth, degrees clockwise from north, finite.
        solar_azimuth_deg: azimuth towards the sun, degrees.

    Raises:
        InvalidGeometryError: a zenith outside [0, 90] or a non-finite angle.
    """
    zenith = np.asarray(zenith_deg, dtype=np.float64)
    azimuth = np.asarray(azimuth_deg, dtype=np.float64)
    if not (np.isfinite(zenith).all() and np.isfinite(azimuth).all()):
        raise InvalidGeometryError("zenith_deg and azimuth_deg must be finite")
    if ((zenith < 0.0) | (zenith > 90.0)).any():
        raise InvalidGeometryError("zenith_deg must be in [0, 90] for an upper-hemisphere basis")
    zenith, azimuth = np.broadcast_arrays(zenith, azimuth)
    i = np.clip(np.searchsorted(SKY_ZENITH_EDGES_DEG, zenith, side="right") - 1, 0, _SHAPE[0] - 1)
    turned = np.mod(azimuth - solar_azimuth_deg + 0.5 * _AZIMUTH_WIDTH_DEG, 360.0)
    k = np.floor(turned / _AZIMUTH_WIDTH_DEG).astype(np.int64) % SKY_AZIMUTH_BINS
    return np.asarray(i, dtype=np.int64), np.asarray(k, dtype=np.int64)


def sky_bin_irradiance_factors() -> FloatArray:
    """``integral over each bin of cos(zenith) d(omega)``, sr, shape ``(13, 36)``; sums to pi."""
    cos2 = np.cos(np.radians(SKY_ZENITH_EDGES_DEG)) ** 2
    per_ring = 0.5 * (cos2[:-1] - cos2[1:]) * math.radians(_AZIMUTH_WIDTH_DEG)
    return np.repeat(per_ring[:, np.newaxis], SKY_AZIMUTH_BINS, axis=1)


@dataclass(frozen=True, slots=True)
class TabulatedSky:
    """One tabulated sky shape (format in the module docstring), registered as
    ``"tabulated-sky"``.

    Attributes:
        solar_azimuth_deg: azimuth towards the sun, degrees, in [0, 360): the origin of the
            table's azimuth.
        radiance: 13 rows (zenith) of 36 values (azimuth from the sun), finite and >= 0.
        mirror_samples: ``None``, or the sky at the mirror nodes, ``len(MIRROR_ZENITH_DEG)`` by
            ``len(MIRROR_AZIMUTH_DEG)`` finite values >= 0, scaled as ``radiance``; kept as
            little-endian ``float32`` bytes (an array of that shape is taken too).
        ground_lit: the shape is one of the sky the ground lights (the atmosphere physics
            note). It has no part in choosing where a renderer looks for the sky.

    Raises:
        InvalidSkyBasisSpecError: a table of the wrong shape or with a value out of range.
    """

    solar_azimuth_deg: float
    radiance: tuple[tuple[float, ...], ...]
    mirror_samples: bytes | FloatArray | None = None
    ground_lit: bool = False

    def __post_init__(self) -> None:
        azimuth = real_scalar(
            "solar_azimuth_deg",
            self.solar_azimuth_deg,
            lo=0.0,
            hi=360.0,
            lo_inclusive=True,
            hi_inclusive=False,
            error=InvalidSkyBasisSpecError,
        )
        try:
            table = np.array(self.radiance, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InvalidSkyBasisSpecError(f"radiance must be a table of numbers: {exc}") from exc
        if table.shape != _SHAPE or not (np.isfinite(table).all() and (table >= 0.0).all()):
            raise InvalidSkyBasisSpecError(
                f"radiance must be {_SHAPE[0]} rows of {_SHAPE[1]} finite values >= 0"
            )
        if not isinstance(self.ground_lit, bool):
            raise InvalidSkyBasisSpecError("ground_lit must be true or false")
        object.__setattr__(self, "solar_azimuth_deg", azimuth)
        object.__setattr__(self, "radiance", tuple(tuple(row) for row in table.tolist()))
        if self.mirror_samples is not None:
            object.__setattr__(self, "mirror_samples", _sample_bytes(self.mirror_samples))
            _check_irradiance(self._mirror_table(), self.horizontal_irradiance_factor)

    @property
    def name(self) -> str:
        """``"tabulated-sky"``."""
        return "tabulated-sky"

    @property
    def table(self) -> FloatArray:
        """``radiance`` as an array, shape ``(13, 36)``."""
        return np.array(self.radiance, dtype=np.float64)

    @property
    def horizontal_irradiance_factor(self) -> float:
        """``integral over the upper hemisphere of shape * cos(zenith)``, sr (exact)."""
        return float(np.sum(self.table * sky_bin_irradiance_factors()))

    def to_spec(self) -> dict[str, Any]:
        """``solar_azimuth_deg``, ``zenith_edges_deg`` and the ``radiance`` rows; with mirror
        samples also ``mirror_samples``, their bytes in base64."""
        spec: dict[str, Any] = {
            "solar_azimuth_deg": self.solar_azimuth_deg,
            "zenith_edges_deg": list(SKY_ZENITH_EDGES_DEG),
            "radiance": [list(row) for row in self.radiance],
        }
        if self.mirror_samples is not None:
            assert isinstance(self.mirror_samples, bytes)  # noqa: S101 - __post_init__
            spec["mirror_samples"] = base64.b64encode(self.mirror_samples).decode("ascii")
        if self.ground_lit:
            spec["ground_lit"] = True
        return spec

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """The value of the bin holding each direction (arguments broadcast).

        Raises:
            InvalidGeometryError: as :func:`sky_bin_indices`.
        """
        i, k = sky_bin_indices(zenith_deg, azimuth_deg, self.solar_azimuth_deg)
        return np.asarray(self.table[i, k], dtype=np.float64)

    def evaluate_mirror(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        """The radiance a mirror shows from each direction (arguments broadcast): the mirror
        samples, linear in zenith angle and azimuth; :meth:`evaluate` without samples.

        Raises:
            InvalidGeometryError: as :func:`sky_bin_indices`.
        """
        if self.mirror_samples is None:
            return self.evaluate(zenith_deg, azimuth_deg)
        base, weights = _mirror_corners(zenith_deg, azimuth_deg, self.solar_azimuth_deg)
        table = self._mirror_table()
        values = sum(table[base + step] * w for step, w in zip(_CORNERS, weights, strict=True))
        return np.asarray(values, dtype=np.float64)

    def _mirror_table(self) -> NDArray[np.float32]:
        """The mirror samples, zenith by azimuth, as one row."""
        assert isinstance(self.mirror_samples, bytes)  # noqa: S101 - __post_init__
        return np.frombuffer(self.mirror_samples, dtype="<f4")


def _mirror_corners(
    zenith_deg: ArrayLike, azimuth_deg: ArrayLike, solar_azimuth_deg: float
) -> tuple[NDArray[np.int64], tuple[FloatArray, ...]]:
    """Where each direction lies among the mirror samples: the flat index of the node below it
    in zenith and azimuth, and the weight of that node and of the three at :data:`_CORNERS`."""
    zenith = np.asarray(zenith_deg, dtype=np.float64)
    azimuth = np.asarray(azimuth_deg, dtype=np.float64)
    if not (np.isfinite(zenith).all() and np.isfinite(azimuth).all()):
        raise InvalidGeometryError("zenith_deg and azimuth_deg must be finite")
    if ((zenith < 0.0) | (zenith > 90.0)).any():
        raise InvalidGeometryError("zenith_deg must be in [0, 90] for an upper-hemisphere basis")
    zenith, azimuth = np.broadcast_arrays(zenith, azimuth)
    from_sun = np.abs(np.mod(azimuth - solar_azimuth_deg + 180.0, 360.0) - 180.0)
    i, u = _interval(_ZENITH_NODES, zenith)
    k, v = _interval(_AZIMUTH_NODES, from_sun)
    weights = ((1.0 - u) * (1.0 - v), (1.0 - u) * v, u * (1.0 - v), u * v)
    return i * _AZIMUTH_NODES.size + k, weights


class MirrorLookup:
    """:meth:`TabulatedSky.evaluate_mirror` of several bases at once: a direction is found
    among the samples once for all of them, which a render does for every reflected ray."""

    def __init__(self, bases: Sequence[SkyBasis]) -> None:
        sampled: dict[float, list[tuple[int, TabulatedSky]]] = {}
        for j, basis in enumerate(bases):
            if isinstance(basis, TabulatedSky) and basis.mirror_samples is not None:
                sampled.setdefault(basis.solar_azimuth_deg, []).append((j, basis))
        #: the numbers of the bases that have samples; the others answer with ``evaluate``
        self.columns: tuple[int, ...] = tuple(j for group in sampled.values() for j, _ in group)
        self._groups = [
            (azimuth, [j for j, _ in group], np.stack([b._mirror_table() for _, b in group], 1))
            for azimuth, group in sampled.items()
        ]

    def fill(
        self,
        out: NDArray[np.float32],
        rows: NDArray[np.int64],
        zenith_deg: FloatArray,
        azimuth_deg: FloatArray,
    ) -> None:
        """Write into ``out[rows]`` the columns :attr:`columns` for the directions of those
        rows (arguments and units as :meth:`TabulatedSky.evaluate_mirror`)."""
        for solar_azimuth_deg, columns, table in self._groups:
            base, weights = _mirror_corners(zenith_deg, azimuth_deg, solar_azimuth_deg)
            values = sum(
                table.take(base + step, axis=0) * w[:, None]
                for step, w in zip(_CORNERS, weights, strict=True)
            )
            out[rows[:, None], columns] = values


def provenance_spec(basis: SkyBasis) -> dict[str, Any]:
    """``basis.to_spec()`` with its mirror samples, tens of kilobytes a shape, replaced by their
    SHA-256 (of the float32 bytes, not of their base64 text), for a run's record."""
    spec = basis.to_spec()
    if "mirror_samples" in spec:
        digest = hashlib.sha256(base64.b64decode(spec["mirror_samples"])).hexdigest()
        spec["mirror_samples"] = f"sha256:{digest}"
    return spec


def _sample_bytes(samples: object) -> bytes:
    """``mirror_samples`` as its bytes, checked."""
    count = _MIRROR_SHAPE[0] * _MIRROR_SHAPE[1]
    message = (
        f"mirror_samples must be {_MIRROR_SHAPE[0]} rows of {_MIRROR_SHAPE[1]} finite values "
        ">= 0 (or their little-endian float32 bytes)"
    )
    try:
        if isinstance(samples, bytes):
            values = np.frombuffer(samples, dtype="<f4")
        else:
            if np.iscomplexobj(np.asarray(samples)):
                raise InvalidSkyBasisSpecError(message)
            table = np.asarray(samples, dtype=np.float64)
            if table.shape != _MIRROR_SHAPE:
                raise InvalidSkyBasisSpecError(message)
            values = table.astype("<f4").ravel()
    except (TypeError, ValueError) as exc:
        raise InvalidSkyBasisSpecError(message) from exc
    if values.size != count or not (np.isfinite(values).all() and (values >= 0.0).all()):
        raise InvalidSkyBasisSpecError(message)
    return values.tobytes()


def _factory(spec: dict[str, Any]) -> SkyBasis:
    required = {"solar_azimuth_deg", "zenith_edges_deg", "radiance"}
    if not required <= set(spec) <= required | {"mirror_samples", "ground_lit"} or spec[
        "zenith_edges_deg"
    ] != list(SKY_ZENITH_EDGES_DEG):
        raise InvalidSkyBasisSpecError(
            "a tabulated-sky spec has solar_azimuth_deg, radiance, zenith_edges_deg = "
            f"{list(SKY_ZENITH_EDGES_DEG)} and, optionally, mirror_samples (base64) and "
            "ground_lit (true)"
        )
    samples = None
    if "mirror_samples" in spec:
        try:
            samples = base64.b64decode(spec["mirror_samples"], validate=True)
        except (TypeError, ValueError, binascii.Error) as exc:
            raise InvalidSkyBasisSpecError(f"mirror_samples must be base64: {exc}") from exc
    return TabulatedSky(
        spec["solar_azimuth_deg"], spec["radiance"], samples, spec.get("ground_lit", False)
    )


register_sky_basis("tabulated-sky", _factory)
