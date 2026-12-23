"""The lattice of view directions that atmosphere tables are formed at (ADR-0005).

A wide frame sees each pixel from its own direction. The two discrete-ordinates solves at a
wavelength do not depend on the view, so their result is evaluated at a fixed lattice of view
zenith and relative azimuth: a :class:`ViewNode` is one point of it, and
``DiscreteOrdinatesBackend.compute_views`` returns ordinary tables for the nodes asked for.

The lattice is global, never fitted to a frame, so what a pixel gets does not depend on how the
image is cropped. The *relative azimuth* is ``view_azimuth_deg - solar_azimuth_deg``: 0 with the
sensor on the sun's side of the pixel (looking away from the sun), 180 looking towards it. The
atmosphere is symmetric about the principal plane, so 0 to 180 degrees covers every azimuth.
The last zenith, 75 degrees, lies beyond the 70 the backend accepts for a single view: it is
there to support interpolation up to 70 and is not to be used on its own.

Between the nodes (:func:`view_stencil`, :func:`interpolate_tables`) the interpolation is a
cubic Hermite in view zenith and in relative azimuth, four nodes each way, with slopes from the
parabola through a node and its neighbours; on equal spacing that is Catmull-Rom (R. G. Keys,
"Cubic convolution interpolation for digital image processing", IEEE Trans. ASSP 29, 1153,
1981). It passes through the nodes and its first derivative is continuous. Below zenith 0 the
stencil continues at the azimuth 180 degrees away (the same great circle through nadir), and
beyond relative azimuth 0 and 180 it is mirrored about the principal plane. The azimuths at 7.5
and 172.5 degrees are there for the path radiance on the side away from the sun; each has its
mirror, so that the turn through nadir lands on nodes.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere._common import real_scalar
from orss.atmosphere.analytic import MAX_ZENITH_DEG
from orss.atmosphere.model import AtmosphereTables, LineProducts, SunViewGeometry
from orss.errors import InvalidGeometryError, OutsideAnalyticValidityError

__all__ = [
    "ALL_VIEW_NODES",
    "INTERPOLATED_NOTE",
    "RELATIVE_AZIMUTHS_DEG",
    "VIEW_LATTICE_VERSION",
    "VIEW_ZENITHS_DEG",
    "ViewNode",
    "interpolate_tables",
    "view_nodes",
    "view_stencil",
]

FloatArray = NDArray[np.float64]

#: Changes with the lattice or with how its values are evaluated: part of a node's cache key.
VIEW_LATTICE_VERSION = 3
#: Added to the ``approximation`` of interpolated tables.
INTERPOLATED_NOTE = (
    "view interpolated between the nodes of a lattice of views (path radiance within 0.5 "
    "percent of a direct solution to view zenith 70, without gas lines)"
)
#: A view zenith or azimuth this close to a node's, degrees, is that node's.
_AT_NODE = 1e-9
#: View zenith angles of the lattice, degrees.
VIEW_ZENITHS_DEG: tuple[float, ...] = tuple(5.0 * i for i in range(16))
#: Relative azimuths of the lattice, degrees.
RELATIVE_AZIMUTHS_DEG: tuple[float, ...] = (
    0.0,
    7.5,
    *(15.0 * i for i in range(1, 12)),
    172.5,
    180.0,
)


@dataclass(frozen=True, order=True)
class ViewNode:
    """A point of the lattice, by its indices into :data:`VIEW_ZENITHS_DEG` and
    :data:`RELATIVE_AZIMUTHS_DEG`.

    Raises:
        InvalidGeometryError: an index that is not an integer inside the lattice.
    """

    zenith_index: int
    azimuth_index: int

    def __post_init__(self) -> None:
        for name, size in (
            ("zenith_index", len(VIEW_ZENITHS_DEG)),
            ("azimuth_index", len(RELATIVE_AZIMUTHS_DEG)),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < size:
                raise InvalidGeometryError(
                    f"{name} must be an integer from 0 to {size - 1}, got {value!r}"
                )

    @property
    def view_zenith_deg(self) -> float:
        """View zenith angle, degrees."""
        return VIEW_ZENITHS_DEG[self.zenith_index]

    @property
    def relative_azimuth_deg(self) -> float:
        """``view_azimuth_deg - solar_azimuth_deg``, degrees, 0 to 180."""
        return RELATIVE_AZIMUTHS_DEG[self.azimuth_index]

    def geometry(self, base: SunViewGeometry) -> SunViewGeometry:
        """``base`` seen from this node: its sun, distance and sensor height, this view."""
        return SunViewGeometry(
            solar_zenith_deg=base.solar_zenith_deg,
            solar_azimuth_deg=base.solar_azimuth_deg,
            view_zenith_deg=self.view_zenith_deg,
            view_azimuth_deg=(base.solar_azimuth_deg + self.relative_azimuth_deg) % 360.0,
            earth_sun_distance_au=base.earth_sun_distance_au,
            sensor_altitude_m=base.sensor_altitude_m,
        )


#: Every node, ordered by zenith, then azimuth.
ALL_VIEW_NODES: tuple[ViewNode, ...] = tuple(
    ViewNode(i, j) for i in range(len(VIEW_ZENITHS_DEG)) for j in range(len(RELATIVE_AZIMUTHS_DEG))
)


def view_nodes(nodes: Iterable[ViewNode]) -> tuple[ViewNode, ...]:
    """``nodes`` without repeats, in lattice order.

    Raises:
        InvalidGeometryError: no node, or something that is not a :class:`ViewNode`.
    """
    given = tuple(nodes)
    if not given or not all(isinstance(node, ViewNode) for node in given):
        raise InvalidGeometryError("nodes must be at least one ViewNode")
    return tuple(sorted(set(given)))


def _cubic(t: float, before: float, step: float, after: float) -> tuple[float, ...]:
    """Weights of four nodes for a point at ``t`` in [0, 1] between the middle two, which are
    ``step`` apart, the outer ones ``before`` and ``after`` further: a cubic Hermite whose slope
    at a middle node is that of the parabola through it and its neighbours. On equal spacing
    this is Keys' cubic convolution (a = -1/2); it reproduces parabolas on any spacing."""
    t2, t3 = t * t, t * t * t
    value_1, value_2 = 2.0 * t3 - 3.0 * t2 + 1.0, -2.0 * t3 + 3.0 * t2
    slope_1 = (t3 - 2.0 * t2 + t) / (before + step)
    slope_2 = (t3 - t2) / (step + after)
    return (
        -slope_1 * step**2 / before,
        value_1 + slope_1 * (step**2 / before - before) - slope_2 * after,
        value_2 + slope_1 * before + slope_2 * (after - step**2 / after),
        slope_2 * step**2 / after,
    )


def _azimuth_deg(j: int) -> float:
    """The azimuth of node ``j``, continued by mirroring beyond 0 and 180 degrees."""
    last = len(RELATIVE_AZIMUTHS_DEG) - 1
    if j < 0:
        return -RELATIVE_AZIMUTHS_DEG[-j]
    return 360.0 - RELATIVE_AZIMUTHS_DEG[2 * last - j] if j > last else RELATIVE_AZIMUTHS_DEG[j]


def view_stencil(
    view_zenith_deg: float, relative_azimuth_deg: float
) -> tuple[tuple[ViewNode, float], ...]:
    """The nodes a view is interpolated from, with their weights.

    Args:
        view_zenith_deg: in [0, 70], degrees.
        relative_azimuth_deg: ``view_azimuth_deg - solar_azimuth_deg``, degrees, any finite
            value; it is folded into [0, 180].

    Returns:
        ``(node, weight)`` in lattice order, only nodes of non-zero weight; the weights sum
        to 1 and some are negative. At a node, that node alone. At zenith 0 the first
        azimuth node alone: every azimuth is the same direction there.

    Raises:
        OutsideAnalyticValidityError: a zenith above 70 degrees.
        InvalidGeometryError: a value that is not a finite real number, or a negative zenith.
    """
    zenith = real_scalar(
        "view_zenith_deg",
        view_zenith_deg,
        lo=0.0,
        hi=90.0,
        lo_inclusive=True,
        hi_inclusive=False,
        error=InvalidGeometryError,
    )
    azimuth = real_scalar(
        "relative_azimuth_deg",
        relative_azimuth_deg,
        lo=None,
        hi=None,
        lo_inclusive=True,
        hi_inclusive=True,
        error=InvalidGeometryError,
    )
    if zenith > MAX_ZENITH_DEG:
        raise OutsideAnalyticValidityError(
            f"view_zenith_deg must be at most {MAX_ZENITH_DEG:g} degrees, got {zenith!r}"
        )
    if zenith == 0.0:
        return ((ViewNode(0, 0), 1.0),)
    azimuth = abs((azimuth + 180.0) % 360.0 - 180.0)
    last_j = len(RELATIVE_AZIMUTHS_DEG) - 1
    step = VIEW_ZENITHS_DEG[1]
    # rounding must not bring in neighbours with weights of 1e-17
    zenith, azimuth = (
        next((n for n in nodes if abs(x - n) < _AT_NODE), x)
        for x, nodes in ((zenith, VIEW_ZENITHS_DEG), (azimuth, RELATIVE_AZIMUTHS_DEG))
    )
    k = int(zenith // step)
    m = min(bisect.bisect_right(RELATIVE_AZIMUTHS_DEG, azimuth) - 1, last_j - 1)
    before, low, high, after = (_azimuth_deg(m + q) for q in (-1, 0, 1, 2))
    in_zenith = _cubic(zenith / step - k, 1.0, 1.0, 1.0)
    in_azimuth = _cubic((azimuth - low) / (high - low), low - before, high - low, after - high)
    weights: dict[ViewNode, float] = {}
    for p, weight_i in enumerate(in_zenith):
        for q, weight_j in enumerate(in_azimuth):
            weight = weight_i * weight_j
            if weight == 0.0:
                continue
            i, j = k + p - 1, m + q - 1
            j = -j if j < 0 else 2 * last_j - j if j > last_j else j
            if i < 0:  # through nadir
                i, j = -i, last_j - j
            node = ViewNode(i, j)
            weights[node] = weights.get(node, 0.0) + weight
    return tuple(sorted((node, w) for node, w in weights.items() if w != 0.0))


def _blend(stack: FloatArray, weights: FloatArray) -> FloatArray:
    """``(node, ...)`` values, none negative, combined: the weighted mean of their logarithms
    where all are positive, else of the values, never below zero."""
    positive = np.all(stack > 0.0, axis=0)
    logs = np.log(np.where(positive, stack, 1.0))
    geometric = np.exp(np.tensordot(weights, logs, axes=1))
    linear = np.maximum(np.tensordot(weights, stack, axes=1), 0.0)
    return np.asarray(np.where(positive, geometric, linear), dtype=np.float64)


def _check_alike(
    node: ViewNode,
    tables: AtmosphereTables,
    first_node: ViewNode,
    first: AtmosphereTables,
    view: SunViewGeometry,
) -> None:
    """Refuse tables that differ from those of the first node in more than the view."""

    def made_of(t: AtmosphereTables) -> tuple[tuple[str, object], ...]:
        return (
            ("state", t.state),
            ("grid", t.grid),
            ("backend_name", t.backend_name),
            ("backend_version", t.backend_version),
            ("solar_label", t.solar_label),
            ("sky_bases", t._basis_keys),
            ("line_products", t.line_products is not None),
        )

    for (name, value), (_, expected) in zip(made_of(tables), made_of(first), strict=True):
        if value != expected:
            raise InvalidGeometryError(
                f"the tables of {node} and of {first_node} differ in {name}; take all nodes "
                "from compute_views of one backend, atmosphere and grid"
            )
    if tables.geometry != node.geometry(view):
        raise InvalidGeometryError(
            f"the geometry of the tables given for {node} is not that node's for this sun and "
            f"sensor height: {tables.geometry}"
        )


def interpolate_tables(
    nodes: Mapping[ViewNode, AtmosphereTables],
    view_zenith_deg: float,
    view_azimuth_deg: float,
) -> AtmosphereTables:
    """Tables for a view between the nodes of the lattice (:func:`view_stencil`).

    Each quantity that depends on the view is interpolated in a form that varies little with it,
    then returned to its own form:

    * ``T_up``: the vertical depth ``-mu ln T`` (``mu`` the cosine of the view zenith), exact
      for a wavelength without gas lines. At most 1.
    * path radiance, ``t_d``, and with gases the adjacency and diffuse coupling products:
      their logarithm. ``T_up + t_d`` at most 1.
    * the two-way products and the direct coupling products: the logarithm of their ratio to
      ``T_up``, times the ``T_up`` above. Never more than the un-attenuated value.

    Where a value of the stencil is zero (an opaque band) the values themselves are combined,
    and are kept at zero or more. Irradiances, sky and spherical albedo do not depend on the
    view. The error against a direct solution is stated in ``docs/science/physics/atmosphere.md``,
    "Many views from one solve".

    Args:
        nodes: tables by node, from one ``compute_views`` call or several of the same
            atmosphere, sun, sensor height and grid; at least those of the view's stencil.
        view_zenith_deg: in [0, 70], degrees.
        view_azimuth_deg: from the scene towards the sensor, clockwise from north, degrees.

    Returns:
        Tables with that view as their geometry; their ``approximation`` says that they are
        interpolated (:data:`INTERPOLATED_NOTE`).

    Raises:
        InvalidGeometryError: ``nodes`` is not a mapping of nodes to tables, a node of the
            stencil is missing, the tables differ in more than the view (the field is named),
            or a bad angle.
        OutsideAnalyticValidityError: a zenith above 70 degrees.
    """
    if not isinstance(nodes, Mapping):
        raise InvalidGeometryError(
            f"nodes must be a mapping of ViewNode to tables, got {type(nodes).__name__}"
        )
    if not nodes or not all(isinstance(t, AtmosphereTables) for t in nodes.values()):
        raise InvalidGeometryError("nodes must hold the tables of the view's stencil")
    view_azimuth_deg = real_scalar(
        "view_azimuth_deg",
        view_azimuth_deg,
        lo=None,
        hi=None,
        lo_inclusive=True,
        hi_inclusive=True,
        error=InvalidGeometryError,
    )
    some = next(iter(nodes.values()))
    sun = some.geometry.solar_azimuth_deg
    stencil = view_stencil(view_zenith_deg, view_azimuth_deg - sun)
    missing = [node for node, _ in stencil if node not in nodes]
    if missing:
        raise InvalidGeometryError(f"the view needs the tables of {missing}")
    used = [nodes[node] for node, _ in stencil]
    first = used[0]
    azimuth = view_azimuth_deg % 360.0
    view = SunViewGeometry(
        solar_zenith_deg=first.geometry.solar_zenith_deg,
        solar_azimuth_deg=sun,
        view_zenith_deg=view_zenith_deg,
        # the remainder of -1e-15 is 360.0 in floating point
        view_azimuth_deg=azimuth if azimuth < 360.0 else 0.0,
        earth_sun_distance_au=first.geometry.earth_sun_distance_au,
        sensor_altitude_m=first.geometry.sensor_altitude_m,
    )
    for (node, _), tables in zip(stencil, used, strict=True):
        _check_alike(node, tables, stencil[0][0], first, view)
    weights = np.array([weight for _, weight in stencil])
    mu_nodes = np.array([t.geometry.cos_view_zenith for t in used])
    mu = view.cos_view_zenith

    def blend(get: Callable[[AtmosphereTables], FloatArray]) -> FloatArray:
        return _blend(np.stack([get(t) for t in used]), weights)

    up = np.stack([t.transmittance_up for t in used])
    seen = up > 0.0
    depth = -mu_nodes[:, np.newaxis] * np.log(np.where(seen, up, 1.0))
    through = np.exp(-np.maximum(np.tensordot(weights, depth, axes=1), 0.0) / mu)
    t_up = np.where(
        np.all(seen, axis=0), through, np.clip(np.tensordot(weights, up, axes=1), 0.0, 1.0)
    )

    def along(get: Callable[[AtmosphereTables], FloatArray]) -> FloatArray:
        """A product that carries ``T_up``: its ratio to it is blended."""
        values = np.stack([get(t) for t in used])
        shape = (len(used),) + (1,) * (values.ndim - 2) + (up.shape[-1],)
        below = up.reshape(shape)
        ratio = np.divide(values, below, out=np.zeros_like(values), where=below > 0.0)
        return np.asarray(_blend(ratio, weights) * t_up, dtype=np.float64)

    two_direct = np.minimum(
        along(lambda t: t.two_way_direct_w_m2_nm), first.direct_irradiance_normal_w_m2_nm
    )
    two_sky = np.minimum(
        along(lambda t: t.two_way_sky_w_m2_sr_nm), first.sky_radiance_coeff_w_m2_sr_nm
    )
    lines = first.line_products
    if lines is not None:

        def of_lines(t: AtmosphereTables) -> LineProducts:
            assert t.line_products is not None  # noqa: S101 - one backend for all nodes
            return t.line_products

        lines = replace(
            lines,
            adjacent_direct_w_m2_nm=blend(lambda t: of_lines(t).adjacent_direct_w_m2_nm),
            adjacent_sky_w_m2_sr_nm=blend(lambda t: of_lines(t).adjacent_sky_w_m2_sr_nm),
            coupling_direct=along(lambda t: of_lines(t).coupling_direct),
            coupling_diffuse=blend(lambda t: of_lines(t).coupling_diffuse),
        )
    return replace(
        first,
        geometry=view,
        approximation=f"{first.approximation}; {INTERPOLATED_NOTE}",
        transmittance_up=t_up,
        transmittance_up_diffuse=np.minimum(
            blend(lambda t: t.transmittance_up_diffuse), 1.0 - t_up
        ),
        path_radiance_w_m2_sr_nm=blend(lambda t: t.path_radiance_w_m2_sr_nm),
        two_way_direct_w_m2_nm=two_direct,
        two_way_sky_w_m2_sr_nm=two_sky,
        line_products=lines,
    )
