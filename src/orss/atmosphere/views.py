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
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from orss.atmosphere.model import SunViewGeometry
from orss.errors import InvalidGeometryError

__all__ = [
    "ALL_VIEW_NODES",
    "RELATIVE_AZIMUTHS_DEG",
    "VIEW_LATTICE_VERSION",
    "VIEW_ZENITHS_DEG",
    "ViewNode",
    "view_nodes",
]

#: Changes with the lattice or with how its values are evaluated: part of a node's cache key.
VIEW_LATTICE_VERSION = 1
#: View zenith angles of the lattice, degrees.
VIEW_ZENITHS_DEG: tuple[float, ...] = tuple(5.0 * i for i in range(16))
#: Relative azimuths of the lattice, degrees.
RELATIVE_AZIMUTHS_DEG: tuple[float, ...] = tuple(30.0 * i for i in range(7))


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
