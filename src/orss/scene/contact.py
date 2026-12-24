"""What of a scattered copy touches the ground: its outline below :data:`CONTACT_HEIGHT_M`.

``on`` and ``not_on`` judge this, not the whole copy: a crown may reach over a path, a car
may not. This module imports nothing heavy until a mesh's vertices are given.
"""

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = ["CONTACT_HEIGHT_M", "Contact", "MeshExtent"]

CONTACT_HEIGHT_M = 0.5
"""What lies below this height above a copy's lowest point stands on the ground, metres."""

type _Corner = tuple[float, float, float]


class Contact:
    """The ground outline of a mesh at any scale, from one pass over its vertices.

    The vertices are sorted by height, and the bounding rectangle of the lowest ``k`` of them
    is kept for every ``k``, so a copy of any scale is a binary search.
    """

    def __init__(self, vertices: "NDArray[np.float64]") -> None:
        import numpy as np

        points = vertices[np.argsort(vertices[:, 2], kind="stable")]
        self._heights = points[:, 2] - points[0, 2]
        self._low = np.minimum.accumulate(points[:, :2], axis=0)
        self._high = np.maximum.accumulate(points[:, :2], axis=0)
        self.digest = hashlib.sha256(points.astype(np.float64).tobytes()).hexdigest()

    def box(self, scale: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Lowest and highest corner, in the mesh's own unscaled frame, of the vertices less
        than :data:`CONTACT_HEIGHT_M` above the lowest one once the mesh is ``scale`` times
        its size."""
        count = max(int(self._heights.searchsorted(CONTACT_HEIGHT_M / scale)), 1)
        low, high = self._low[count - 1], self._high[count - 1]
        return (float(low[0]), float(low[1])), (float(high[0]), float(high[1]))


class MeshExtent(tuple[_Corner, _Corner]):
    """A mesh's bounding box ``(low, high)``, with its :class:`Contact` where it was read."""

    contact: Contact | None

    def __new__(cls, box: tuple[_Corner, _Corner], contact: Contact | None = None) -> "MeshExtent":
        self = super().__new__(cls, box)
        self.contact = contact
        return self

    def __getnewargs__(self) -> tuple[tuple[_Corner, _Corner], Contact | None]:
        return (self[0], self[1]), self.contact
