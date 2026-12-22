"""WP-1.14b review: an azimuth a hair below north is north, not 360 degrees."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from orss.services.run.accuracy import _edge_views


def test_the_azimuth_of_a_view_from_a_hair_west_of_north_is_zero() -> None:
    camera = SimpleNamespace(
        rows=2, cols=2, rays=lambda u, v: (None, np.array([1e-17, -0.6, -0.8]))
    )
    azimuths = [azimuth for _, _, azimuth in _edge_views(camera)]  # type: ignore[arg-type]
    assert azimuths == [0.0] * 8
