"""The comparison of the two tracing loops, shared by the tests of layers and of maps."""

import numpy as np
import pytest
from tests.render.render_helpers import WL
from tests.render.test_rust_loop import agreement, symbols_by_key

from orss.render.renderer import Tile


def assert_same_tiles(python: list[Tile], rust: list[Tile]) -> None:
    """WP-1.16d equality: histories for at least 99.9 % of (pixel, history) pairs within 1e-5
    relative, the truth of each pixel, the surface reflectance and the noise estimate."""
    for a, b in zip(python, rust, strict=True):
        assert agreement(a.histories, b.histories) >= 0.999
        assert symbols_by_key(a.histories) == symbols_by_key(b.histories)
        assert b.vertices_per_path == pytest.approx(a.vertices_per_path, rel=1e-3, abs=0)
        for name in ("material_id", "class_id", "instance_id"):
            assert np.mean(getattr(a.truth, name) == getattr(b.truth, name)) >= 0.999, name
        for name in ("material_abundance", "class_abundance", "shadow_fraction"):
            difference = np.abs(getattr(a.truth, name) - getattr(b.truth, name))
            assert difference.max() <= 1e-6, name
        np.testing.assert_allclose(
            b.surface_reflectance(WL), a.surface_reflectance(WL), rtol=0, atol=1e-6
        )
        assert (a.noise is None) == (b.noise is None)
        if a.noise is not None:
            assert b.noise is not None
            for x, y in ((a.noise.k_dir, b.noise.k_dir), (a.noise.k_sky, b.noise.k_sky)):
                near = np.abs(x - y) <= 1e-5 * np.abs(x) + 1e-9
                assert np.mean(near | (np.isnan(x) & np.isnan(y))) >= 0.999
