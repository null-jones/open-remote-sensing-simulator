"""The smooth surface between elevation posts (WP-2.9b-6), against a cosine hill."""

import math
from dataclasses import replace

import numpy as np
import pytest
from tests.render.test_terrain_render import terrain_of

from orss.errors import InvalidGeoValueError, TerrainError
from orss.geo import TerrainSurface, refine_terrain

#: posts 30 m apart, hills 600 m from crest to crest, 20 m and 12 m high
_D, _L, _A, _B, _N = 30.0, 600.0, 20.0, 12.0, 8
_K = 2 * math.pi / _L
# third and fourth derivatives of A cos(k x) + B cos(k y) along each axis
_M3 = (_A * _K**3, _B * _K**3)
_M4 = (_A * _K**4, _B * _K**4)


def _hill(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _A * np.cos(_K * x) + _B * np.cos(_K * y)


def _surfaces() -> tuple[TerrainSurface, TerrainSurface]:
    posts = terrain_of(_hill, 450, 450, dx=_D, dy=_D)
    return posts, refine_terrain(posts, _N)


def _height_error(surface: TerrainSurface) -> np.ndarray:
    """z of each vertex minus the hill there (z is measured from the origin's height)."""
    x, y, z = np.moveaxis(surface.vertices_m, -1, 0)
    return z - (_hill(x, y) - (_A + _B))


def test_wp29b6_the_smooth_surface_passes_through_every_post() -> None:
    posts, smooth = _surfaces()
    assert smooth.subdivision == _N
    assert smooth.triangle_count == posts.triangle_count * _N**2
    assert np.array_equal(smooth.vertices_m[::_N, ::_N], posts.vertices_m)
    assert smooth.vertices_m.flags.c_contiguous  # flat views of it must not copy


def test_wp29b6_a_cosine_hill_is_reproduced_within_the_derived_error() -> None:
    # Per axis d^3 M3 / 24 + d^4 M4 / 384 (refine_terrain); the two add, because the hill is
    # a sum of a function of x and one of y. 1 mm for the posts' float32-free projection.
    _, smooth = _surfaces()
    bound = sum(_D**3 * m3 / 24 + _D**4 * m4 / 384 for m3, m4 in zip(_M3, _M4, strict=True))
    error = np.abs(_height_error(smooth))
    inner = error[_N:-_N, _N:-_N]
    assert inner.max() <= bound + 1e-3
    assert inner.max() > 0.2 * bound  # the bound is of the right size, not merely large
    assert error.max() <= 2 * bound + 1e-3  # the outermost cells
    # flat facets between the same posts miss by d^2 M2 / 8, many times more
    x = np.linspace(-200.0, 200.0, 401)
    posts, _ = _surfaces()
    facets = posts.height(x, np.zeros_like(x)) - (_hill(x, 0 * x) - (_A + _B))
    assert np.abs(facets).max() > 4 * inner.max()


@pytest.mark.parametrize("axis", [0, 1])
def test_wp29b6_its_curvature_is_within_the_derived_error(axis: int) -> None:
    # |p'' - f''| <= d M3 + d^2 M4 / 12, and the second difference over h = d / 8 adds
    # h^2 M4 / 12. The hill's own curvature is three times the bound.
    _, smooth = _surfaces()
    # along the columns (x) or the rows (y), away from the outermost cells
    line = smooth.vertices_m[smooth.vertices_m.shape[0] // 2 + 3, _N:-_N]
    if axis == 1:
        line = smooth.vertices_m[_N:-_N, smooth.vertices_m.shape[1] // 2 + 3][::-1]
    s, z = line[:, axis], line[:, 2]
    h = float(np.diff(s).mean())
    measured = (z[:-2] - 2 * z[1:-1] + z[2:]) / h**2
    amplitude = (_A, _B)[axis]
    truth = -amplitude * _K**2 * np.cos(_K * s[1:-1])
    bound = _D * _M3[axis] + _D**2 * _M4[axis] / 12 + h**2 * _M4[axis] / 12
    assert bound < 0.4 * amplitude * _K**2
    assert np.abs(measured - truth).max() <= bound + 1e-6


def test_wp29b6_a_quadratic_is_exact_up_to_the_edges() -> None:
    # The kernel with quadratic ghost posts reproduces a quadratic everywhere. A plane proves
    # nothing: x and y are interpolated as z is, so z stays on it whatever the edge rule.
    def bowl(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(2e-3 * x**2 + 1e-3 * y**2)

    posts = terrain_of(bowl, 100, 100, dx=20, dy=20)
    smooth = refine_terrain(posts, 5)
    x, y, z = np.moveaxis(smooth.vertices_m, -1, 0)
    assert z == pytest.approx(bowl(x, y), abs=2e-3)
    np.testing.assert_allclose(np.diff(x, axis=1), 4.0, atol=1e-3)
    np.testing.assert_allclose(np.diff(y, axis=0), -4.0, atol=1e-3)


def test_wp29b6_a_filled_post_stays_marked_between_posts() -> None:
    posts = terrain_of(lambda x, y: 0 * x, 100, 100, dx=20, dy=20)
    filled = posts.filled.copy()
    filled[5, 5] = True
    smooth = refine_terrain(replace(posts, filled=filled), 4)
    at = smooth.vertices_m[20, 20]  # the filled post, and a quarter cell east of it
    assert smooth.is_filled(at[0] + 2.0, at[1] - 1.0)
    assert smooth.is_filled(at[0] - 2.0, at[1] + 1.0)
    # triangles that do not touch the post itself, but lie between it and the next post
    assert smooth.is_filled(at[0] + 12.0, at[1] - 12.0)
    assert not smooth.is_filled(at[0] + 50.0, at[1])


def test_wp29b6_what_cannot_be_refined() -> None:
    posts, smooth = _surfaces()
    assert refine_terrain(posts, 1) is posts
    with pytest.raises(InvalidGeoValueError):
        refine_terrain(posts, 33)
    with pytest.raises(TerrainError, match="as they were read"):
        refine_terrain(smooth, 2)
