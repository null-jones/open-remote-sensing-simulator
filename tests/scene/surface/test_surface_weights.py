"""WP-1.13a (e): weights lie in [0, 1] and sum to 1 within 1e-12."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orss.scene.surface import blend_weights, layer_weights


@settings(max_examples=60, deadline=None)
@given(
    arrays(
        np.float64,
        st.tuples(st.integers(1, 8), st.integers(1, 20)),
        elements=st.floats(0.0, 1.0),
    )
)
def test_e_layer_weights_are_a_partition(coverages: np.ndarray) -> None:
    weights = layer_weights(coverages)
    assert weights.shape == (coverages.shape[0] + 1, coverages.shape[1])
    assert weights.min() >= 0.0
    assert weights.max() <= 1.0
    np.testing.assert_allclose(weights.sum(axis=0), 1.0, rtol=0, atol=1e-12)


def test_e_layer_weights_follow_the_adr_formula() -> None:
    c1, c2 = 0.6, 0.25
    weights = layer_weights([np.array([c1]), np.array([c2])])
    expected = [(1 - c1) * (1 - c2), c1 * (1 - c2), c2]
    assert weights[:, 0] == pytest.approx(expected, rel=1e-12, abs=0)


def test_e_an_opaque_top_layer_hides_everything() -> None:
    weights = layer_weights(np.array([[0.5], [1.0]]))
    assert weights[:, 0].tolist() == [0.0, 0.0, 1.0]


@pytest.mark.parametrize(("k", "sharpness"), [(1, 2.0), (3, 0.0), (5, 20.0)])
def test_e_blend_weights_are_a_partition(k: int, sharpness: float) -> None:
    points = np.random.default_rng(1).uniform(-1e6, 1e6, (20_000, 2))
    weights = blend_weights(points, k, 11, sharpness=sharpness)
    assert weights.shape == (20_000, k)
    assert weights.min() >= 0.0
    assert weights.max() <= 1.0
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    if sharpness == 0.0:
        np.testing.assert_allclose(weights, 1.0 / k, rtol=0, atol=1e-9)


def test_e_blend_weights_vary_smoothly() -> None:
    """A step of 1 mm changes a weight by little at metre scales."""
    start = np.random.default_rng(2).uniform(0, 100, (5000, 2))
    change = blend_weights(start + np.array([0.001, 0.0]), 3, 5) - blend_weights(start, 3, 5)
    assert np.abs(change).max() < 0.02
