"""Fresnel reflectance, panes and angle nodes (WP-1.15a) against separately written forms.

The oracles do not use the library's complex ``g``: the conductor formulae are the real-valued
``a^2 + b^2`` form (Born and Wolf sec. 14.2), the pane is the series of reflections summed term
by term.
"""

from __future__ import annotations

import numpy as np
import pytest

from orss.errors import RenderError
from orss.render.fresnel import (
    ANGLE_NODES,
    fresnel_reflectance,
    node_cosines,
    node_reflectance,
    node_slab,
    node_weights,
    slab_reflectance_transmittance,
)
from orss.render.optical_constants import NAMED_CONSTANTS, named_constants
from orss.scene.smooth import optical_grid

#: both are closed forms in float64; what differs is rounding in a few operations
EXACT = 1e-12


def _oracle(c: np.ndarray, n: float, k: float) -> tuple[np.ndarray, np.ndarray]:
    """(R_s, R_p) in real arithmetic."""
    s2 = 1 - c**2
    x = n**2 - k**2 - s2
    root = np.sqrt(x**2 + 4 * n**2 * k**2)
    a2 = (root + x) / 2
    b2 = (root - x) / 2
    a = np.sqrt(np.maximum(a2, 0))
    r_s = (a2 + b2 - 2 * a * c + c**2) / (a2 + b2 + 2 * a * c + c**2)
    st = s2 / c  # sin theta tan theta
    r_p = r_s * (a2 + b2 - 2 * a * st + st**2) / (a2 + b2 + 2 * a * st + st**2)
    return r_s, r_p


COS = np.cos(np.radians([0.0, 10, 30, 45, 60, 75, 85, 89.9]))


@pytest.mark.parametrize(
    ("n", "k"), [(1.5, 0.0), (2.4, 0.0), (1.4, 9.5), (2.9, 3.1), (0.6, 3.6), (1.3, 0.001)]
)
def test_fresnel_matches_the_real_valued_form(n: float, k: float) -> None:
    r_s, r_p = _oracle(COS, n, k)
    assert fresnel_reflectance(COS, n, k) == pytest.approx((r_s + r_p) / 2, abs=EXACT)


def test_glass_head_on_is_four_per_cent() -> None:
    assert fresnel_reflectance(1.0, 1.5) == pytest.approx(0.04, abs=EXACT)


def test_brewster_angle_has_no_p_reflection() -> None:
    n = 1.5
    cos_b = np.cos(np.arctan(n))
    cos_t = np.sqrt(1 - (1 - cos_b**2) / n**2)
    r_s = ((cos_b - n * cos_t) / (cos_b + n * cos_t)) ** 2
    assert fresnel_reflectance(cos_b, n) == pytest.approx(r_s / 2, abs=EXACT)


def test_grazing_and_no_interface_and_total_reflection() -> None:
    assert fresnel_reflectance(0.0, 1.5) == pytest.approx(1.0, abs=EXACT)
    assert fresnel_reflectance([0.0, 0.3, 1.0], 1.0) == pytest.approx([0, 0, 0], abs=EXACT)
    # from the denser side, beyond the critical angle
    assert fresnel_reflectance(0.2, 1 / 1.5) == pytest.approx(1.0, abs=EXACT)


def test_missing_data_gives_nan_only_there() -> None:
    out = fresnel_reflectance(1.0, [1.5, np.nan], 0.0)
    assert out[0] == pytest.approx(0.04, abs=EXACT)
    assert np.isnan(out[1])
    r, t = slab_reflectance_transmittance(1.0, 500.0, 1.5, [0.0, np.nan], 4.0)
    assert np.isfinite(r[0])
    assert np.isnan(r[1])
    assert np.isnan(t[1])


@pytest.mark.parametrize(
    "call",
    [
        lambda: fresnel_reflectance(1.01, 1.5),
        lambda: fresnel_reflectance(np.nan, 1.5),
        lambda: fresnel_reflectance(1.0, 0.0),
        lambda: fresnel_reflectance(1.0, 1.5, -0.1),
        lambda: fresnel_reflectance(1.0, np.inf),
        lambda: slab_reflectance_transmittance(1.0, 500.0, 0.9, 0.0, 4.0),
        lambda: slab_reflectance_transmittance(1.0, 500.0, 1.5, 0.1, 4.0),
        lambda: slab_reflectance_transmittance(1.0, 0.0, 1.5, 0.0, 4.0),
        lambda: slab_reflectance_transmittance(1.0, 500.0, 1.5, 0.0, -1.0),
        lambda: node_reflectance(np.ones((2, 2)) * 1.5, 0.0),
    ],
)
def test_invalid_input_is_refused(call: object) -> None:
    with pytest.raises(RenderError):
        call()  # type: ignore[operator]


def _series_pane(c: float, n: float, k: float, wavelength_nm: float, d_mm: float):
    """(R, T) by adding the reflections one at a time, each polarisation."""
    cos_t = np.sqrt(1 - (1 - c**2) / n**2)
    through = np.exp(-4 * np.pi * k * d_mm * 1e-3 / (wavelength_nm * 1e-9) / cos_t)
    totals = np.zeros(2)
    for r in _oracle(np.array(c), n, 0.0):
        reflected, inside = float(r), (1 - float(r)) * through
        transmitted = 0.0
        for _ in range(400):
            transmitted += inside * (1 - r)
            inside *= r * through  # off the back face, to the front
            reflected += inside * (1 - r)
            inside *= r * through
        totals += (reflected / 2, transmitted / 2)
    return totals


@pytest.mark.parametrize("cos", [1.0, 0.5, 0.2])
@pytest.mark.parametrize(("k", "d_mm"), [(0.0, 4.0), (4.6e-6, 4.0), (5e-5, 10.0)])
def test_pane_matches_the_summed_reflections(cos: float, k: float, d_mm: float) -> None:
    r, t = slab_reflectance_transmittance(cos, 1000.0, 1.52, k, d_mm)
    # the series converges as r^800: far below rounding here
    assert (float(r), float(t)) == pytest.approx(
        _series_pane(cos, 1.52, k, 1000.0, d_mm), abs=1e-10
    )


def test_pane_energy() -> None:
    cos = np.linspace(0.0, 1.0, 101)
    r, t = slab_reflectance_transmittance(cos, 550.0, 1.52, 0.0, 4.0)
    assert r + t == pytest.approx(np.ones(101), abs=EXACT)
    assert r[-1] == pytest.approx(2 * 0.042579 / (1 + 0.042579), abs=1e-5)  # 2r/(1+r)
    r_a, t_a = slab_reflectance_transmittance(cos, 550.0, 1.52, 1e-5, 4.0)
    assert np.all(r_a + t_a <= 1 + EXACT)
    # exp(-4 pi k d / lambda) = 0.40 head-on: away from grazing much is absorbed
    assert np.all(r_a[30:] + t_a[30:] < 0.9)
    r_0, _ = slab_reflectance_transmittance(cos, 550.0, 1.52, 1e-5, 0.0)
    assert r_0 == pytest.approx(r, abs=EXACT)


def test_nodes_and_weights() -> None:
    nodes = node_cosines()
    assert nodes.shape == (ANGLE_NODES,) == (24,)
    assert nodes[0] == 0
    assert nodes[-1] == 1
    assert np.all(np.diff(nodes) > 0)
    assert nodes[1] == pytest.approx((1 / 23) ** 2.5, rel=1e-12, abs=0)
    cos = np.concatenate([nodes, np.linspace(0, 1, 1001)])
    lower, t = node_weights(cos)
    assert lower.min() == 0
    assert lower.max() == 22
    assert t.min() >= 0
    assert t.max() <= 1
    # linear functions of cos are reproduced: the weights are those of linear interpolation
    assert (1 - t) * nodes[lower] + t * nodes[lower + 1] == pytest.approx(cos, abs=EXACT)
    with pytest.raises(RenderError):
        node_weights(-1e-9)


@pytest.mark.parametrize("name", sorted(NAMED_CONSTANTS))
def test_interpolation_between_nodes_stays_within_the_bound(name: str) -> None:
    """ADR-0004: below 0.004 absolute for every packaged table, at every 5 nm it has from 250
    to 3000 nm and every angle. The largest is stainless steel's, 0.00397 at 2500 nm."""
    wavelength = optical_grid(name)
    n, k = named_constants(name).evaluate(wavelength)
    cos = np.clip(np.cos(np.linspace(0.0, np.pi / 2, 2001)), 0.0, 1.0)
    lower, t = node_weights(cos)

    def read(table: np.ndarray) -> np.ndarray:
        return (1 - t)[:, None] * table[lower] + t[:, None] * table[lower + 1]

    if name.startswith("glass"):
        for thickness_mm in (0.5, 4.0, 5.0, 100.0):
            exact = slab_reflectance_transmittance(cos[:, None], wavelength, n, k, thickness_mm)
            for table, truth in zip(node_slab(wavelength, n, k, thickness_mm), exact, strict=True):
                assert np.max(np.abs(read(table) - truth)) < 0.004
    else:
        r_s, r_p = _oracle(np.maximum(cos, 1e-12)[:, None], n, k)
        assert np.max(np.abs(read(node_reflectance(n, k)) - (r_s + r_p) / 2)) < 0.004


def test_node_spectra_have_one_row_a_node() -> None:
    table = node_reflectance([1.4, 2.7, np.nan], [5.0, 8.4, 8.0])
    assert table.shape == (24, 3)
    assert np.isnan(table[:, 2]).all()
    assert table[-1, 0] == pytest.approx((0.4**2 + 25) / (2.4**2 + 25), abs=EXACT)
    r, t = node_slab([500.0, 1000.0], 1.5, 0.0, 4.0)
    assert r.shape == t.shape == (24, 2)
    assert r[-1] == pytest.approx([2 * 0.04 / 1.04] * 2, abs=EXACT)


@pytest.mark.parametrize("k", [0.0, 5e-6, 5e-5])
def test_pane_read_between_nodes_stays_within_the_bound(k: float) -> None:
    cos = np.clip(np.cos(np.linspace(0.0, np.pi / 2, 5001)), 0.0, 1.0)
    lower, t = node_weights(cos)
    exact = slab_reflectance_transmittance(cos, 1000.0, 1.52, k, 4.0)
    for table, truth in zip(node_slab(1000.0, 1.52, k, 4.0), exact, strict=True):
        read = (1 - t) * table[lower, 0] + t * table[lower + 1, 0]
        assert np.max(np.abs(read - truth)) < 0.004
