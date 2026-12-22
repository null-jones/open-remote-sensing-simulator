"""WP-2.3b: natural colour from reflectance spectra."""

import numpy as np
import pytest

from orss.services.scene3d.colour import (
    colour_matching,
    illuminant,
    linear_to_srgb,
    reflectance_to_linear_rgb,
)

WAVELENGTH = np.arange(380.0, 781.0)

# CIE 15:2004, table T.4 (1931 2 degree observer): (nm, xbar, ybar, zbar).
CIE_1931 = [
    (450, 0.3362, 0.0380, 1.77211),
    (500, 0.0049, 0.3230, 0.2720),
    (550, 0.4334, 0.9950, 0.0087),
    (600, 1.0622, 0.6310, 0.0008),
]


@pytest.mark.parametrize(("nm", "x", "y", "z"), CIE_1931)
def test_colour_matching_fit_matches_the_cie_table(nm: int, x: float, y: float, z: float) -> None:
    # Wyman, Sloan and Shirley (2013) state the multi-lobe fit is within about 1 % of the peak.
    found = colour_matching([nm])[:, 0]
    assert found[0] == pytest.approx(x, abs=0.012)
    assert found[1] == pytest.approx(y, abs=0.012)
    assert found[2] == pytest.approx(z, abs=0.02)


def test_daylight_white_point_lies_on_the_planckian_locus_at_6504_k() -> None:
    xyz = colour_matching(WAVELENGTH) @ illuminant(WAVELENGTH)
    x, y = xyz[:2] / xyz.sum()
    # The Planckian locus at 6500 K is x = 0.3135, y = 0.3237 (Wyszecki and Stiles 1982).
    assert x == pytest.approx(0.3135, abs=0.003)
    assert y == pytest.approx(0.3237, abs=0.003)


def test_a_perfect_white_is_white_and_a_grey_is_grey() -> None:
    for value in (1.0, 0.5, 0.18, 0.0):
        rgb = reflectance_to_linear_rgb([380, 780], [value, value])
        assert rgb is not None
        np.testing.assert_allclose(rgb, value, atol=1e-12)


def test_grey_covering_only_400_to_700_nm_is_the_same_grey() -> None:
    rgb = reflectance_to_linear_rgb([400, 700], [0.3, 0.3])
    assert rgb is not None
    np.testing.assert_allclose(rgb, 0.3, atol=1e-12)


def test_a_red_edge_is_red_and_a_blue_one_blue() -> None:
    red = reflectance_to_linear_rgb([380, 590, 610, 780], [0.02, 0.02, 0.8, 0.8])
    blue = reflectance_to_linear_rgb([380, 480, 500, 780], [0.8, 0.8, 0.02, 0.02])
    assert red is not None
    assert blue is not None
    assert red[0] > red[1] + 0.3
    assert red[0] > red[2] + 0.3
    assert blue[2] > blue[0] + 0.3
    assert blue[2] > blue[1] + 0.1


@pytest.mark.parametrize(
    ("wavelength", "values"),
    [
        ([1000, 2500], [0.5, 0.5]),  # nothing visible
        ([450, 700], [0.5, 0.5]),  # would need extrapolation below 450
        ([400, 650], [0.5, 0.5]),
        ([400, 700], [np.nan, np.nan]),
    ],
)
def test_no_colour_is_given_for_a_spectrum_without_the_visible(wavelength, values) -> None:
    assert reflectance_to_linear_rgb(wavelength, values) is None


def test_the_srgb_curve_matches_iec_61966() -> None:
    found = linear_to_srgb(np.array([0.0, 0.0031308, 0.18, 0.5, 1.0]))
    np.testing.assert_allclose(found, [0.0, 0.0404500, 0.4613561, 0.7353570, 1.0], atol=1e-6)
