import numpy as np
import pytest

from orss.errors import RenderError
from orss.render.materials import (
    BiLambertian,
    Curve,
    Gloss,
    Lambertian,
    MaterialTable,
    Mixture,
    Texture,
    constant_curve,
    sample_texture,
)


def test_curve_interpolates_never_extrapolates_and_reads_noise_as_zero():
    curve = Curve("a", np.array([400.0, 500.0, 600.0]), np.array([0.2, np.nan, -0.001]))
    out = curve.evaluate([300, 400, 600, 700])
    np.testing.assert_array_equal(out, [np.nan, 0.2, 0.0, np.nan])
    assert constant_curve(0.3).evaluate([1, 2]).tolist() == [0.3, 0.3]


@pytest.mark.parametrize(
    "arguments",
    [
        ("a", None, [1.5]),
        ("a", None, [-0.2]),
        ("a", None, [0.1, 0.2]),
        ("a", [500, 400], [0.1, 0.2]),
    ],
)
def test_curve_refusals(arguments):
    key, wavelength, values = arguments
    with pytest.raises(RenderError):
        Curve(key, None if wavelength is None else np.array(wavelength), np.array(values))


def test_texture_lookup_is_bilinear_with_row_zero_at_the_top_and_repeats():
    texture = Texture(np.array([[0.0, 1.0], [2.0, 3.0]]))
    uv = np.array([[0.25, 0.75], [0.75, 0.25], [0.5, 0.5], [1.25, 0.75]])
    np.testing.assert_allclose(sample_texture(texture, uv), [0.0, 3.0, 1.5, 0.0])
    with pytest.raises(RenderError):
        Texture(np.zeros(3))
    with pytest.raises(RenderError):
        Texture(-np.ones((2, 2)))


def test_table_shares_symbols_between_equal_spectra():
    grey = constant_curve(0.4)
    table = MaterialTable(
        [Lambertian(grey), Lambertian(constant_curve(0.4)), Gloss(grey, constant_curve(0.04), 0.3)]
    )
    assert table.n_symbols == 2
    assert table.spectra([500.0]).shape == (2, 1)


@pytest.mark.parametrize(
    ("material", "what"),
    [
        (Mixture(constant_curve(0.1), constant_curve(0.2), 1.5), "weight"),
        (Mixture(constant_curve(0.1), constant_curve(0.2), Texture(np.full((1, 1), 2.0))), "map"),
        (Gloss(constant_curve(0.1), constant_curve(0.04), 0.0), "alpha"),
        ("glass", "not supported"),
    ],
)
def test_unsupported_materials_are_refused_by_name(material, what):
    with pytest.raises(RenderError, match=what):
        MaterialTable([material])


def test_spectra_that_create_energy_are_refused():
    leaf = MaterialTable([BiLambertian(constant_curve(0.6), constant_curve(0.5))])
    with pytest.raises(RenderError, match="must not exceed 1"):
        leaf.spectra([500.0])
    scaled = MaterialTable([Lambertian(constant_curve(0.6), Texture(np.full((2, 2), 2.0)))])
    with pytest.raises(RenderError, match="scale"):
        scaled.spectra([500.0])
    with pytest.raises(RenderError, match="rows"):
        scaled.check_spectra(np.zeros((3, 1)))
    with pytest.raises(RenderError, match=r"\[0, 1\]"):
        scaled.check_spectra(np.full((1, 1), 2.0))
