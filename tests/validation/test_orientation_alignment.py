"""The orientation and label-alignment detectors, on images with known faults and noise."""

import numpy as np
import pytest
from validation.l1 import alignment, cases, orientation


@pytest.fixture(scope="module")
def expected():
    return cases.orientation_scene().oracle().k_dir_per_sr


@pytest.fixture(scope="module")
def mosaic():
    return cases.panel_mosaic()


@pytest.fixture(scope="module")
def finder(mosaic):
    return alignment.ShiftFinder(mosaic)


@pytest.mark.parametrize("name", orientation.ORIENTATIONS)
def test_every_orientation_is_named(name, expected):
    noise = np.random.default_rng(0).normal(scale=0.01, size=expected.shape)
    image = 700 * orientation.ORIENTATIONS[name](expected + noise) + 3
    match = orientation.match_orientation(image, expected)
    assert match.orientation == name
    assert match.margin > 0.3


def test_the_eight_orientations_are_what_their_names_say():
    a = np.array([[1, 2], [3, 4]])[..., None]
    want = {
        "correct": [[1, 2], [3, 4]],
        "rotated_90": [[2, 4], [1, 3]],
        "rotated_180": [[4, 3], [2, 1]],
        "rotated_270": [[3, 1], [4, 2]],
        "rows_reversed": [[3, 4], [1, 2]],
        "columns_reversed": [[2, 1], [4, 3]],
        "transposed": [[1, 3], [2, 4]],
        "anti_transposed": [[4, 2], [3, 1]],
    }
    for name, turn in orientation.ORIENTATIONS.items():
        assert turn(a)[..., 0].tolist() == want[name]


def test_unrelated_images_match_nothing(expected):
    image = np.random.default_rng(1).random(expected.shape)
    assert orientation.match_orientation(image, expected).orientation == "none"
    assert orientation.diagnose(image).orientation == "none"


def test_malformed_images_are_refused(expected):
    with pytest.raises(ValueError, match="shape"):
        orientation.match_orientation(expected[:-1], expected)
    with pytest.raises(ValueError, match="finite"):
        orientation.match_orientation(expected * np.nan, expected)


def test_diagnose_separates_sun_and_heading_errors_from_image_flips():
    truth = cases.orientation_scene()
    assert orientation.diagnose(truth.oracle().k_dir_per_sr).correct
    for name in ("counter_clockwise_from_north", "counter_clockwise_from_east"):
        wrong = cases.orientation_scene(orientation.SUN_CONVENTIONS[name](160.0))
        match = orientation.diagnose(wrong.oracle().k_dir_per_sr[::-1])
        assert (match.orientation, match.sun, match.heading) == ("rows_reversed", name, "correct")
        assert match.margin > 0.02
    turned = cases.orientation_scene(heading_deg=330.0).oracle().k_dir_per_sr
    assert orientation.diagnose(turned).heading == "opposite_sense"


def test_mixture_of_labels_equals_the_radiance(mosaic):
    oracle = mosaic.oracle()
    residual = alignment.mixture_residual(mosaic, oracle.k_dir_per_sr, oracle.abundance)
    assert np.abs(residual).max() < 1e-12


@pytest.mark.parametrize("shift", [(0, 0), (0.5, 0), (0, -0.5), (1, 0), (-1, 1), (0.3, -0.2)])
def test_shifts_are_measured_and_break_the_mixture(shift, mosaic, finder):
    truth = mosaic.oracle()
    moved = mosaic.with_view(alignment.displaced(mosaic.view, *shift)).oracle()
    noise = np.random.default_rng(6).normal(scale=0.002, size=truth.k_dir_per_sr.shape)
    radiance = finder.of_radiance(truth.k_dir_per_sr + noise)
    labels = finder.of_abundance(moved.abundance)
    assert radiance.aligned()
    assert (labels.rows, labels.columns) == pytest.approx(shift, abs=0.06)
    assert labels.aligned() == (shift == (0, 0))
    residual = alignment.mixture_residual(mosaic, truth.k_dir_per_sr, moved.abundance)
    assert (np.abs(residual).max() > 0.02) == (shift != (0, 0))


def test_displaced_moves_content_down_and_right(mosaic):
    view = mosaic.view
    point = [1.0, 2.0, 0.0]
    moved = alignment.displaced(view, 1.0, 0.5).project(point) - view.project(point)
    assert moved == pytest.approx([0.5, 1.0], abs=1e-9)


def test_shift_finder_needs_a_nadir_view():
    with pytest.raises(ValueError, match="nadir"):
        alignment.ShiftFinder(cases.oblique_box("ground"))
