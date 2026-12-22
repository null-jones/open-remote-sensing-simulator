"""The comparison helper: false alarms, missed errors and noisy results."""

import numpy as np
import pytest
from validation.l1.compare import compare, compare_renders


def test_exact_agreement_passes_and_reports():
    c = compare(np.ones((2, 3)), 1.0, 0.0)
    assert c.passed
    assert "pass" in str(c)


def test_bias_beyond_noise_fails_and_is_located():
    result = np.zeros((4, 5))
    result[2, 3] = 0.6
    c = compare(result, 0.0, 0.1, name="k")
    assert not c.passed
    assert c.worst == (2, 3)
    assert c.failures == 1
    assert c.max_abs_z == pytest.approx(6.0, rel=1e-9)
    assert "FAIL" in str(c)


def test_tolerance_is_subtracted_before_the_z_score():
    assert compare(1.1, 1.0, 0.0, tolerance=0.11).passed
    assert not compare(1.1, 1.0, 0.0, tolerance=0.09).passed
    assert compare(1.5, 1.0, 0.1, tolerance=0.1).max_abs_z == pytest.approx(4.0, rel=1e-3)


def test_single_precision_rounding_is_allowed():
    truth = np.linspace(0.1, 1, 100)
    assert compare(truth.astype(np.float32), truth, 0.0).passed
    assert not compare(truth * (1 + 1e-5), truth, 0.0).passed


def test_mask_and_worst_index_refer_to_the_full_array():
    result = np.array([[9.0, 0.0], [0.0, 1.0]])
    mask = np.array([[False, True], [True, True]])
    assert compare(result, 0.0, 0.1, mask=mask).worst == (1, 1)


def test_a_noisy_result_cannot_pass_when_a_resolution_is_asked_for():
    assert compare(1.2, 1.0, 0.1).passed
    c = compare(1.2, 1.0, 0.1, resolution=0.3)
    assert not c.passed
    assert "too noisy" in c.reason


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="finite"):
        compare([np.nan], [1.0], [0.1])
    with pytest.raises(ValueError, match="negative"):
        compare([1.0], [1.0], [-0.1])
    with pytest.raises(ValueError, match="nothing"):
        compare(np.ones(3), np.ones(3), 0.0, mask=np.zeros(3, dtype=bool))
    with pytest.raises(ValueError, match="at least 2"):
        compare(1.0, 0.0, 0.1, renders=1)
    with pytest.raises(ValueError, match="at least 2"):
        compare_renders(np.ones((1, 2, 2, 1)), 1.0)


def test_few_renders_keep_the_false_alarm_rate_of_a_normal():
    """8 unbiased renders of 200 000 values: count values beyond 3 against the normal tail."""
    count = 200_000
    stack = np.random.default_rng(3).normal(size=(8, count))
    mean, error = stack.mean(0), stack.std(0, ddof=1) / np.sqrt(8)
    expected = 0.0026998 * count  # P(|z| > 3)
    spread = np.sqrt(expected)
    converted = compare(mean, 0.0, error, renders=8, z_limit=3.0).failures
    assert abs(converted - expected) < 5 * spread
    # Unconverted, Student's t with 7 degrees of freedom exceeds 3 seven times as often.
    assert compare(mean, 0.0, error, z_limit=3.0).failures > expected + 50 * spread


def test_image_mean_finds_a_bias_hidden_in_pixel_noise():
    stack = 1.0 + 0.002 + np.random.default_rng(4).normal(scale=0.05, size=(16, 40, 40, 2))
    each, whole = compare_renders(stack, 1.0)
    assert each.passed
    assert not whole.passed


def test_image_mean_error_is_right_when_pixels_share_random_numbers():
    rng = np.random.default_rng(5)
    shared = rng.normal(scale=0.01, size=(16, 1, 1, 1)) + np.ones((16, 30, 30, 2))
    assert all(c.passed for c in compare_renders(shared, 1.0))


@pytest.mark.parametrize("renders", [None, 4, 16, 64])
def test_detectable_is_the_offset_the_pass_rule_fails(renders):
    """What the resolution guard counts is what the z-test counts, Student's t included."""
    threshold = compare(1.0, 1.0, 0.01, renders=renders).detectable
    assert compare(1.0 + 0.999 * threshold, 1.0, 0.01, renders=renders).passed
    assert not compare(1.0 + 1.001 * threshold, 1.0, 0.01, renders=renders).passed


def test_the_resolution_guard_counts_students_t():
    """With 16 renders a standard error of 0.15% does not let a 1% error be seen."""
    noisy = compare(1.0, 1.0, 0.0015, renders=16, resolution=0.01)
    assert not noisy.passed
    assert "too noisy" in noisy.reason
    assert compare(1.0, 1.0, 0.0015, resolution=0.01).passed  # a normal error: 5 of them
    assert compare(1.0, 1.0, 0.0015, renders=64, resolution=0.01).passed
