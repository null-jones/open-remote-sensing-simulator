"""WP-1.7d step 1: MTF components, blur kernels and their application.

Oracles: integrals of the defining distributions, the overlap area of two circles, an exact
square-pixel edge image and a slanted-edge measurement, none of which use the module under test.
"""

from __future__ import annotations

import numpy as np
import pytest
from psf_kit import (
    EDGE_ANGLE_DEG,
    gaussian_blurred_edge,
    normal_coordinate,
    slanted_edge_mtf,
    square_pixel_edge,
)

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError
from orss.instrument import (
    MAX_KERNEL_HALF_WIDTH_PX,
    PIXEL_MTF_AT_NYQUIST,
    BlurModel,
    apply_blur,
    blur_kernel,
    blur_kernels,
    diffraction_cutoff_cyc_px,
    diffraction_mtf,
    gaussian_mtf,
    gaussian_sigma_for_mtf_px,
    kernel_mtf_error,
    pixel_mtf,
    smear_mtf,
)

SIGMA_04 = 0.4309  # a Gaussian with MTF 0.4 at Nyquist
MODELS = {
    "sharp gaussian": BlurModel(sigma_across_px=0.2126, sigma_along_px=0.2126),
    "soft gaussian": BlurModel(sigma_across_px=0.571, sigma_along_px=0.571),
    "diffraction": BlurModel(cutoff_cyc_px=1.0),
    "smear and jitter": BlurModel(smear_px=1.0, jitter_px=0.3),
    "all": BlurModel(
        cutoff_cyc_px=1.5, sigma_across_px=0.3, sigma_along_px=0.2, jitter_px=0.1, smear_px=0.85
    ),
}


def kernel_transform(kernel: np.ndarray, fx: float, fy: float) -> complex:
    at = np.arange(kernel.shape[0]) - kernel.shape[0] // 2
    return complex((kernel * np.exp(-2j * np.pi * (fx * at[None, :] + fy * at[:, None]))).sum())


# ------------------------------------------------------------------------------- MTF parts


def test_diffraction_mtf_is_the_overlap_of_two_circular_pupils() -> None:
    """The OTF of an incoherent system is the autocorrelation of its pupil: here the overlap
    area of two unit-diameter discs, counted on a 2000-point grid (tolerance 2e-3: the area of
    the grid's ragged rim)."""
    n = 2000
    t = (np.arange(n) + 0.5) / n - 0.5
    x, y = np.meshgrid(t, t)
    pupil = x**2 + y**2 <= 0.25
    for shift in (0.1, 0.37, 0.5, 0.8):
        moved = (x - shift) ** 2 + y**2 <= 0.25
        overlap = (pupil & moved).sum() / pupil.sum()
        assert diffraction_mtf(shift * 3.0, 3.0) == pytest.approx(overlap, abs=2e-3)
    assert diffraction_mtf([0.0, 3.0, 4.0], 3.0) == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)


def test_diffraction_cutoff_is_pitch_over_wavelength_and_f_number() -> None:
    """10 um pixels, f/4 (f 100 mm, D 25 mm), 500 nm: 10 / (0.5 * 4) = 5 cycles per pixel."""
    altitude_m = 3000.0
    gsd_m = altitude_m * 10e-6 / 100e-3
    assert diffraction_cutoff_cyc_px(500.0, 25.0, gsd_m, altitude_m) == pytest.approx(
        5.0, rel=1e-12
    )


@pytest.mark.parametrize("frequency", [0.0, 0.17, 0.5, 0.9])
def test_pixel_smear_and_gaussian_mtf_are_the_transforms_of_their_spreads(
    frequency: float,
) -> None:
    """Midpoint quadrature of the uniform and normal densities (error far below 1e-6)."""
    t = (np.arange(20000) + 0.5) / 20000 - 0.5
    uniform = lambda width: abs(np.cos(2 * np.pi * frequency * width * t).mean())  # noqa: E731
    assert pixel_mtf(frequency, 0.0) == pytest.approx(uniform(1.0), abs=1e-6)
    assert smear_mtf(frequency, 1.7) == pytest.approx(uniform(1.7), abs=1e-6)
    z = np.linspace(-9, 9, 20001)
    density = np.exp(-(z**2) / 2)
    normal = (np.cos(2 * np.pi * frequency * 0.6 * z) * density).sum() / density.sum()
    assert gaussian_mtf(frequency, 0.0, 0.6, 2.0) == pytest.approx(normal, abs=1e-6)
    assert gaussian_mtf(0.0, frequency, 2.0, 0.6) == pytest.approx(normal, abs=1e-6)


def test_system_mtf_is_the_product_of_its_parts_and_the_blur_leaves_out_the_pixel() -> None:
    model = MODELS["all"]
    fx, fy = 0.31, 0.44
    x = np.hypot(fx, fy) / 1.5
    diffraction = 2 / np.pi * (np.arccos(x) - x * np.sqrt(1 - x**2))
    gauss = np.exp(-2 * np.pi**2 * ((0.3**2 + 0.1**2) * fx**2 + (0.2**2 + 0.1**2) * fy**2))
    blur = diffraction * gauss * np.sin(np.pi * 0.85 * fy) / (np.pi * 0.85 * fy)
    pixel = np.sin(np.pi * fx) / (np.pi * fx) * np.sin(np.pi * fy) / (np.pi * fy)
    assert model.blur_mtf(fx, fy) == pytest.approx(blur, rel=1e-12, abs=0)
    assert model.system_mtf(fx, fy) == pytest.approx(blur * pixel, rel=1e-12, abs=0)


@pytest.mark.parametrize("stated", [0.15, 0.25, 0.3, 0.6])
def test_a_stated_system_mtf_at_nyquist_gives_the_gaussian_that_reaches_it(stated: float) -> None:
    sigma = gaussian_sigma_for_mtf_px(stated)
    model = BlurModel(sigma_across_px=sigma, sigma_along_px=sigma)
    assert model.system_mtf(0.5, 0.0) == pytest.approx(stated, rel=1e-12, abs=0)
    assert model.system_mtf(0.0, 0.5) == pytest.approx(stated, rel=1e-12, abs=0)


def test_an_mtf_sharper_than_the_pixel_is_refused() -> None:
    assert gaussian_sigma_for_mtf_px(PIXEL_MTF_AT_NYQUIST) == 0.0
    with pytest.raises(InvalidInstrumentParameterError, match="at most 2/pi"):
        gaussian_sigma_for_mtf_px(0.7)


@pytest.mark.parametrize(
    "call",
    [
        lambda: BlurModel(jitter_px=-1.0),
        lambda: BlurModel(cutoff_cyc_px=0.0),
        lambda: diffraction_mtf(0.1, 0.0),
        lambda: diffraction_cutoff_cyc_px(500.0, 0.0, 1.0, 100.0),
        lambda: blur_kernel(BlurModel(jitter_px=0.3), tolerance=0.001),
        lambda: blur_kernel(BlurModel(smear_px=40.0)),
        lambda: blur_kernels([]),
    ],
)
def test_bad_values_are_refused(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InvalidInstrumentParameterError):
        call()


# ------------------------------------------------------------------------------- kernels


@pytest.mark.parametrize("name", MODELS)
def test_a_kernel_is_non_negative_symmetric_and_says_how_far_it_is_from_the_blur(
    name: str,
) -> None:
    """No tap below 0, sum 1 (rounding, 1e-12). The stated error is the largest difference of
    the system MTF, checked off the fitting grid (0.002 more for that)."""
    model = MODELS[name]
    kernel = blur_kernel(model)
    assert kernel.shape[0] == kernel.shape[1] <= 2 * MAX_KERNEL_HALF_WIDTH_PX + 1
    assert kernel.min() >= 0.0
    assert kernel.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(kernel, kernel[::-1], atol=1e-12)
    np.testing.assert_allclose(kernel, kernel[:, ::-1], atol=1e-12)
    error = kernel_mtf_error(model, kernel)
    assert error <= 0.06
    for fx in np.linspace(0.0, 0.5, 23):
        for fy in np.linspace(0.0, 0.5, 19):
            difference = abs(kernel_transform(kernel, fx, fy) - model.blur_mtf(fx, fy))
            assert difference * np.sinc(fx) * np.sinc(fy) <= error + 0.002


@pytest.mark.parametrize(
    "model",
    [
        BlurModel(sigma_across_px=0.4, sigma_along_px=0.4),
        BlurModel(smear_px=1.5),
        BlurModel(cutoff_cyc_px=2.5, sigma_across_px=0.3, sigma_along_px=0.3),
    ],
)
def test_what_non_negative_taps_cannot_do(model: BlurModel) -> None:
    """Oracle: ``K(f) = sum k_n cos(2 pi f n)`` with ``k >= 0`` and sum 1 gives
    ``K(1/4) <= (1 + K(1/2)) / 2`` (term by term: ``cos(pi n / 2) <= (1 + cos(pi n)) / 2``).
    A target above that bound cannot be met, and the kernel says so through its error."""
    kernel = blur_kernel(model)
    for fx, fy in (((0.25, 0.0), (0.5, 0.0)), ((0.0, 0.25), (0.0, 0.5))):
        assert (
            kernel_transform(kernel, *fx).real
            <= (1 + kernel_transform(kernel, *fy).real) / 2 + 1e-12
        )
    shortfall = float(model.blur_mtf(0.0, 0.25) - (1 + model.blur_mtf(0.0, 0.5)) / 2)
    assert shortfall > 0.03
    # half the shortfall at least, seen through the pixel at a quarter cycle
    assert kernel_mtf_error(model, kernel) > shortfall / 4


@pytest.mark.parametrize("name", MODELS)
def test_a_step_never_leaves_the_range_of_its_two_sides(name: str) -> None:
    """As in incoherent imaging: no undershoot and no overshoot (rounding, 1e-12)."""
    kernel = blur_kernel(MODELS[name])
    half = kernel.shape[0] // 2
    x = normal_coordinate(32 + 2 * half, 32 + 2 * half)
    step = np.where(x > 0, 0.9, 0.02)
    out = blurred(step, kernel)
    assert out.min() >= 0.02 - 1e-12
    assert out.max() <= 0.9 + 1e-12


def test_a_spectrometers_kernels_are_interpolated_between_a_few_solved_ones() -> None:
    """40 bands that differ in the diffraction cut-off only: each kernel stays valid and as
    close to its own blur as one solved for it, within 0.005."""
    models = [
        BlurModel(cutoff_cyc_px=float(c), sigma_across_px=0.3, sigma_along_px=0.3)
        for c in 1.0 / np.linspace(0.2, 1.4, 40)
    ]
    kernels = blur_kernels(models)
    assert kernels.min() >= 0.0
    np.testing.assert_allclose(kernels.sum(axis=(1, 2)), 1.0, atol=1e-12)
    for model, kernel in zip(models, kernels, strict=True):
        own = kernel_mtf_error(model, blur_kernel(model))
        assert kernel_mtf_error(model, kernel) <= own + 0.005


def test_no_blur_is_the_identity_and_narrower_kernels_are_padded() -> None:
    assert blur_kernel(BlurModel()).tolist() == [[1.0]]
    kernels = blur_kernels([BlurModel(), MODELS["diffraction"]])
    assert kernels.shape[0] == 2
    assert kernels.sum(axis=(1, 2)) == pytest.approx([1.0, 1.0], abs=1e-12)
    half = kernels.shape[1] // 2
    assert kernels[0, half, half] == 1.0
    assert np.count_nonzero(kernels[0]) == 1


# ------------------------------------------------------------------------------ application


def test_apply_blur_is_the_direct_sum_over_each_bands_kernel() -> None:
    rng = np.random.default_rng(3)
    kernels = rng.random((2, 5, 5))  # not symmetric, so a flipped convention shows
    block = rng.random((9, 11, 2))
    out = apply_blur(block, kernels)
    assert out.shape == (5, 7, 2)
    for r, c, b in ((0, 0, 0), (2, 3, 1), (4, 6, 0)):
        expected = sum(
            kernels[b, m + 2, n + 2] * block[r + 2 - m, c + 2 - n, b]
            for m in range(-2, 3)
            for n in range(-2, 3)
        )
        assert out[r, c, b] == pytest.approx(expected, rel=1e-12, abs=0)


def test_a_uniform_scene_is_unchanged_to_rounding_up_to_its_edges() -> None:
    kernels = blur_kernels(list(MODELS.values()))
    half = kernels.shape[1] // 2
    block = np.full((6 + 2 * half, 4 + 2 * half, len(MODELS)), 37.25)
    np.testing.assert_allclose(apply_blur(block, kernels), 37.25, rtol=1e-12)


def test_energy_is_conserved() -> None:
    """Something bright well inside the frame: the blurred image holds the same total."""
    kernels = blur_kernels(list(MODELS.values()))
    half = kernels.shape[1] // 2
    block = np.zeros((40, 40, len(MODELS)))
    lit = 2 * half + 1
    block[lit : lit + 3, lit : lit + 2] = 5.0
    assert block.shape[0] > lit + 3 + 2 * half
    out = apply_blur(block, kernels)
    np.testing.assert_allclose(out.sum(axis=(0, 1)), 5.0 * 6, rtol=1e-12)


def test_the_result_does_not_depend_on_the_blocks_bit_for_bit() -> None:
    rng = np.random.default_rng(11)
    kernels = blur_kernels([MODELS["all"], MODELS["diffraction"]])
    half = kernels.shape[1] // 2
    image = rng.random((31 + 2 * half, 23 + 2 * half, 2))
    whole = apply_blur(image, kernels)
    for step in (1, 7, 16):
        parts = [
            apply_blur(image[start : start + step + 2 * half], kernels)
            for start in range(0, 31, step)
        ]
        np.testing.assert_array_equal(np.concatenate(parts), whole)


@pytest.mark.parametrize(
    ("block", "kernels"),
    [
        (np.zeros((9, 9, 1)), np.ones((1, 4, 4))),
        (np.zeros((9, 9, 2)), np.ones((1, 3, 3))),
        (np.zeros((9, 9)), np.ones((1, 3, 3))),
        (np.zeros((2, 9, 1)), np.ones((1, 3, 3))),
    ],
)
def test_wrong_shapes_are_refused(block: np.ndarray, kernels: np.ndarray) -> None:
    with pytest.raises(InstrumentShapeError):
        apply_blur(block, kernels)


# -------------------------------------------------------------------- against an edge scene


def blurred(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return np.asarray(apply_blur(image[:, :, None], kernel[None])[:, :, 0])


def edge_images(model: BlurModel) -> tuple[np.ndarray, np.ndarray]:
    """An edge as the renderer gives it (square pixel), and the same blurred."""
    kernel = blur_kernel(model)
    half = kernel.shape[0] // 2
    sharp = square_pixel_edge(normal_coordinate(64 + 2 * half, 48 + 2 * half))
    return sharp[half : half + 64, half : half + 48], blurred(sharp, kernel)


@pytest.mark.parametrize("name", MODELS)
def test_the_slanted_edge_finds_the_kernels_mtf_within_3_percent_at_nyquist(name: str) -> None:
    """The measured MTF is that of the kernel and the pixel (relative 3 %, or 0.003 absolute
    near zero), and within 0.06 of the configured one: a narrow blur cannot be had exactly from
    non-negative taps (the plan's L4 criterion of 3 % holds only for wide ones)."""
    model = MODELS[name]
    a = np.radians(EDGE_ANGLE_DEG)
    fx, fy = 0.5 * np.cos(a), 0.5 * np.sin(a)
    sharp, soft = edge_images(model)
    applied = kernel_transform(blur_kernel(model), fx, fy).real * float(pixel_mtf(fx, fy))
    measured = slanted_edge_mtf(soft, 0.5)
    assert measured == pytest.approx(applied, rel=0.03, abs=0.003)
    assert measured == pytest.approx(float(model.system_mtf(fx, fy)), abs=0.06)
    # and the measurement is not blind to the blur: without it, the pixel's own MTF
    assert slanted_edge_mtf(sharp, 0.5) == pytest.approx(float(pixel_mtf(fx, fy)), rel=0.03)
    assert abs(measured - slanted_edge_mtf(sharp, 0.5)) > 0.04


@pytest.mark.parametrize("sigma", [0.2126, SIGMA_04, 0.571])
def test_the_error_against_a_finely_sampled_blur_is_what_the_design_states(sigma: float) -> None:
    """Fractions of the edge's contrast. Reference: the Gaussian-blurred step averaged over the
    pixel. A kernel on pixel values cannot undo the pixel's aliasing: rms stays below 0.025 and
    the largest error below 0.05, and at least 40 % below the error of no blur."""
    model = BlurModel(sigma_across_px=sigma, sigma_along_px=sigma)
    sharp, soft = edge_images(model)
    u = normal_coordinate(*soft.shape)
    reference = gaussian_blurred_edge(u, sigma)
    near = np.abs(u) < 1.5
    error = np.abs(soft - reference)[near]
    none = np.abs(sharp - reference)[near]
    assert np.sqrt((error**2).mean()) < 0.025
    assert error.max() < 0.05
    assert np.sqrt((error**2).mean()) < 0.6 * np.sqrt((none**2).mean())


def test_the_smear_keeps_the_sign_of_its_sinc_and_a_spectrometers_kernels_are_as_close() -> None:
    """A smear of 1.5 pixels turns the contrast of 0.5 cycles per pixel over: sinc(0.75) < 0
    at f = 0.5 is positive, at 1.0 (sinc 1.5) negative."""
    model = BlurModel(smear_px=1.5)
    assert float(model.blur_mtf(0.0, 1.0)) == pytest.approx(np.sinc(1.5), rel=1e-12)
    assert float(model.blur_mtf(0.0, 1.0)) < 0
    one = BlurModel(sigma_across_px=0.6, sigma_along_px=0.6)
    np.testing.assert_array_equal(blur_kernels([one])[0], blur_kernel(one, tolerance=0.01))
