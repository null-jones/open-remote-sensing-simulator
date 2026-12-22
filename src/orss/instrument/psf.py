"""Spatial blur of a sensor: the parts of its MTF, a kernel per band and its application.

Frequencies are in cycles per pixel: ``fx`` across track (along a row, the column axis), ``fy``
along track (the row axis). Nyquist is 0.5. Offsets and widths are in pixels.

The system MTF is the product of the pixel's footprint and the *blur* (diffraction, Gaussian
aberrations, jitter, motion smear). The renderer already averages the scene over the square
pixel, so a kernel holds the blur alone; :meth:`BlurModel.system_mtf` includes the footprint and
:meth:`BlurModel.blur_mtf` does not. Design and errors: ``docs/design/sensor-blur.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError
from orss.instrument._validate import finite_non_negative, require_instance

__all__ = [
    "MAX_KERNEL_HALF_WIDTH_PX",
    "PIXEL_MTF_AT_NYQUIST",
    "BlurModel",
    "apply_blur",
    "blur_kernel",
    "blur_kernels",
    "diffraction_cutoff_cyc_px",
    "diffraction_mtf",
    "gaussian_mtf",
    "gaussian_sigma_for_mtf_px",
    "pixel_mtf",
    "smear_mtf",
]

FloatArray = NDArray[np.float64]

PIXEL_MTF_AT_NYQUIST = 2.0 / math.pi
"""MTF of a square pixel at 0.5 cycles per pixel, ``sinc(1/2)``."""

MAX_KERNEL_HALF_WIDTH_PX = 16
"""Widest kernel built; a blur that needs more is refused."""

#: intervals from 0 to Nyquist of the frequency grid a kernel is fitted on
_HALF_GRID = 32


def diffraction_cutoff_cyc_px(
    wavelength_nm: float, aperture_diameter_mm: float, ground_sample_m: float, altitude_m: float
) -> float:
    """Incoherent cut-off frequency of a circular aperture, cycles per pixel.

    Equation: ``nu_c = D * IFOV / lambda`` with ``IFOV = ground_sample_m / altitude_m`` radians
    (``pitch / focal length``), so ``nu_c = pitch / (lambda N)`` at f-number ``N``.

    Args:
        wavelength_nm: wavelength, nm, > 0 (a band's centre).
        aperture_diameter_mm: entrance pupil diameter ``D``, mm, > 0.
        ground_sample_m: pixel size on the ground at nadir, m, > 0.
        altitude_m: sensor height, m, > 0.

    Validity: aberration-free, unobstructed circular pupil; far field; quasi-monochromatic.
    Reference: J. W. Goodman, Introduction to Fourier Optics, 3rd ed. (2005), section 6.3.
    """
    values = {
        "wavelength_nm": wavelength_nm,
        "aperture_diameter_mm": aperture_diameter_mm,
        "ground_sample_m": ground_sample_m,
        "altitude_m": altitude_m,
    }
    for name, value in values.items():
        if not finite_non_negative(name, value) > 0:
            raise InvalidInstrumentParameterError(f"{name} must be > 0, got {value!r}")
    return float(
        aperture_diameter_mm * 1e-3 * (ground_sample_m / altitude_m) / (wavelength_nm * 1e-9)
    )


def diffraction_mtf(frequency_cyc_px: ArrayLike, cutoff_cyc_px: float) -> FloatArray:
    """MTF of a diffraction-limited circular aperture.

    Equation: ``H = (2/pi) (acos x - x sqrt(1 - x^2))`` with ``x = |f| / nu_c``; 0 for ``x >= 1``.

    Args:
        frequency_cyc_px: radial spatial frequency, cycles per pixel.
        cutoff_cyc_px: ``nu_c``, cycles per pixel, > 0.

    Returns: MTF, 0 to 1, in the shape of the frequencies.
    Reference: Goodman (2005), equation 6-30.
    """
    if not finite_non_negative("cutoff_cyc_px", cutoff_cyc_px) > 0:
        raise InvalidInstrumentParameterError(f"cutoff_cyc_px must be > 0, got {cutoff_cyc_px!r}")
    x = np.minimum(np.abs(np.asarray(frequency_cyc_px, np.float64)) / cutoff_cyc_px, 1.0)
    out: FloatArray = 2.0 / math.pi * (np.arccos(x) - x * np.sqrt(1.0 - x * x))
    return out


def pixel_mtf(fx_cyc_px: ArrayLike, fy_cyc_px: ArrayLike) -> FloatArray:
    """MTF of the square pixel footprint (fill factor 1): ``|sinc(fx) sinc(fy)|``,
    ``sinc(x) = sin(pi x) / (pi x)``. Frequencies in cycles per pixel.

    Reference: G. D. Boreman, Modulation Transfer Function in Optical and Electro-Optical
    Systems (SPIE Press, 2001), chapter 2.
    """
    out: FloatArray = np.abs(np.sinc(np.asarray(fx_cyc_px)) * np.sinc(np.asarray(fy_cyc_px)))
    return out


def smear_mtf(frequency_cyc_px: ArrayLike, smear_px: float) -> FloatArray:
    """MTF of uniform linear motion over ``smear_px`` pixels during the exposure, along the
    direction of motion: ``|sinc(f d)|``. It passes through zero at ``f = 1/d``.

    Reference: Boreman (2001), chapter 2.
    """
    d = finite_non_negative("smear_px", smear_px)
    out: FloatArray = np.abs(np.sinc(np.asarray(frequency_cyc_px, np.float64) * d))
    return out


def gaussian_mtf(
    fx_cyc_px: ArrayLike, fy_cyc_px: ArrayLike, sigma_x_px: float, sigma_y_px: float
) -> FloatArray:
    """MTF of a Gaussian point spread function (aberrations; line-of-sight jitter):
    ``exp(-2 pi^2 (sigma_x^2 fx^2 + sigma_y^2 fy^2))``, widths as standard deviations in pixels.

    Reference: Boreman (2001), chapter 2.
    """
    sx = finite_non_negative("sigma_x_px", sigma_x_px)
    sy = finite_non_negative("sigma_y_px", sigma_y_px)
    fx = np.asarray(fx_cyc_px, np.float64)
    fy = np.asarray(fy_cyc_px, np.float64)
    out: FloatArray = np.exp(-2.0 * math.pi**2 * ((sx * fx) ** 2 + (sy * fy) ** 2))
    return out


def gaussian_sigma_for_mtf_px(system_mtf_at_nyquist: float) -> float:
    """Gaussian width, pixels, that with the square pixel gives a stated *system* MTF at Nyquist.

    Equation: ``(2/pi) exp(-pi^2 sigma^2 / 2) = M``, so ``sigma = sqrt(2 ln(2 / (pi M))) / pi``.

    Args:
        system_mtf_at_nyquist: ``M`` along one axis, footprint included, in (0, 2/pi]; 2/pi is
            the pixel alone (sigma 0).

    Validity: assumes everything but the pixel is Gaussian.
    """
    value = finite_non_negative("system_mtf_at_nyquist", system_mtf_at_nyquist)
    if not 0 < value <= PIXEL_MTF_AT_NYQUIST:
        raise InvalidInstrumentParameterError(
            f"system_mtf_at_nyquist must be above 0 and at most 2/pi = {PIXEL_MTF_AT_NYQUIST:.4f} "
            f"(a square pixel alone), got {system_mtf_at_nyquist!r}"
        )
    return math.sqrt(2.0 * math.log(PIXEL_MTF_AT_NYQUIST / value)) / math.pi


@dataclass(frozen=True, kw_only=True)
class BlurModel:
    """The blur of one band, the pixel footprint excluded.

    Attributes:
        cutoff_cyc_px: diffraction cut-off (:func:`diffraction_cutoff_cyc_px`); None: no
            diffraction term.
        sigma_across_px, sigma_along_px: Gaussian aberrations, across and along track.
        jitter_px: isotropic Gaussian line-of-sight jitter during the exposure.
        smear_px: motion along track during the exposure.
    """

    cutoff_cyc_px: float | None = None
    sigma_across_px: float = 0.0
    sigma_along_px: float = 0.0
    jitter_px: float = 0.0
    smear_px: float = 0.0

    def __post_init__(self) -> None:
        for name in ("sigma_across_px", "sigma_along_px", "jitter_px", "smear_px"):
            finite_non_negative(name, getattr(self, name))
        cutoff = self.cutoff_cyc_px
        if cutoff is not None and not finite_non_negative("cutoff_cyc_px", cutoff) > 0:
            raise InvalidInstrumentParameterError(f"cutoff_cyc_px must be > 0, got {cutoff!r}")

    @property
    def is_identity(self) -> bool:
        """True with no blur at all (only the pixel)."""
        return self.cutoff_cyc_px is None and not (
            self.sigma_across_px or self.sigma_along_px or self.jitter_px or self.smear_px
        )

    def blur_mtf(self, fx_cyc_px: ArrayLike, fy_cyc_px: ArrayLike) -> FloatArray:
        """MTF of everything but the pixel: what a kernel applies.

        Smear keeps its sign beyond its first zero (the transfer, not its magnitude).
        """
        fx, fy = np.broadcast_arrays(
            np.asarray(fx_cyc_px, np.float64), np.asarray(fy_cyc_px, np.float64)
        )
        out = gaussian_mtf(
            fx,
            fy,
            math.hypot(self.sigma_across_px, self.jitter_px),
            math.hypot(self.sigma_along_px, self.jitter_px),
        )
        out = out * np.sinc(fy * self.smear_px)
        if self.cutoff_cyc_px is not None:
            out = out * diffraction_mtf(np.hypot(fx, fy), self.cutoff_cyc_px)
        return np.asarray(out, np.float64)

    def system_mtf(self, fx_cyc_px: ArrayLike, fy_cyc_px: ArrayLike) -> FloatArray:
        """``|blur_mtf| * pixel_mtf``: what a measurement on the image should find."""
        out: FloatArray = np.abs(self.blur_mtf(fx_cyc_px, fy_cyc_px)) * pixel_mtf(
            fx_cyc_px, fy_cyc_px
        )
        return out


def _cosines(frequency: FloatArray, half: int) -> FloatArray:
    """``(frequencies, half + 1)``: the transform of one symmetric pair of kernel taps."""
    taps = np.arange(half + 1)
    out: FloatArray = np.where(taps == 0, 1.0, 2.0) * np.cos(
        2.0 * math.pi * frequency[:, None] * taps
    )
    return out


def _fit(model: BlurModel, half: int) -> tuple[FloatArray, float]:
    """The kernel of half width ``half`` and the largest error of its transform."""
    f = np.arange(_HALF_GRID + 1) / (2.0 * _HALF_GRID)
    target = model.blur_mtf(f[None, :], f[:, None])
    one = _cosines(f, half)
    design = np.kron(one, one)
    # trapezoidal weights: the fit is over the whole band, of which this is one quadrant
    edge = np.ones(f.size)
    edge[[0, -1]] = 0.5
    weight = np.outer(edge, edge).ravel()
    # exact at zero frequency (energy) and at Nyquist on both axes and the corner
    at = np.array([0, _HALF_GRID])
    held = np.kron(one[at], one[at])
    size = design.shape[1]
    system = np.zeros((size + 4, size + 4))
    system[:size, :size] = (design * weight[:, None]).T @ design
    system[:size, size:] = held.T
    system[size:, :size] = held
    right = np.concatenate([design.T @ (weight * target.ravel()), target[np.ix_(at, at)].ravel()])
    taps = np.linalg.solve(system, right)[:size]
    error = float(np.abs(design @ taps - target.ravel()).max())
    quadrant = taps.reshape(half + 1, half + 1)
    mirrored = np.concatenate([quadrant[:0:-1], quadrant])
    kernel: FloatArray = np.concatenate([mirrored[:, :0:-1], mirrored], axis=1)
    normalised: FloatArray = kernel / kernel.sum()
    return normalised, error


def blur_kernel(model: BlurModel, *, tolerance: float = 0.03) -> FloatArray:
    """The blur on the pixel grid: a small kernel whose transform follows the blur's MTF.

    The symmetric kernel of half width ``h`` whose transform is closest, in the least-squares
    sense over ``[-1/2, 1/2]^2`` cycles per pixel, to :meth:`BlurModel.blur_mtf`, and equal to
    it at zero frequency (sum 1) and at Nyquist on both axes and the corner; ``h`` is the
    smallest from 2 with a largest error at most ``tolerance``. Sampling or pixel-integrating
    the point spread function instead would be wrong for a blur narrower than a pixel (the
    latter counts the pixel twice). The kernel has small negative values.

    Args:
        model: the band's blur.
        tolerance: largest error of the kernel's transform, absolute, in [0.005, 0.1].

    Returns:
        ``(2 h + 1, 2 h + 1)`` float64, rows along track; ``[[1.0]]`` for no blur.

    Raises:
        InvalidInstrumentParameterError: the blur needs more than
            :data:`MAX_KERNEL_HALF_WIDTH_PX` pixels on a side.
    """
    require_instance("model", model, BlurModel, "a BlurModel")
    if not 0.005 <= finite_non_negative("tolerance", tolerance) <= 0.1:
        raise InvalidInstrumentParameterError(
            f"tolerance must be in [0.005, 0.1], got {tolerance!r}"
        )
    if model.is_identity:
        return np.ones((1, 1))
    for half in range(2, MAX_KERNEL_HALF_WIDTH_PX + 1):
        kernel, error = _fit(model, half)
        if error <= tolerance:
            return kernel
    raise InvalidInstrumentParameterError(
        f"the blur ({model}) needs a kernel wider than {MAX_KERNEL_HALF_WIDTH_PX} pixels to each "
        "side; reduce smear_px, jitter_px or the Gaussian widths, or raise the tolerance"
    )


def blur_kernels(models: Sequence[BlurModel], *, tolerance: float = 0.03) -> FloatArray:
    """One :func:`blur_kernel` per band, padded with zeros to the widest: ``(bands, k, k)``."""
    if not len(models):
        raise InvalidInstrumentParameterError("models must name at least one band")
    kernels = [blur_kernel(model, tolerance=tolerance) for model in models]
    size = max(k.shape[0] for k in kernels)
    return np.stack([np.pad(k, (size - k.shape[0]) // 2) for k in kernels])


def apply_blur(block: ArrayLike, kernels: ArrayLike) -> FloatArray:
    """Blur a block of band images that carries a margin, and return it without the margin.

    Equation: ``out[r, c, b] = sum over m, n of k_b[m, n] block[r + h - m, c + h - n, b]``
    with ``h`` the kernel's half width. A direct sum: a pixel's value does not depend on how the
    image was cut into blocks, bit for bit. Nothing is assumed beyond the block, so there is no
    darkened border; the caller renders ``h`` more pixels on every side.

    Args:
        block: ``(rows + 2 h, cols + 2 h, bands)`` radiance or any quantity linear in it, in any
            unit. A NaN spreads to every pixel it has a weight in.
        kernels: ``(bands, 2 h + 1, 2 h + 1)`` from :func:`blur_kernels`.

    Returns:
        ``(rows, cols, bands)`` float64 in the unit of ``block``. Where the scene is dark beside
        something bright a value can be slightly negative; the caller decides what to do.
    """
    data = np.asarray(block, np.float64)
    k = np.asarray(kernels, np.float64)
    if k.ndim != 3 or k.shape[1] != k.shape[2] or k.shape[1] % 2 != 1:
        raise InstrumentShapeError(f"kernels must be (bands, k, k) with k odd, got {k.shape}")
    half = k.shape[1] // 2
    if data.ndim != 3 or data.shape[2] != k.shape[0]:
        raise InstrumentShapeError(
            f"block must be (rows, cols, {k.shape[0]}), one image per kernel, got {data.shape}"
        )
    rows, cols = data.shape[0] - 2 * half, data.shape[1] - 2 * half
    if rows < 1 or cols < 1:
        raise InstrumentShapeError(
            f"block must be larger than the margin of {half} pixels on every side, got {data.shape}"
        )
    out = np.empty((rows, cols, k.shape[0]))
    for band in range(k.shape[0]):
        blurred = ndimage.convolve(data[:, :, band], k[band], mode="constant", cval=np.nan)
        out[:, :, band] = blurred[half : half + rows, half : half + cols]
    return out
