"""How far a kernel on the pixel image is from a camera that blurs before it samples.

    python -m validation.l4.blur_aliasing

A scene on a grid ``FINE`` times finer than the pixel is periodic, so that the reference
(optical blur, then the pixel's footprint, then sampling) is exact in the Fourier domain and
independent of ``orss.instrument``. Against it: no blur, the kernel of
``orss.instrument.blur_kernel`` on the pixel image, and the same on images rendered 2 and 4
times finer and then averaged down. The slanted-edge MTF cannot see the error measured here:
it is the aliasing of detail finer than two pixels. Errors are fractions of the scene's
contrast (its values span 0 to 1) over the pixels the blur changes by more than 0.005.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from orss.instrument import BlurModel, apply_blur, block_mean, blur_kernel

FloatArray = NDArray[np.float64]

PIXELS = 48
FINE = 8
#: the Gaussian optics, by their MTF at Nyquist (the pixel excluded)
STRENGTHS = (0.8, 0.4, 0.2)


def sigma_px(mtf_at_nyquist: float) -> float:
    return float(np.sqrt(-2.0 * np.log(mtf_at_nyquist)) / np.pi)


def scenes(pixels: int = PIXELS, fine: int = FINE) -> dict[str, FloatArray]:
    """Periodic scenes on the fine grid: a slanted square, random rectangles, 0.3 px lines."""
    at = (np.arange(pixels * fine) + 0.5) / fine
    x, y = np.meshgrid(at, at)
    half = pixels / 2
    t = np.radians(5.0)
    u = (x - half) * np.cos(t) + (y - half) * np.sin(t)
    v = -(x - half) * np.sin(t) + (y - half) * np.cos(t)
    edge = ((np.abs(u) < 0.22 * pixels) & (np.abs(v) < 0.22 * pixels)).astype(float)
    shapes = np.zeros_like(x)
    rng = np.random.default_rng(7)
    for _ in range(int(250 * (pixels / 64) ** 2)):
        cx, cy = rng.uniform(0, pixels, 2)
        width, height = rng.uniform(0.7, 8, 2)
        a = rng.uniform(0, np.pi)
        dx = (x - cx + half) % pixels - half
        dy = (y - cy + half) % pixels - half
        along = np.abs(dx * np.cos(a) + dy * np.sin(a)) < width / 2
        shapes[along & (np.abs(-dx * np.sin(a) + dy * np.cos(a)) < height / 2)] = rng.uniform()
    # periodic: whole numbers of lines across the frame in both directions
    lines = (
        ((x * round(pixels / 8.4) + y * round(pixels / 68)) / pixels) % 1.0 < 0.3 / 8.4
    ).astype(float)
    return {"slanted edge": edge, "random shapes": shapes, "0.3 px lines": lines}


def sampled(
    scene: FloatArray, finer: int, transfer: Callable[[FloatArray, FloatArray], FloatArray] | None
) -> FloatArray:
    """The scene through ``transfer`` (cycles per pixel) and a box ``1 / finer`` pixel wide,
    at the centres of a grid ``finer`` times the pixel's."""
    f = np.fft.fftfreq(scene.shape[0], 1.0 / FINE)
    fx, fy = np.meshgrid(f, f)
    spectrum = np.fft.fft2(scene) * np.sinc(fx / finer) * np.sinc(fy / finer)
    if transfer is not None:
        spectrum = spectrum * transfer(fx, fy)
    spectrum = spectrum * np.exp(2j * np.pi * (fx + fy) * (0.5 / finer - 0.5 / FINE))
    step = FINE // finer
    return np.asarray(np.fft.ifft2(spectrum).real[::step, ::step])


def kernel_on(image: FloatArray, model: BlurModel) -> FloatArray:
    """The library's kernel on a periodic image."""
    kernel = blur_kernel(model)
    half = kernel.shape[0] // 2
    wrapped = np.pad(image, half, mode="wrap")
    return np.asarray(apply_blur(wrapped[:, :, None], kernel[None])[:, :, 0])


def errors(scene: FloatArray, mtf_at_nyquist: float) -> dict[str, tuple[float, float]]:
    """(rms, largest) error of each method against the reference."""
    sigma = sigma_px(mtf_at_nyquist)

    def optics(fx: FloatArray, fy: FloatArray) -> FloatArray:
        return np.asarray(np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2)))

    reference = sampled(scene, 1, optics)
    plain = sampled(scene, 1, None)
    changed = np.abs(reference - plain) > 0.005
    images = {"none": plain}
    for finer in (1, 2, 4):
        model = BlurModel(sigma_across_px=finer * sigma, sigma_along_px=finer * sigma)
        blurred = kernel_on(sampled(scene, finer, None), model)
        images["kernel" if finer == 1 else f"{finer}x finer"] = block_mean(blurred, finer)
    out = {}
    for name, image in images.items():
        error = np.abs(image - reference)[changed]
        out[name] = (float(np.sqrt((error**2).mean())), float(error.max()))
    return out


def main() -> None:
    header = "".join(n.rjust(14) for n in ("none", "kernel", "2x", "4x"))
    sys.stdout.write(
        "errors, rms / largest, % of contrast\n" + "MTF scene".ljust(22) + header + "\n"
    )
    for strength in STRENGTHS:
        for name, scene in scenes(64, FINE).items():
            row = errors(scene, strength)
            cells = "".join(f"{100 * r:6.1f} /{100 * m:5.1f} " for r, m in row.values())
            sys.stdout.write(f"{strength} {name}".ljust(22) + cells + "\n")


if __name__ == "__main__":
    main()
