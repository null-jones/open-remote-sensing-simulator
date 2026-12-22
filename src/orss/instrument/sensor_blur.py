"""What a sensor document's blur means for one image: a model, a kernel and a block per band.

See ``docs/design/sensor-blur.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.errors import InstrumentShapeError, InvalidInstrumentParameterError
from orss.instrument.psf import (
    BlurModel,
    apply_blur,
    blur_kernels,
    diffraction_cutoff_cyc_px,
    gaussian_sigma_for_mtf_px,
    kernel_mtf_error,
)
from orss.instrument.spec.models import BandBlurParts, BandMtf, MtfBlur, PartsBlur, SensorSpec

__all__ = ["MTF_REACH_LIMIT", "SensorBlur", "block_mean", "block_repeat", "blur_from_sensor"]

FloatArray = NDArray[np.float64]

#: Largest difference of MTF a kernel may have from the stated blur before the run warns,
#: unless the sensor document sets its own (``optics.blur.mtf_tolerance``).
MTF_REACH_LIMIT = 0.06


def block_mean(image: ArrayLike, block: int) -> FloatArray:
    """The mean of each ``block`` x ``block`` square of ``(rows, cols, ...)``, counted from the
    top left; rows and cols must be multiples of ``block``. This is the integration of a pixel
    ``block`` image pixels wide."""
    data = np.asarray(image, np.float64)
    if block < 1 or data.ndim < 2 or data.shape[0] % block or data.shape[1] % block:
        raise InstrumentShapeError(
            f"block_mean needs (rows, cols, ...) with both multiples of {block}, got {data.shape}"
        )
    rows, cols = data.shape[0] // block, data.shape[1] // block
    shaped = data.reshape(rows, block, cols, block, *data.shape[2:])
    out: FloatArray = shaped.mean(axis=(1, 3))
    return out


def block_repeat(values: NDArray[Any], block: int, rows: int, cols: int) -> NDArray[Any]:
    """``(r, c, ...)`` block values repeated over their blocks and cut to ``(rows, cols, ...)``."""
    repeated = np.repeat(np.repeat(values, block, axis=0), block, axis=1)
    return repeated[:rows, :cols]


@dataclass(frozen=True)
class SensorBlur:
    """The spatial response of every band (sorted as ``SensorSpec.band_table``) on one image.

    Attributes:
        models: the blur of each band in image pixels, the pixel footprint excluded.
        blocks: side of the band's own pixel in image pixels, at least 1.
        native_gsd_m: ground sampling each band is recorded at (``blocks`` times the image's).
        optics_unknown: ids of bands for which no optical blur is stated.
        kernels: ``(bands, k, k)`` from :func:`~orss.instrument.blur_kernels`.
        rounded: ids of bands whose native size is not a multiple of the image pixel.
    """

    models: tuple[BlurModel, ...]
    blocks: tuple[int, ...]
    native_gsd_m: tuple[float, ...]
    optics_unknown: tuple[str, ...]
    kernels: FloatArray
    rounded: tuple[str, ...] = ()
    #: the document's ``mtf_tolerance``
    tolerance: float | None = None

    def mtf_errors(self) -> tuple[float, ...]:
        """For each band, the largest difference of its system MTF from the stated one, up to
        the Nyquist of its own pixel (:func:`~orss.instrument.kernel_mtf_error`)."""
        return tuple(
            kernel_mtf_error(model, kernel, block)
            for model, kernel, block in zip(self.models, self.kernels, self.blocks, strict=True)
        )

    def mtf_at_native_nyquist(self) -> tuple[tuple[float, float], ...]:
        """``(across, along)`` system MTF of each band's kernel at the Nyquist of its own
        pixel: what the image has, which for a sharp blur is above what was stated."""
        out = []
        for kernel, block in zip(self.kernels, self.blocks, strict=True):
            f = 0.5 / block
            taps = np.arange(kernel.shape[0]) - kernel.shape[0] // 2
            wave = np.cos(2.0 * np.pi * f * taps)
            footprint = abs(float(np.sinc(f * block)))
            out.append(
                (
                    float(kernel.sum(axis=0) @ wave) * footprint,
                    float(kernel.sum(axis=1) @ wave) * footprint,
                )
            )
        return tuple(out)

    def mtf_at_native_nyquist_stated(self) -> tuple[tuple[float, float], ...]:
        """``(across, along)`` system MTF of each band's *stated* blur at the Nyquist of its
        own pixel."""
        out = []
        for model, block in zip(self.models, self.blocks, strict=True):
            f = 0.5 / block
            footprint = abs(float(np.sinc(f * block)))
            out.append(
                (
                    abs(float(model.blur_mtf(f, 0.0))) * footprint,
                    abs(float(model.blur_mtf(0.0, f))) * footprint,
                )
            )
        return tuple(out)

    def reached(self, ids: Sequence[str]) -> tuple[str, ...]:
        """One line per pair of MTF at Nyquist stated and in the image (the more blurred
        axis), naming its bands; bands without blur are left out. ``ids`` are the bands'."""
        stated, got = self.mtf_at_native_nyquist_stated(), self.mtf_at_native_nyquist()
        groups: dict[tuple[str, str], list[str]] = {}
        for i, model in enumerate(self.models):
            if not model.is_identity:
                axis = int(stated[i][1] < stated[i][0])
                pair = (f"{stated[i][axis]:.2f}", f"{got[i][axis]:.2f}")
                groups.setdefault(pair, []).append(ids[i])
        if len(groups) > 3:  # a spectrometer: ranges
            names = [name for members in groups.values() for name in members]
            low, high = zip(*(min(groups), max(groups)), strict=True)
            groups = {(f"{low[0]} to {low[1]}", f"{high[0]} to {high[1]}"): names}
        return tuple(
            f"MTF at Nyquist, stated {pair[0]}, in the image {pair[1]}: {_named(names, ids)}"
            for pair, names in groups.items()
        )

    def unreached(self, ids: Sequence[str]) -> str | None:
        """What to warn about when the image's MTF differs from the stated blur by more than
        ``tolerance`` (default :data:`MTF_REACH_LIMIT`); None otherwise."""
        limit = MTF_REACH_LIMIT if self.tolerance is None else self.tolerance
        errors = self.mtf_errors()
        over = [i for i, error in enumerate(errors) if error > limit]
        if not over:
            return None
        return (
            f"the MTF of {_named([ids[i] for i in over], ids)} is up to "
            f"{max(errors):.3f} off the stated blur (limit {limit:g}): kernels without negative "
            "weights cannot follow a blur this narrow"
        )

    @property
    def half_width(self) -> int:
        """Pixels a kernel reaches to each side."""
        return int(self.kernels.shape[1]) // 2

    @property
    def is_identity(self) -> bool:
        """True when the image is what the renderer gives: no blur and no coarser band."""
        return all(m.is_identity for m in self.models) and all(b == 1 for b in self.blocks)

    def margin(self, rows: int, cols: int) -> int:
        """Pixels to render beyond every side of a ``(rows, cols)`` frame: the kernel's reach,
        and what completes the last blocks of the coarser bands."""
        if self.is_identity:
            return 0
        extra = max(max(-rows % b, -cols % b) for b in self.blocks)
        return self.half_width + extra

    def apply(self, images: ArrayLike, rows: int, cols: int, bands: Sequence[int]) -> FloatArray:
        """What the sensor's own pixels record, on the image grid.

        Args:
            images: ``(rows + 2 m, cols + 2 m, len(bands))`` with ``m = margin(rows, cols)``.
            rows, cols: the frame.
            bands: the band of each image.

        Returns:
            ``(rows, cols, len(bands))``: blurred, averaged over the band's blocks (aligned to
            the frame's top left corner) and repeated over them.
        """
        data = np.asarray(images, np.float64)
        margin, half = self.margin(rows, cols), self.half_width
        expected = (rows + 2 * margin, cols + 2 * margin, len(bands))
        if data.shape != expected:
            raise InstrumentShapeError(f"images must be {expected}, got {data.shape}")
        out = np.empty((rows, cols, len(bands)))
        for index, band in enumerate(bands):
            block = self.blocks[band]
            tall, wide = rows + (-rows % block), cols + (-cols % block)
            window = data[
                margin - half : margin + tall + half,
                margin - half : margin + wide + half,
                index : index + 1,
            ]
            blurred = apply_blur(window, self.kernels[band : band + 1])[:, :, 0]
            if block > 1:
                blurred = block_repeat(block_mean(blurred, block), block, rows, cols)
            out[:, :, index] = blurred
        return out


def blur_from_sensor(
    sensor: SensorSpec, *, image_gsd_m: float, full_gsd_m: float, altitude_m: float
) -> SensorBlur:
    """The blur of ``sensor`` on an image of pixels ``image_gsd_m`` wide.

    Args:
        sensor: the sensor document.
        image_gsd_m: the image's pixel on the ground at nadir, m.
        full_gsd_m: the camera's own pixel, m; larger images pixels (a preview) keep the blur's
            size on the ground.
        altitude_m: sensor height, m.

    Raises:
        InvalidInstrumentParameterError: a band's blur needs too wide a kernel, or (with a
            framing camera) a native size that is not a whole multiple of the camera's pixel.
    """
    stated = sensor.optics.blur
    aperture = sensor.optics.aperture_diameter_mm
    models, blocks, sizes, unknown, rounded = [], [], [], [], []
    for band in sensor.band_table():
        native = band.native_gsd_m or full_gsd_m
        ratio = native / full_gsd_m
        if ratio < 1 - 1e-6 or abs(ratio - round(ratio)) > 1e-6:
            raise InvalidInstrumentParameterError(
                f"band {band.id}: native_gsd_m ({native!r}) must be a whole multiple of the "
                f"camera's ground sampling distance at this altitude ({full_gsd_m:.6g} m)"
            )
        block = max(1, round(native / image_gsd_m))
        if band.native_gsd_m is not None and abs(block * image_gsd_m - native) > 1e-6 * native:
            rounded.append(band.id)
        scale = native / image_gsd_m
        entry: BandMtf | BandBlurParts | None = None
        if stated is not None:
            entry = stated.bands.get(band.id, _default(stated))
        model = BlurModel()
        optics = False
        if isinstance(entry, BandMtf):
            optics = True
            model = BlurModel(
                sigma_across_px=scale * gaussian_sigma_for_mtf_px(entry.across_track),
                sigma_along_px=scale * gaussian_sigma_for_mtf_px(entry.along_track),
            )
        elif entry is not None:
            optics = entry.diffraction or entry.gaussian_px > 0
            cutoff = None
            if entry.diffraction:
                assert aperture is not None  # noqa: S101 - the document's validator
                cutoff = diffraction_cutoff_cyc_px(
                    band.center_nm, aperture, image_gsd_m, altitude_m
                )
            model = BlurModel(
                cutoff_cyc_px=cutoff,
                sigma_across_px=scale * entry.gaussian_px,
                sigma_along_px=scale * entry.gaussian_px,
                jitter_px=scale * entry.jitter_px,
                smear_px=scale * entry.smear_px,
            )
        if not optics:
            unknown.append(band.id)
        models.append(model)
        blocks.append(block)
        sizes.append(block * image_gsd_m)
    return SensorBlur(
        tuple(models),
        tuple(blocks),
        tuple(sizes),
        tuple(unknown),
        blur_kernels(models),
        tuple(rounded),
        None if stated is None else stated.mtf_tolerance,
    )


def _named(names: Sequence[str], every: Sequence[str]) -> str:
    """Band ids for a message, short."""
    if len(names) == len(every):
        return "every band"
    if len(names) > 8:
        return f"{len(names)} bands ({names[0]} to {names[-1]})"
    return f"bands {', '.join(names)}"


def _default(blur: MtfBlur | PartsBlur) -> BandMtf | BandBlurParts:
    """What a band without an entry of its own has."""
    if isinstance(blur, MtfBlur):
        return BandMtf(across_track=blur.across_track, along_track=blur.along_track)
    return BandBlurParts(
        diffraction=blur.diffraction,
        gaussian_px=blur.gaussian_px,
        jitter_px=blur.jitter_px,
        smear_px=blur.smear_px,
    )
