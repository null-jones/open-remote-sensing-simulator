"""The noise rule of a dataset and the measured figures behind it, in one place.

**Measuring.** A chip's run draws each of the four groups of the renderer's noise estimate as
its own set of samples (run document ``noise_independent``), so the product is their mean and
the scatter between them is its noise. No sample is spent twice. A chip records, per region and
judged band, the median noise of a pixel divided by :data:`MEDIAN_OF_TRUE`, beside the
sensor's own.

**The rule.** A set is not for release if, in any chip, the renderer's noise is above the
sensor's in a region that :data:`HELD` names for the chip's recipe. Other regions that are
above are named on the card. The rule does not fail a build.

**Checked** against 8 renders that differ only in their light paths: the recorded figure was
0.93 to 1.01 of the true noise where a region has hundreds of pixels (0.80 in a lawn's sunlit
ground at 840 nm).

**The table.** :data:`SAMPLES_NEEDED` was measured on 2026-12-22 (8 renders per sample count,
128 pixels, one car park and one lawn scene, without sensor blur, which only lowers noise). See
docs/datasets.md. Measure it again when the renderer's noise changes.
"""

__all__ = [
    "HELD",
    "MEDIAN_OF_TRUE",
    "MIN_PIXELS",
    "NOISE_RATIO",
    "REGIONS",
    "SAMPLES_NEEDED",
    "region_name",
]

NOISE_RATIO = 1.0
"""The most the renderer's noise may be of the sensor's."""
REGIONS = ("sunlit_ground", "shadowed_ground", "vehicles", "other_objects")
HELD = {
    "car_park": ("sunlit_ground", "shadowed_ground", "vehicles"),
    "lawn": ("sunlit_ground",),
}
"""The regions that keep a set from release. A lawn's shade and its trees stay noisier than the
sensor at any sample count that can be afforded, so they are named and accepted."""
MIN_PIXELS = 100
"""A region of fewer pixels is not judged in a chip; sunlit ground is, however small."""
MEDIAN_OF_TRUE = 0.888
"""The median, over pixels, of a standard error from four independent sets, over the true
standard error: ``sqrt(2.366 / 3)``, the median of a chi-square with three degrees of freedom
over its degrees."""
SAMPLES_NEEDED = {
    "car_park": {"sunlit_ground": 16, "vehicles": 64, "shadowed_ground": 190},
    "lawn": {"sunlit_ground": 16, "shadowed_ground": 1300, "other_objects": 2800},
}
"""Samples per pixel at which the worst band of a region came to the sensor's noise; above 128
an extrapolation. The car park's shadow is from renders with independent sets, as the chips'
own."""


def region_name(region: str) -> str:
    return region.replace("_", " ")
