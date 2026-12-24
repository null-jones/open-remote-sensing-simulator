"""The noise rule of a dataset and the measured figures behind it, in one place.

**Measuring.** A chip's run draws each of the four groups of the renderer's noise estimate as
its own set of samples (run document ``noise_independent``), so the product is their mean and
the scatter between them is its noise. No sample is spent twice. A chip records, per region and
judged band, the median noise of a pixel divided by :data:`MEDIAN_OF_TRUE` (``render``), the root
mean square of the same layer (``render_rms``) and the sensor's own.

**The rule.** The aim is renderer noise at most the sensor's. A set is not for release if, in
any chip, ``render_rms`` is above :data:`NOISE_LIMIT` of the sensor's in a region that
:data:`HELD` names for the chip's recipe. Other regions are judged by the median, and those that
are above are named on the card.
The rule does not fail a build.

**Why the root mean square.** Where few paths carry the noise most pixels' four groups see none
of it, and the median reads far too low (sunlit vehicles at 840 nm: 0.70 of the true noise, the
root mean square 0.91 to 0.97).

**Why below 1.** :data:`MEDIAN_OF_TRUE` holds for normal errors. A path tracer's are heavy
tailed, so the recorded median reads low: with the default blur, against 10 and 10 renders at
64 pixels (review of 886d318), 0.81 to 1.03 of the true noise (560 and 840 nm: car park sunlit
0.98, 0.98; car park shade 0.88, 0.86, single chips 0.79 to 0.96; vehicles 0.90, 0.92; lawn
sunlit 1.03, 0.81). The mean recorded variance was 1.00 and 1.02 of the true one at 840 nm, so
the four-group estimate itself is sound.

**The table.** :data:`SAMPLES_NEEDED` is without sensor blur, which only lowers noise, scaled from
one measured ratio to :data:`NOISE_LIMIT`. The held regions are by ``render_rms``, from one car
park chip at 64 samples and one lawn chip at 32 (dataset seed 2027, scenes 1 and 0, with the
shadow split, 2026-12-23). The lawn's shade and trees are older, from 8 renders per sample count
judged by a typical pixel, as such regions still are. With blur the same car park chip needs about
85 samples for its vehicles. The terminal's figures are from four chips of
the guide's 0.3 to 0.5 m terminal document (dataset seed 1) at 64 samples with the default blur,
2026-12-23; the containers' from four chips at 32 samples, two at 0.3 to 0.4 m (1.86 and
1.89 times the sensor's noise at 840 nm) and two at 5 m (2.02 and 2.55, which would ask 180 to
290). See docs/guides/datasets.md. Measure it again when the renderer's
noise changes.
"""

__all__ = [
    "HELD",
    "MEDIAN_OF_TRUE",
    "MIN_PIXELS",
    "NOISE_LIMIT",
    "REGIONS",
    "SAMPLES_NEEDED",
    "region_name",
]

NOISE_LIMIT = 0.85
"""The most the recorded renderer noise may be of the sensor's."""
REGIONS = (
    "sunlit_ground",
    "shadowed_ground",
    "vehicles",
    "containers",
    "trees_and_shrubs",
    "other_objects",
)
"""``containers`` have a region of their own: dark paints and thin edges make them noisier than
the roofs and kerbs they would otherwise hide among."""
HELD = {
    "car_park": ("sunlit_ground", "shadowed_ground", "vehicles"),
    "lawn": ("sunlit_ground",),
    "terminal": ("sunlit_ground",),
    # what a saved scene holds is not known: only its ground holds a set back
    "site": ("sunlit_ground",),
}
"""The regions that keep a set from release. A lawn's shade, and trees and shrubs anywhere, stay
noisier than the sensor at any sample count that can be afforded, so they are named and
accepted."""
MIN_PIXELS = 100
"""A region of fewer pixels is not judged in a chip; sunlit ground is, however small."""
MEDIAN_OF_TRUE = 0.888
"""The median, over pixels, of a standard error from four independent sets, over the true
standard error: ``sqrt(2.366 / 3)``, the median of a chi-square with three degrees of freedom
over its degrees."""
SAMPLES_NEEDED = {
    "car_park": {"sunlit_ground": 36, "vehicles": 370, "shadowed_ground": 110},
    "lawn": {"sunlit_ground": 28, "shadowed_ground": 1800, "trees_and_shrubs": 3900},
    "terminal": {"sunlit_ground": 14, "shadowed_ground": 9, "vehicles": 200, "containers": 160},
}
"""Samples per pixel at which the worst band of a region comes to :data:`NOISE_LIMIT`; above 128
an extrapolation. The car park's shadow is from renders with independent sets, as the chips'
own."""


def region_name(region: str) -> str:
    return region.replace("_", " ")
