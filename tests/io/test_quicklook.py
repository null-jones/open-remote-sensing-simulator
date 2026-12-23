"""WP-1.7d: tests for the quick-look PNG renderer (AC5, AC7 for PNG) and docs/guides/products.md
(AC9).

Conventions used below:

* ``decode`` returns the PNG's mode and an array ``(height, width, channels)``.
* Expected pixels are written out by hand with the arithmetic in a comment. The renderer's
  rounding rule is ``floor(255 t + 0.5)`` (round half up); see the module docstring.
* Per-channel stretch with percentiles ``(0, 100)`` maps a channel's minimum to 0 and its
  maximum to 255, which keeps hand computation simple.
"""

from __future__ import annotations

import hashlib
import io
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from PIL import Image
from tests.io.conftest import make_provenance, peak_allocation

import orss.io.quicklook as ql
from orss.errors import (
    InvalidProductError,
    TargetExistsError,
    UnsafePathError,
)
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    Quicklook,
    read_zarr,
    render_quicklook,
    write_quicklook,
    write_zarr,
)

MAGENTA = (255, 0, 255)
FULL = (0.0, 100.0)  # percentiles that map the channel minimum to 0 and maximum to 255


def decode(png: bytes) -> tuple[str, np.ndarray[Any, Any]]:
    image = Image.open(io.BytesIO(png))
    image.load()
    return image.mode, np.asarray(image)


def chunks(png: bytes) -> list[tuple[str, bytes]]:
    """Parse the PNG chunk list: 8-byte signature, then length, type, data, CRC."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    out = []
    pos = 8
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        ctype = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(ctype + data), "bad CRC"
        out.append((ctype.decode("ascii"), data))
        pos += 12 + length
    assert pos == len(png)
    return out


# Band b of PERMS is a permutation of 0..5 laid out over a 2 x 3 image, so with percentiles
# (0, 100) its output is PERMS[b] * 51 (0, 51, 102, 153, 204, 255): every band gives a
# different picture, so showing the wrong band changes the output.
PERMS = np.array(
    [
        [0, 1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1, 0],
        [0, 5, 1, 4, 2, 3],
        [3, 1, 4, 0, 5, 2],
    ],
    dtype=np.float64,
)


def perm_cube() -> np.ndarray[Any, Any]:
    cube = np.empty((2, 3, 4))
    for b in range(4):
        cube[:, :, b] = PERMS[b].reshape(2, 3)
    return cube


def perm_plane(b: int) -> np.ndarray[Any, Any]:
    return (PERMS[b].reshape(2, 3) * 51).astype(np.uint8)


TABLE = BandTable((450.0, 550.0, 650.0, 750.0))


# ------------------------------------------------------------------ task 1: hand pixels


def test_rgb_pixels_by_hand() -> None:
    """WP-1.7 AC5: three chosen bands give exactly the hand-computed RGB pixels.

    Bands (R, G, B) = (2, 0, 3); band 1 is a decoy. Percentiles (0, 100), so per channel
    t = (v - min) / (max - min) and out = floor(255 t + 0.5):
      G (band 0) = 10..60 step 10: t = 0, .2, .4, .6, .8, 1 -> 0, 51, 102, 153, 204, 255
      R (band 2) = [[0,2,1],[4,3,2]], max 4: t = 0, .5, .25 / 1, .75, .5
                   -> 0, 127.5+.5 -> 128, 63.75+.5 -> 64 / 255, 191.25+.5 -> 191, 128
      B (band 3) = [[100,50,0],[25,75,100]], max 100: t = 1, .5, 0 / .25, .75, 1
                   -> 255, 128, 0 / 64, 191, 255
    """
    cube = np.empty((2, 3, 4))
    cube[:, :, 0] = [[10, 20, 30], [40, 50, 60]]
    cube[:, :, 1] = 1.0
    cube[:, :, 2] = [[0, 2, 1], [4, 3, 2]]
    cube[:, :, 3] = [[100, 50, 0], [25, 75, 100]]
    result = render_quicklook(cube, bands=(2, 0, 3), percentiles=FULL)
    mode, pixels = decode(result.png)
    assert mode == "RGB"
    expected = [
        [[0, 0, 255], [128, 51, 128], [64, 102, 0]],
        [[255, 153, 64], [191, 204, 191], [128, 255, 255]],
    ]
    assert pixels.tolist() == expected
    assert (result.width, result.height) == (3, 2)  # width = columns, height = rows
    assert result.band_indices == (2, 0, 3)
    assert result.stretch == ((0.0, 4.0), (10.0, 60.0), (0.0, 100.0))


def test_grey_pixels_by_hand() -> None:
    """WP-1.7 AC5: one band renders as grey (R = G = B) with the hand-computed values."""
    cube = np.empty((2, 3, 4))
    cube[:, :, 0] = [[10, 20, 30], [40, 50, 60]]
    cube[:, :, 1:] = 0.0
    result = render_quicklook(cube, bands=0, percentiles=FULL)
    mode, pixels = decode(result.png)
    assert mode == "RGB"
    grey = [[0, 51, 102], [153, 204, 255]]
    assert pixels[:, :, 0].tolist() == grey
    assert (pixels[:, :, 0] == pixels[:, :, 1]).all()
    assert (pixels[:, :, 0] == pixels[:, :, 2]).all()
    assert result.band_indices == (0,)
    assert len(result.stretch) == 1


def test_rounding_rule_is_round_half_up() -> None:
    """WP-1.7 AC5: values landing exactly on a half round up (floor(255 t + 0.5)).

    Each case is exact in IEEE arithmetic (division and multiplication are correctly
    rounded on every platform): 1/510 * 255 = 0.5 and 1/102 * 255 = 2.5 exactly, so
    half-up gives 1 and 3, half-to-even would give 0 and 2 and floor would give 0 and 2;
    t = 1/2 gives 127.5 -> 128 (floor would give 127).
    """
    for top, value, expected in [(510.0, 1.0, 1), (102.0, 1.0, 3), (2.0, 1.0, 128)]:
        array = np.array([[0.0, value, top]])
        _, pixels = decode(render_quicklook(array, percentiles=FULL).png)
        assert pixels[0, 1, 0] == expected, (top, value)


def test_default_percentiles_by_hand() -> None:
    """WP-1.7 AC5: the default stretch is the 2nd and 98th percentile, linear method.

    Values 0..50 step 10 (n = 6): the p-th percentile sits at index p/100 * 5, so
    lo = 0 + 0.1 * 10 = 1 and hi = 40 + 0.9 * 10 = 49. Then t = (v - 1) / 48:
      0 -> clipped 0; 10 -> 9/48*255 = 47.81 -> 48; 20 -> 19/48*255 = 100.94 -> 101;
      30 -> 29/48*255 = 154.06 -> 154; 40 -> 39/48*255 = 207.19 -> 207; 50 -> clipped 255.
    (every case is at least 0.06 from a rounding boundary.)
    """
    array = np.array([[0.0, 10.0, 20.0], [30.0, 40.0, 50.0]])
    result = render_quicklook(array)
    _, pixels = decode(result.png)
    assert pixels[:, :, 0].tolist() == [[0, 48, 101], [154, 207, 255]]
    assert result.percentiles == (2.0, 98.0) == ql.DEFAULT_PERCENTILES
    assert result.stretch[0] == pytest.approx((1.0, 49.0), rel=1e-12, abs=0)


def test_two_dimensional_source_is_grey() -> None:
    """WP-1.7 AC5: a 2-D layer renders as grey and reports no band indices."""
    array = np.arange(6.0).reshape(2, 3)
    result = render_quicklook(array, percentiles=FULL)
    _, pixels = decode(result.png)
    assert pixels[:, :, 0].tolist() == [[0, 51, 102], [153, 204, 255]]
    assert result.band_indices == ()
    assert result.wavelength_nm is None


# ------------------------------------------------------------------ task 2: stretch


def test_percentile_ramp_clips_at_the_computed_positions() -> None:
    """WP-1.7 AC5: on the ramp 0..9999 the 2 and 98 percentiles fall where computed.

    lo = 0.02 * 9999 = 199.98 and hi = 0.98 * 9999 = 9799.02 (linear method). Below lo is 0,
    above hi is 255. Pixel k = 2500: t = 2300.02/9599.04 = .23961 -> 61.10 + .5 -> 61;
    k = 7500: t = 7300.02/9599.04 = .76049 -> 193.93 + .5 -> 194.
    Output is 0 while 255 t + .5 < 1, i.e. k < 199.98 + 9599.04 * .5/255 = 218.8 (k <= 218:
    219 pixels) and 255 once 255 t + .5 >= 255, i.e. k >= 199.98 + 9599.04 * 254.5/255 =
    9780.2 (k >= 9781: 219 pixels).
    """
    ramp = np.arange(10000.0).reshape(100, 100)
    result = render_quicklook(ramp)
    _, pixels = decode(result.png)
    flat = pixels[:, :, 0].reshape(-1)
    assert result.stretch[0] == pytest.approx((199.98, 9799.02), rel=1e-12, abs=0)
    assert (flat[:200] == 0).all()
    assert (flat[9800:] == 255).all()
    assert flat[2500] == 61
    assert flat[7500] == 194
    assert int((flat == 0).sum()) == 219
    assert int((flat == 255).sum()) == 219
    assert (np.diff(flat.astype(int)) >= 0).all()


def test_nan_and_inf_do_not_change_the_stretch_of_other_pixels() -> None:
    """WP-1.7 AC5: percentiles use finite values only; NaN/inf pixels do not move the stretch.

    The ramp's pixels keep identical output when NaN, +inf and -inf pixels are added
    elsewhere; those pixels are magenta (infinities are treated as no-data).
    """
    ramp = np.arange(10000.0).reshape(100, 100)
    reference = decode(render_quicklook(ramp).png)[1]
    padded = np.full((100, 103), np.nan)
    padded[:, :100] = ramp
    padded[0, 100] = np.inf
    padded[1, 100] = -np.inf
    padded[2, 101] = np.nan
    result = render_quicklook(padded)
    _, pixels = decode(result.png)
    assert (pixels[:, :100] == reference).all()
    assert (pixels[:, 100:] == MAGENTA).all()
    assert result.stretch[0] == render_quicklook(ramp).stretch[0]


def test_stretch_is_per_band_not_joint() -> None:
    """WP-1.7 AC5: each channel is stretched on its own percentiles (documented per band).

    Band 0 spans 0..1 and band 1 spans 0..1000. A joint stretch would leave band 0 near 0;
    per-band stretch makes both span 0..255 (their shapes are identical).
    """
    cube = np.empty((1, 5, 2))
    cube[0, :, 0] = np.arange(5) / 4.0
    cube[0, :, 1] = np.arange(5) * 250.0
    result = render_quicklook(cube, bands=(0, 1, 0), percentiles=FULL)
    _, pixels = decode(result.png)
    assert pixels[0, :, 0].tolist() == [0, 64, 128, 191, 255]  # t = 0, .25, .5, .75, 1
    assert pixels[0, :, 1].tolist() == pixels[0, :, 0].tolist()
    assert result.stretch == ((0.0, 1.0), (0.0, 1000.0), (0.0, 1.0))
    assert "per channel" in ql.__doc__.lower()


def test_constant_image_renders_mid_grey() -> None:
    """WP-1.7 AC5: zero range: no division by zero; every pixel is 0.5 -> 128 (documented)."""
    with np.errstate(all="raise"):
        result = render_quicklook(np.full((3, 4), 7.0))
    _, pixels = decode(result.png)
    assert (pixels == 128).all()
    assert result.stretch[0] == (7.0, 7.0)


def test_single_finite_pixel() -> None:
    """WP-1.7 AC5: one finite pixel among NaN: it is mid grey (lo == hi), the rest magenta."""
    array = np.full((2, 3), np.nan)
    array[1, 2] = -4.0
    _, pixels = decode(render_quicklook(array).png)
    assert pixels[1, 2].tolist() == [128, 128, 128]
    assert (pixels.reshape(-1, 3)[:5] == MAGENTA).all()


def test_all_nan_image_is_all_nodata() -> None:
    """WP-1.7 AC5: an all-NaN image is entirely the no-data colour; stretch reports NaN."""
    result = render_quicklook(np.full((2, 2), np.nan))
    _, pixels = decode(result.png)
    assert (pixels == MAGENTA).all()
    assert np.isnan(result.stretch[0][0])
    assert np.isnan(result.stretch[0][1])


def test_percentiles_zero_to_hundred_use_min_and_max() -> None:
    """WP-1.7 AC5: percentiles (0, 100) stretch between the minimum and maximum."""
    array = np.array([[5.0, 6.0, 9.0, 100.0]])
    result = render_quicklook(array, percentiles=(0, 100))
    assert result.stretch[0] == (5.0, 100.0)
    _, pixels = decode(result.png)
    assert pixels[0, 0, 0] == 0
    assert pixels[0, 3, 0] == 255
    assert pixels[0, 1, 0] == 3  # (6-5)/95*255 = 2.68 + .5 = 3.18 -> 3


@pytest.mark.parametrize(
    "percentiles",
    [
        (50.0, 50.0),  # low equal to high
        (98.0, 2.0),  # low above high
        (-1.0, 98.0),
        (2.0, 101.0),
        (float("nan"), 98.0),
        (2.0, float("inf")),
        (2.0,),
        (1.0, 2.0, 3.0),
        ("a", "b"),
    ],
)
def test_bad_percentiles_are_rejected(percentiles: Any) -> None:
    """WP-1.7 AC5: percentiles must satisfy 0 <= low < high <= 100."""
    with pytest.raises(InvalidProductError, match="percentiles"):
        render_quicklook(np.arange(6.0).reshape(2, 3), percentiles=percentiles)


# ------------------------------------------------------------------ task 3: bands


def test_band_selection_by_index() -> None:
    """WP-1.7 AC5: first, last and middle bands are the ones shown; duplicates are allowed."""
    cube = perm_cube()
    for bands in [(0, 1, 2), (3, 2, 1), (0, 0, 0), (1, 1, 3)]:
        _, pixels = decode(render_quicklook(cube, bands=bands, percentiles=FULL).png)
        for channel, band in enumerate(bands):
            assert (pixels[:, :, channel] == perm_plane(band)).all(), (bands, channel)
    _, grey = decode(render_quicklook(cube, bands=3, percentiles=FULL).png)
    assert (grey[:, :, 1] == perm_plane(3)).all()
    assert render_quicklook(cube, bands=[1, 2, 3]).band_indices == (1, 2, 3)


def test_band_index_types() -> None:
    """WP-1.7 AC5: NumPy integers are accepted wherever Python ints are (found a bug)."""
    cube = perm_cube()
    a = render_quicklook(cube, bands=np.int64(2), percentiles=FULL)
    b = render_quicklook(cube, bands=2, percentiles=FULL)
    assert a.png == b.png
    c = render_quicklook(cube, bands=np.array([3, 2, 1]), percentiles=FULL)
    assert c.band_indices == (3, 2, 1)


@pytest.mark.parametrize(
    "bands",
    [4, -1, (0, 1, 4), (0, -1, 2), (0, 1), (0, 1, 2, 3), (), 1.0, (0, 1, 2.0), True, "a"],
)
def test_bad_band_indices_are_rejected(bands: Any) -> None:
    """WP-1.7 AC5: out of range, negative (no wrap-around), wrong count or type: rejected."""
    with pytest.raises(InvalidProductError):
        render_quicklook(perm_cube(), bands=bands)


def test_band_selection_by_wavelength() -> None:
    """WP-1.7 AC5: each wavelength picks the band with the nearest centre.

    Centres 450, 550, 650, 750. Exact match 650 -> 2; 560 -> 1 (10 vs 90 away); 749.9 -> 3;
    a tie (500: 50 nm from both 450 and 550) goes to the lower index, 0; outside the span,
    the nearest end band (300 -> 0, 2000 -> 3).
    """
    cube = perm_cube()
    cases = [(650.0, 2), (560.0, 1), (749.9, 3), (500.0, 0), (600.0, 1), (300.0, 0), (2000.0, 3)]
    for wavelength, band in cases:
        result = render_quicklook(
            cube, band_table=TABLE, wavelength_nm=wavelength, percentiles=FULL
        )
        assert result.band_indices == (band,), wavelength
        assert result.wavelength_nm == (TABLE.centre_nm[band],)
        _, pixels = decode(result.png)
        assert (pixels[:, :, 0] == perm_plane(band)).all()
    result = render_quicklook(
        cube, band_table=TABLE, wavelength_nm=(751, 551, 451), percentiles=FULL
    )
    assert result.band_indices == (3, 1, 0)
    _, pixels = decode(result.png)
    for channel, band in enumerate((3, 1, 0)):
        assert (pixels[:, :, channel] == perm_plane(band)).all()


def test_numpy_scalar_wavelengths() -> None:
    """WP-1.7 AC5: NumPy float scalars are accepted as wavelengths (found a bug)."""
    cube = perm_cube()
    expected = render_quicklook(cube, band_table=TABLE, wavelength_nm=650.0).png
    assert render_quicklook(cube, band_table=TABLE, wavelength_nm=np.float32(650.0)).png == expected
    assert render_quicklook(cube, band_table=TABLE, wavelength_nm=np.float64(650.0)).png == expected
    three = render_quicklook(cube, band_table=TABLE, wavelength_nm=np.array([751.0, 551.0, 451.0]))
    assert three.band_indices == (3, 1, 0)


def test_default_bands_use_red_green_blue_wavelengths() -> None:
    """WP-1.7 AC5: with a band table the default RGB is the bands nearest 640, 550, 460 nm."""
    result = render_quicklook(perm_cube(), band_table=TABLE, percentiles=FULL)
    assert result.band_indices == (2, 1, 0)  # 640 -> 650, 550 -> 550, 460 -> 450
    _, pixels = decode(result.png)
    for channel, band in enumerate((2, 1, 0)):
        assert (pixels[:, :, channel] == perm_plane(band)).all()
    assert ql.DEFAULT_RGB_WAVELENGTHS_NM == (640.0, 550.0, 460.0)


def test_band_selection_errors() -> None:
    """WP-1.7 AC5: a layer without a band table cannot be chosen by wavelength, and cannot be
    defaulted unless it has one band; mixed or malformed selections are rejected."""
    cube = perm_cube()
    with pytest.raises(InvalidProductError, match="band table"):
        render_quicklook(cube, wavelength_nm=550.0)
    with pytest.raises(InvalidProductError, match="no band table"):
        render_quicklook(cube)
    with pytest.raises(InvalidProductError, match="either bands or wavelength_nm"):
        render_quicklook(cube, band_table=TABLE, bands=0, wavelength_nm=550.0)
    with pytest.raises(InvalidProductError, match="one wavelength or three"):
        render_quicklook(cube, band_table=TABLE, wavelength_nm=(500.0, 600.0))
    with pytest.raises(InvalidProductError):
        render_quicklook(cube, band_table=TABLE, wavelength_nm=-5.0)
    with pytest.raises(InvalidProductError, match="2-D"):
        render_quicklook(np.zeros((2, 2)), bands=0)
    with pytest.raises(InvalidProductError, match="2-D"):
        render_quicklook(np.zeros((2, 2)), wavelength_nm=500.0)
    with pytest.raises(InvalidProductError, match="band_table has 2 bands"):
        render_quicklook(cube, band_table=BandTable((1.0, 2.0)))
    with pytest.raises(InvalidProductError, match="BandTable"):
        render_quicklook(cube, band_table=[450, 550, 650, 750])  # type: ignore[arg-type]
    with pytest.raises(InvalidProductError, match="3-D"):
        render_quicklook(np.zeros((2, 2)), band_table=TABLE)


def test_three_d_single_band_and_two_band_defaults() -> None:
    """WP-1.7 AC5: a one-band cube defaults to grey; a two-band cube without a table must
    be told which band; a table with only two bands needs an explicit choice too."""
    one = np.arange(6.0).reshape(2, 3, 1)
    result = render_quicklook(one, percentiles=FULL)
    assert result.band_indices == (0,)
    two = np.arange(12.0).reshape(2, 3, 2)
    with pytest.raises(InvalidProductError):
        render_quicklook(two)
    with pytest.raises(InvalidProductError):
        render_quicklook(two, band_table=BandTable((500.0, 600.0)))
    assert render_quicklook(two, bands=1).band_indices == (1,)


# ------------------------------------------------------------------ layers as sources


def layer_product() -> Product:
    cube = perm_cube().astype(np.float32)
    dn = (perm_cube() * 100).astype(np.uint16)
    dn[0, 0, :] = 4095  # nodata
    return Product(
        (
            Layer("radiance", cube, LayerKind.RADIANCE, "W m-2 sr-1 nm-1", TABLE),
            Layer("dn", dn, LayerKind.DIGITAL_NUMBER, "DN", TABLE, nodata=4095),
        ),
        make_provenance(),
    )


def test_layer_and_zarr_layer_sources(tmp_path: Path) -> None:
    """WP-1.7 AC5: Layer, lazily read ZarrLayer and plain array give identical bytes."""
    product = layer_product()
    path = write_zarr(product, tmp_path, "p.zarr", keep_dtype=True)
    stored = read_zarr(path)
    plain = render_quicklook(product["radiance"].data, band_table=TABLE, percentiles=FULL)
    from_layer = render_quicklook(product["radiance"], percentiles=FULL)
    from_zarr = render_quicklook(stored["radiance"], percentiles=FULL)
    assert plain.png == from_layer.png == from_zarr.png
    assert from_layer.band_indices == (2, 1, 0)


def test_integer_nodata_layer() -> None:
    """WP-1.7 AC5: an integer layer's nodata value is shown as no-data and ignored by the
    stretch; the same via a plain array with ``nodata=``.

    The DN cube is PERMS * 100 with pixel (0, 0) = 4095 in every band. Without that pixel,
    band 0 has values {100..500} * ... : the remaining five pixels hold PERMS values
    1..5 (x 100), so lo = 100 and hi = 500 under (0, 100) and t = (v - 100) / 400.
    """
    product = layer_product()
    result = render_quicklook(product["dn"], bands=0, percentiles=FULL)
    _, pixels = decode(result.png)
    assert pixels[0, 0].tolist() == list(MAGENTA)
    assert result.stretch[0] == (100.0, 500.0)
    # band 0 is 0..5 across (0,0),(0,1),(0,2),(1,0),(1,1),(1,2); values 100,200,300,400,500
    # at pixels 1..5: t = 0, .25, .5, .75, 1 -> 0, 64, 128, 191, 255
    assert [
        pixels[0, 1, 0],
        pixels[0, 2, 0],
        pixels[1, 0, 0],
        pixels[1, 1, 0],
        pixels[1, 2, 0],
    ] == [
        0,
        64,
        128,
        191,
        255,
    ]
    again = render_quicklook(
        product["dn"].data, band_table=TABLE, nodata=4095, bands=0, percentiles=FULL
    )
    assert again.png == result.png
    # Without a nodata value 4095 is an ordinary (very bright) sample.
    plain = render_quicklook(product["dn"].data, bands=0, percentiles=FULL)
    assert decode(plain.png)[1][0, 0].tolist() == [255, 255, 255]


def test_layer_source_rejects_overrides() -> None:
    """WP-1.7 AC5: band_table and nodata come from a layer; passing them is an error."""
    product = layer_product()
    with pytest.raises(InvalidProductError, match="come from the layer"):
        render_quicklook(product["radiance"], band_table=TABLE)
    with pytest.raises(InvalidProductError, match="come from the layer"):
        render_quicklook(product["dn"], nodata=1)


# ------------------------------------------------------------------ task 4: nodata colours


def test_nan_is_magenta_and_excluded_from_the_stretch() -> None:
    """WP-1.7 AC5: NaN pixels are exactly (255, 0, 255) and a NaN in any channel makes the
    pixel no-data; the other channels' stretch still uses their own finite values."""
    cube = perm_cube()
    cube[0, 1, 1] = np.nan  # only band 1 is NaN at this pixel
    result = render_quicklook(cube, bands=(0, 1, 2), percentiles=FULL)
    _, pixels = decode(result.png)
    assert pixels[0, 1].tolist() == list(MAGENTA)
    # band 0 still stretches over all six of its finite values: 0..5
    assert result.stretch[0] == (0.0, 5.0)
    assert result.stretch[1] == (0.0, 5.0)  # band 1 without its NaN: {5,3,2,1,0}


def test_infinities_are_nodata() -> None:
    """WP-1.7 AC5: +inf and -inf are no-data (magenta), not clipped extremes (documented)."""
    array = np.array([[0.0, 1.0, 2.0, np.inf, -np.inf]])
    _, pixels = decode(render_quicklook(array, percentiles=FULL).png)
    assert pixels[0, 3].tolist() == list(MAGENTA)
    assert pixels[0, 4].tolist() == list(MAGENTA)
    assert pixels[0, 2].tolist() == [255, 255, 255]


def test_custom_nodata_colour() -> None:
    """WP-1.7 AC5: nodata_rgb sets the colour exactly; bad values are rejected."""
    array = np.array([[0.0, np.nan, 1.0]])
    _, pixels = decode(render_quicklook(array, nodata_rgb=(1, 2, 3), percentiles=FULL).png)
    assert pixels[0, 1].tolist() == [1, 2, 3]
    for bad in [(1, 2), (1, 2, 256), (1, 2, -1), (1.0, 2, 3), (True, 2, 3)]:
        with pytest.raises(InvalidProductError, match="nodata_rgb"):
            render_quicklook(array, nodata_rgb=bad)  # type: ignore[arg-type]


def test_transparent_nodata_is_distinct_from_a_real_magenta_pixel() -> None:
    """WP-1.7 AC5: with transparent_nodata the output is RGBA, no-data has alpha 0 (and RGB
    0, 0, 0) and every real pixel has alpha 255, even one whose colour is exactly magenta.

    In the opaque default, a real pixel with R = 255, G = 0, B = 255 is the same colour as
    no-data: the alpha channel is the unambiguous alternative.
    """
    cube = np.empty((1, 3, 3))
    cube[0, :, 0] = [0.0, 1.0, np.nan]  # R: 0, 255, no-data
    cube[0, :, 1] = [1.0, 0.0, 1.0]  # G: 255, 0, 255
    cube[0, :, 2] = [0.0, 1.0, 1.0]  # B: 0, 255, 255
    result = render_quicklook(cube, bands=(0, 1, 2), percentiles=FULL, transparent_nodata=True)
    mode, pixels = decode(result.png)
    assert mode == "RGBA"
    assert result.mode == "RGBA"
    assert pixels[0, 1].tolist() == [255, 0, 255, 255]  # a real magenta pixel, opaque
    assert pixels[0, 2].tolist() == [0, 0, 0, 0]  # NaN in R: transparent
    assert pixels[0, 0].tolist() == [0, 255, 0, 255]
    flat = render_quicklook(cube, bands=(0, 1, 2), percentiles=FULL).png
    assert decode(flat)[1][0, 1].tolist() == list(MAGENTA)  # same colour as no-data
    assert decode(flat)[1][0, 2].tolist() == list(MAGENTA)


def test_bool_mask_renders_as_zero_and_one() -> None:
    """WP-1.7 AC5: a bool array is 0 and 1: False -> 0, True -> 255; all True -> mid grey."""
    mask = np.array([[False, True, True, False]])
    _, pixels = decode(render_quicklook(mask).png)
    assert pixels[0, :, 0].tolist() == [0, 255, 255, 0]
    _, constant = decode(render_quicklook(np.ones((2, 2), dtype=bool)).png)
    assert (constant == 128).all()


# ------------------------------------------------------------------ task 5: gamma


def test_gamma() -> None:
    """WP-1.7 AC5: gamma 1 is the identity; gamma g maps t to t ** (1 / g).

    Pixel t = 0.5 (values 0, 1, 2): gamma 2 -> .5 ** .5 = .70711 -> 180.31 + .5 -> 180;
    gamma .5 -> .5 ** 2 = .25 -> 63.75 + .5 -> 64. Gamma leaves 0 and 255 alone.
    """
    array = np.array([[0.0, 1.0, 2.0]])
    base = render_quicklook(array, percentiles=FULL)
    assert render_quicklook(array, percentiles=FULL, gamma=1).png == base.png
    assert decode(base.png)[1][0, :, 0].tolist() == [0, 128, 255]
    assert decode(render_quicklook(array, percentiles=FULL, gamma=2.0).png)[1][
        0, :, 0
    ].tolist() == [
        0,
        180,
        255,
    ]
    assert decode(render_quicklook(array, percentiles=FULL, gamma=0.5).png)[1][
        0, :, 0
    ].tolist() == [
        0,
        64,
        255,
    ]
    assert render_quicklook(array, gamma=2.0).gamma == 2.0


@pytest.mark.parametrize("gamma", [0, -1.0, float("nan"), float("inf"), True, "2"])
def test_bad_gamma_is_rejected(gamma: Any) -> None:
    """WP-1.7 AC5: gamma must be a finite number above zero."""
    with pytest.raises(InvalidProductError, match="gamma"):
        render_quicklook(np.arange(4.0).reshape(2, 2), gamma=gamma)


# ------------------------------------------------------------------ task 6: size limits


def test_large_image_is_block_averaged_within_the_limit() -> None:
    """WP-1.7 AC5: 5000 x 3000 (rows x cols) is reduced by f = ceil(5000/1024) = 5 to
    1000 rows x 600 columns; a 20000 x 2 image by f = 20 to 1000 x 1."""
    result = render_quicklook(np.zeros((5000, 3000), dtype=np.float32))
    assert (result.width, result.height, result.downsample_factor) == (600, 1000, 5)
    assert decode(result.png)[1].shape == (1000, 600, 3)
    thin = render_quicklook(np.zeros((20000, 2), dtype=np.float32))
    assert (thin.width, thin.height, thin.downsample_factor) == (1, 1000, 20)
    wide = render_quicklook(np.zeros((2, 20000), dtype=np.float32))
    assert (wide.width, wide.height) == (1000, 1)
    smaller = render_quicklook(np.zeros((8, 40)), max_dim=16)  # f = ceil(40/16) = 3 -> 3 x 14
    assert (smaller.height, smaller.width) == (3, 14)


def test_image_within_the_limit_is_not_resampled() -> None:
    """WP-1.7 AC5: at exactly max_dim the factor is 1 and pixels are unchanged; one pixel more
    triggers a factor of 2."""
    ramp = np.arange(1024 * 4.0).reshape(4, 1024)
    result = render_quicklook(ramp, percentiles=FULL)
    assert (result.width, result.height, result.downsample_factor) == (1024, 4, 1)
    pixels = decode(result.png)[1][:, :, 0]
    # t = v / 4095: pixel (3, 1023) is the maximum, (0, 0) the minimum, (2, 0) = 2048:
    # t = 2048/4095 = .50012 -> 127.53 + .5 = 128.03 -> 128.
    assert (pixels[0, 0], pixels[3, 1023], pixels[2, 0]) == (0, 255, 128)
    over = render_quicklook(np.zeros((4, 1025)))
    assert (over.width, over.height, over.downsample_factor) == (513, 2, 2)


def test_block_average_pixels_by_hand() -> None:
    """WP-1.7 AC5: each output pixel is the mean of the valid samples in its f x f block.

    4 x 4 with max_dim 2 (f = 2): block means [[3, 10], [2, 20]]:
      (0+2+4+6)/4 = 3; 10; (1+1+1+5)/4 = 2; the last block is 20, 20, 20, NaN -> 20 (the NaN
      is left out of the mean). Stretch (0, 100): lo = 2, hi = 20, t = (m - 2) / 18:
      3 -> 14.17 + .5 -> 14; 10 -> 113.33 + .5 -> 113; 2 -> 0; 20 -> 255.
    """
    array = np.array(
        [
            [0.0, 2.0, 10.0, 10.0],
            [4.0, 6.0, 10.0, 10.0],
            [1.0, 1.0, 20.0, 20.0],
            [1.0, 5.0, 20.0, np.nan],
        ]
    )
    result = render_quicklook(array, max_dim=2, percentiles=FULL)
    assert result.downsample_factor == 2
    assert result.stretch[0] == (2.0, 20.0)
    _, pixels = decode(result.png)
    assert pixels[:, :, 0].tolist() == [[14, 113], [0, 255]]


def test_edge_blocks_and_empty_blocks() -> None:
    """WP-1.7 AC5: partial edge blocks average only their own samples; a block with no valid
    sample is no-data.

    3 x 3, max_dim 2 -> 2 x 2 output of blocks rows {0,1}/{2} x cols {0,1}/{2}:
    means 0, 4, 8, 12 (the corner block is the single sample 12). Under (0, 100) with
    lo = 0 and hi = 12: 0 -> 0, 4 -> 85, 8 -> 170, 12 -> 255.
    """
    array = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 4.0], [8.0, 8.0, 12.0]])
    _, pixels = decode(render_quicklook(array, max_dim=2, percentiles=FULL).png)
    assert pixels[:, :, 0].tolist() == [[0, 85], [170, 255]]
    holes = array.copy()
    holes[:2, :2] = np.nan
    _, pixels = decode(render_quicklook(holes, max_dim=2, percentiles=FULL).png)
    assert pixels[0, 0].tolist() == list(MAGENTA)


def test_infinities_are_left_out_of_block_means() -> None:
    """WP-1.7 AC5: when downsampling, +/-inf samples are left out of the block mean like NaN.

    One 2 x 2 block [[1, 2], [3, inf]] has mean (1 + 2 + 3) / 3 = 2; the other block is
    [[4, 4], [4, 4]] = 4. Under (0, 100): lo = 2, hi = 4 -> pixels 0 and 255.
    """
    array = np.array([[1.0, 2.0, 4.0, 4.0], [3.0, np.inf, 4.0, 4.0]])
    result = render_quicklook(array, max_dim=2, percentiles=FULL)
    assert result.downsample_factor == 2
    assert result.stretch[0] == (2.0, 4.0)
    assert decode(result.png)[1][0, :, 0].tolist() == [0, 255]


@pytest.mark.parametrize("max_dim", [0, -1, ql.MAX_DIM_LIMIT + 1, 10**9, 2.0, True, None])
def test_bad_max_dim_is_rejected(max_dim: Any) -> None:
    """WP-1.7 AC5: max_dim must be an int from 1 to 8192."""
    with pytest.raises(InvalidProductError, match="max_dim"):
        render_quicklook(np.zeros((2, 2)), max_dim=max_dim)


def test_large_input_uses_bounded_memory() -> None:
    """WP-1.7 AC5: a 9000 x 9000 float32 view (0.32 GB as float32, 0.65 GB as float64) is
    reduced block by block: peak Python-tracked memory stays far below one float64 copy."""
    big = np.broadcast_to(np.float32(3.0), (9000, 9000))  # no memory behind it
    with peak_allocation() as peak:
        result = render_quicklook(big)
    assert result.downsample_factor == 9
    assert peak() < 300 * 2**20


# ------------------------------------------------------------------ task 7: memory vs disk


def test_write_quicklook_matches_in_memory_bytes(tmp_path: Path) -> None:
    """WP-1.7 AC5: the file holds exactly the bytes of the in-memory PNG."""
    result = render_quicklook(perm_cube(), bands=(0, 1, 2))
    path = write_quicklook(result, tmp_path, "q.png")
    assert path == tmp_path.resolve() / "q.png"
    assert path.read_bytes() == result.png
    assert sorted(p.name for p in tmp_path.iterdir()) == ["q.png"]  # no temporary left


def test_write_quicklook_overwrite_and_unsafe_names(tmp_path: Path) -> None:
    """WP-1.7 AC6: no overwrite without the flag; unsafe names refused; no partial files."""
    first = render_quicklook(perm_cube(), bands=(0, 1, 2))
    second = render_quicklook(perm_cube(), bands=(3, 2, 1))
    write_quicklook(first, tmp_path, "q.png")
    with pytest.raises(TargetExistsError):
        write_quicklook(second, tmp_path, "q.png")
    assert (tmp_path / "q.png").read_bytes() == first.png
    write_quicklook(second, tmp_path, "q.png", overwrite=True)
    assert (tmp_path / "q.png").read_bytes() == second.png
    for bad in ["../q.png", "a/b.png", ".hidden.png", ""]:
        with pytest.raises(UnsafePathError):
            write_quicklook(first, tmp_path, bad)
    with pytest.raises(InvalidProductError, match="Quicklook"):
        write_quicklook(b"\x89PNG", tmp_path, "r.png")  # type: ignore[arg-type]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["q.png"]


# ------------------------------------------------------------------ task 8: determinism


def test_png_has_only_image_chunks() -> None:
    """WP-1.7 AC7 for PNG: the file is IHDR, IDAT..., IEND and nothing else: no tIME, tEXt,
    iTXt, zTXt, eXIf, gAMA, sRGB, iCCP or software tag anywhere in the bytes."""
    for kwargs in [{}, {"transparent_nodata": True}]:
        result = render_quicklook(perm_cube(), bands=(0, 1, 2), **kwargs)
        listing = chunks(result.png)
        types = [t for t, _ in listing]
        assert types[0] == "IHDR"
        assert types[-1] == "IEND"
        assert set(types[1:-1]) == {"IDAT"}
        width, height, depth, colour, comp, filt, interlace = struct.unpack(
            ">IIBBBBB", listing[0][1]
        )
        assert (width, height, depth, comp, filt, interlace) == (3, 2, 8, 0, 0, 0)
        assert colour == (6 if kwargs else 2)  # RGBA or RGB
        for needle in [b"tIME", b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"Software", b"Pillow"]:
            assert needle not in result.png
        assert listing[-1][1] == b""


def test_rendering_is_deterministic() -> None:
    """WP-1.7 AC5/AC7: identical input and options give identical bytes, whatever the source
    type, and across calls (no clock, no randomness)."""
    cube = perm_cube()
    a = render_quicklook(cube, bands=(0, 1, 2)).png
    b = render_quicklook(cube.copy(), bands=(0, 1, 2)).png
    c = render_quicklook(np.asfortranarray(cube), bands=[0, 1, 2]).png
    assert a == b == c
    assert render_quicklook(cube, bands=(0, 1, 2), gamma=1.0, max_dim=1024).png == a
    assert render_quicklook(cube, bands=(0, 1, 2), percentiles=(1, 99)).png != a  # options matter


# SHA-256 of the same image's decompressed scanline data (filter bytes + pixels). This does
# not depend on the zlib implementation, only on Pillow's filter choice and the pixels.
FIXED_INPUT_SCANLINES_SHA256 = "a93ee4a96f12be66c1205309a5c8f60dcdcec7831d9cbc29137881a0a05863e9"


def fixed_input_png() -> bytes:
    ramp = (np.arange(16 * 16 * 3, dtype=np.float64) % 97).reshape(16, 16, 3)
    ramp[3, 4, 1] = np.nan
    return render_quicklook(ramp, bands=(0, 1, 2), percentiles=(1, 99)).png


def test_png_scanlines_are_stable() -> None:
    """WP-1.7 AC7: the decompressed image data of a fixed input matches a recorded hash.

    This hash depends on the pixel values and Pillow's per-row filter choice but not on the
    zlib build, so it is expected to be identical across platforms and zlib versions; it
    would change if the renderer's maths, orientation or colour handling changed.
    """
    data = b"".join(d for t, d in chunks(fixed_input_png()) if t == "IDAT")
    assert hashlib.sha256(zlib.decompress(data)).hexdigest() == FIXED_INPUT_SCANLINES_SHA256


def test_png_decoded_pixels_of_a_fixed_input_and_bytes_repeat() -> None:
    """WP-1.7g finding 5: no assertion depends on the zlib or Pillow build's compressed bytes.

    The fixed input is a 2 x 2 grey ramp 0, 1, 2, 3 with one NaN appended in a 3rd column,
    percentiles (0, 100): lo = 0 and hi = 3 over the valid pixels, t = v / 3, so the levels
    are floor(255 * t + 0.5) = 0, 85 (255/3 = 85 exactly), 170, 255 and the NaN is magenta.
    Determinism is asserted as two writes in the same environment giving identical bytes.
    """
    ramp = np.array([[0.0, 1.0, np.nan], [2.0, 3.0, 3.0]])
    first = render_quicklook(ramp, percentiles=FULL).png
    mode, pixels = decode(first)
    assert mode == "RGB"
    expected_grey = [[0, 85, None], [170, 255, 255]]
    for r, row in enumerate(expected_grey):
        for c, level in enumerate(row):
            want = list(MAGENTA) if level is None else [level] * 3
            assert pixels[r, c].tolist() == want
    assert render_quicklook(ramp.copy(), percentiles=FULL).png == first


# ------------------------------------------------------------------ task 9: validation


@pytest.mark.parametrize(
    "array",
    [
        np.zeros(5),
        np.zeros((2, 2, 2, 2)),
        np.zeros((0, 3)),
        np.zeros((3, 0)),
        np.zeros((2, 2, 0)),
        np.zeros((2, 2), dtype=complex),
        np.zeros((2, 2), dtype="U3"),
        np.zeros((2, 2), dtype=object),
        np.zeros((2, 2), dtype="datetime64[s]"),
    ],
)
def test_bad_arrays_are_rejected(array: Any) -> None:
    """WP-1.7 AC5: wrong dimensionality, empty, and non-real dtypes raise InvalidProductError."""
    with pytest.raises(InvalidProductError):
        render_quicklook(array, bands=0)


@pytest.mark.parametrize("source", [[[1.0, 2.0]], "image.png", None, 3.0])
def test_bad_sources_are_rejected(source: Any) -> None:
    """WP-1.7 AC5: only a Layer, ZarrLayer or NumPy array is a source."""
    with pytest.raises(InvalidProductError, match="source"):
        render_quicklook(source)


def test_bad_nodata_option() -> None:
    """WP-1.7 AC5: nodata for a plain array must be an int (floats use NaN)."""
    for bad in [1.5, True, "a", float("nan")]:
        with pytest.raises(InvalidProductError, match="nodata"):
            render_quicklook(np.zeros((2, 2), dtype=np.int16), nodata=bad)  # type: ignore[arg-type]


def test_other_numeric_dtypes_render() -> None:
    """WP-1.7 AC5: every real dtype works and gives the same pixels as its float64 copy."""
    base = np.array([[0, 1, 2], [3, 4, 5]])
    reference = render_quicklook(base.astype(np.float64), percentiles=FULL).png
    for dtype in [
        np.uint8,
        np.int8,
        np.uint16,
        np.int16,
        np.int32,
        np.uint64,
        np.float32,
        np.float16,
    ]:
        assert render_quicklook(base.astype(dtype), percentiles=FULL).png == reference, dtype
    big_endian = render_quicklook(base.astype(">f8"), percentiles=FULL).png
    assert big_endian == reference


def test_read_only_and_memmap_inputs_are_not_modified() -> None:
    """WP-1.7 AC5: rendering never modifies its input."""
    cube = perm_cube()
    cube[0, 0, 0] = np.nan
    before = cube.copy()
    cube.flags.writeable = False
    render_quicklook(cube, bands=(0, 1, 2))
    assert np.array_equal(cube, before, equal_nan=True)


# ------------------------------------------------------------------ task 10: property test


@settings(
    max_examples=80,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    data=hnp.arrays(
        np.float64,
        st.tuples(st.integers(1, 6), st.integers(1, 6), st.just(3)),
        elements=st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False, width=32),
    ),
    nan_mask=hnp.arrays(bool, st.tuples(st.integers(6, 6), st.integers(6, 6), st.just(3))),
)
def test_property_output_shape_determinism_and_monotonicity(
    data: np.ndarray[Any, Any], nan_mask: np.ndarray[Any, Any]
) -> None:
    """WP-1.7 AC5: for random cubes with random NaN placement the PNG has the right size and
    mode, is deterministic, no-data is exactly the pixels with a NaN, and each channel's
    output is monotone in its input (the darkest finite pixel is never brighter than the
    brightest)."""
    rows, cols, _ = data.shape
    cube = data.copy()
    cube[nan_mask[:rows, :cols, :]] = np.nan
    first = render_quicklook(cube, bands=(0, 1, 2))
    again = render_quicklook(cube, bands=(0, 1, 2))
    assert first.png == again.png
    mode, pixels = decode(first.png)
    assert mode == "RGB"
    assert pixels.shape == (rows, cols, 3)
    invalid = np.isnan(cube).any(axis=2)
    assert ((pixels == MAGENTA).all(axis=2) >= invalid).all()
    assert (pixels[invalid] == MAGENTA).all()
    for channel in range(3):
        values = cube[:, :, channel][~invalid]
        out = pixels[:, :, channel][~invalid].astype(int)
        if values.size < 2:
            continue
        order = np.argsort(values, kind="stable")
        assert (np.diff(out[order]) >= 0).all()
        assert out[np.argmin(values)] <= out[np.argmax(values)]
        assert out.min() >= 0
        assert out.max() <= 255


# ------------------------------------------------------------------ AC9: documentation

PRODUCTS_DOC = Path(__file__).resolve().parents[2] / "docs" / "guides" / "products.md"


def doc_python_blocks() -> list[str]:
    text = PRODUCTS_DOC.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.DOTALL | re.MULTILINE)


def test_doc_examples_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.7 AC9: every fenced python block in docs/guides/products.md runs, in order, in one
    namespace, in an empty working directory, so the page cannot drift from the code."""
    blocks = doc_python_blocks()
    assert len(blocks) >= 6
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {"__name__": "products_doc"}
    for index, block in enumerate(blocks):
        try:
            exec(compile(block, f"products.md block {index}", "exec"), namespace)  # noqa: S102
        except Exception as exc:  # pragma: no cover - only on drift
            raise AssertionError(
                f"docs/guides/products.md python block {index} failed: {exc}"
            ) from exc


def test_doc_states_quicklook_defaults() -> None:
    """WP-1.7 AC9: the page states the quick-look's actual defaults (kept in step with code)."""
    text = PRODUCTS_DOC.read_text(encoding="utf-8")
    assert f"{ql.DEFAULT_PERCENTILES[0]:g}" in text
    assert "98" in text
    assert str(ql.DEFAULT_MAX_DIM) in text
    assert "per channel" in text.lower()
    assert "255, 0, 255" in text
    for provenance_field in [
        "schema_version",
        "software_name",
        "software_version",
        "renderer_name",
        "renderer_version",
        "input_documents_hash",
        "seed",
        "spectra",
        "extra",
    ]:
        assert f"`{provenance_field}`" in text, provenance_field
    for layer_kind in ["radiance", "reflectance", "transfer", "digital_number", "mask", "truth"]:
        assert f"`{layer_kind}`" in text, layer_kind


def test_quicklook_dataclass_is_frozen() -> None:
    """WP-1.7 AC5: the returned Quicklook is immutable."""
    result = render_quicklook(np.zeros((2, 2)))
    assert isinstance(result, Quicklook)
    with pytest.raises(AttributeError):
        result.png = b""  # type: ignore[misc]
