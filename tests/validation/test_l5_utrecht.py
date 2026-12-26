"""WP-2.16d: the comparison of the two Utrechts, on made-up pictures only.

The pictures are made here with numbers of their own; no file of the study is read. The oracles
are how the pictures were made: a shift by whole samples of a finer grid, a spectrum of a stated
slope, a Gaussian blur of a stated width integrated over pixels.
"""

from __future__ import annotations

import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from validation.l5 import crops, jp2, synthetic
from validation.l5 import utrecht as u
from validation.l5 import utrecht_edges as e
from validation.l5 import utrecht_measures as m
from validation.l5 import utrecht_register as r

from orss.geo.frames import from_utm
from orss.osm import read_osm

FloatArray = NDArray[np.float64]
SIZE = u.SIZE_PX
#: the made-up fields: squares of 36 pixels turned by this, degrees
TILT_DEG = 17.0
FIELDS = [(60.0, 60.0), (60.0, 180.0), (180.0, 70.0)]
REPLICATES = 40
ALL_PASS = {f"B{i}": "pass" for i in range(1, 8)}
#: reflectance of the ten bands
SPECTRA = {
    "soil": [0.13, 0.14, 0.15, 0.17, 0.20, 0.22, 0.23, 0.24, 0.25, 0.18],
    "grass": [0.10, 0.11, 0.08, 0.14, 0.30, 0.37, 0.39, 0.41, 0.22, 0.12],
    "water": [0.09, 0.07, 0.05, 0.045, 0.03, 0.03, 0.025, 0.02, 0.012, 0.008],
    "asphalt": [0.14, 0.13, 0.12, 0.125, 0.13, 0.135, 0.14, 0.145, 0.15, 0.14],
    "roofs": [0.15, 0.17, 0.21, 0.23, 0.26, 0.27, 0.28, 0.29, 0.31, 0.27],
}


def smooth_noise(rng: np.random.Generator, size: int, sigma: float) -> FloatArray:
    field = ndimage.gaussian_filter(rng.standard_normal((size, size)), sigma, mode="wrap")
    return field / field.std()


def field_corners(middle: tuple[float, float]) -> list[tuple[float, float]]:
    a = math.radians(TILT_DEG)
    x, y = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    return [
        (middle[0] + 18 * (i * x[0] + j * y[0]), middle[1] + 18 * (i * x[1] + j * y[1]))
        for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]


def field_edges_px() -> list[r.Edge]:
    out: list[r.Edge] = []
    for middle in FIELDS:
        corners = field_corners(middle)
        out += [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    return out


def scene() -> tuple[FloatArray, dict[str, FloatArray]]:
    """A made-up picture and its class shares: turned grass fields on soil, blocks of water,
    asphalt and roofs, a little texture and blur."""
    fine = 4
    centre = (np.arange(SIZE * fine) + 0.5) / fine
    x, y = np.meshgrid(centre, centre)
    a = math.radians(TILT_DEG)
    masks = {k: np.zeros(x.shape, bool) for k in SPECTRA}
    for cx, cy in FIELDS:
        along = (x - cx) * math.cos(a) + (y - cy) * math.sin(a)
        across = -(x - cx) * math.sin(a) + (y - cy) * math.cos(a)
        masks["grass"] |= (np.abs(along) <= 18) & (np.abs(across) <= 18)
    for name, left, top in (("water", 110, 20), ("asphalt", 120, 120), ("roofs", 190, 180)):
        masks[name] |= (x >= left) & (x < left + 30) & (y >= top) & (y < top + 30)
    rng = np.random.default_rng(1)
    for _ in range(150):
        left, top = rng.uniform(0, SIZE - 6, 2)
        name = ("water", "asphalt", "roofs")[int(rng.integers(3))]
        if not any(math.dist((left, top), f) < 45 for f in FIELDS):
            masks[name] |= (x >= left) & (x < left + 6) & (y >= top) & (y < top + 6)
    taken = np.zeros(x.shape, bool)
    for name in ("grass", "water", "asphalt", "roofs"):
        masks[name] &= ~taken
        taken |= masks[name]
    masks["soil"] = ~taken
    share = {k: v.reshape(SIZE, fine, SIZE, fine).mean(axis=(1, 3)) for k, v in masks.items()}
    picture = sum(share[k][..., None] * np.array(SPECTRA[k]) for k in SPECTRA)
    picture = picture * (1 + 0.02 * smooth_noise(rng, SIZE, 1.0)[..., None])
    picture = ndimage.gaussian_filter(picture, (0.5, 0.5, 0))
    shares = {k: share.get(k, np.zeros((SIZE, SIZE))) for k in r.CLASSES}
    return picture, shares


@pytest.fixture(scope="module")
def base() -> tuple[FloatArray, dict[str, FloatArray]]:
    return scene()


def run_compare(
    simulated: FloatArray, real: FloatArray, shares: dict[str, FloatArray]
) -> dict[str, Any]:
    results, _ = m.compare(simulated, real, shares, field_edges_px(), replicates=REPLICATES)
    return results


def failed(results: dict[str, Any]) -> set[str]:
    return {f"B{i}" for i in range(1, 8) if results[f"B{i}"]["status"] != "pass"}


# ------------------------------------------------------------- each measure's known answer


def test_a_known_shift_is_found_to_005_pixel() -> None:
    """WP-2.16d registration: made by whole samples of a grid ten times finer, so that the
    shift (1.4 east, -0.7 south) owes nothing to the code's own resampling. 0.05 pixel is the
    brief's tolerance."""
    fine = 10
    field = smooth_noise(np.random.default_rng(3), 100 * fine, 8.0)

    def pixels(a: FloatArray) -> FloatArray:
        return a.reshape(100, fine, 100, fine).mean(axis=(1, 3))

    here = np.repeat(pixels(field)[..., None], 10, axis=2)
    there = np.repeat(pixels(np.roll(field, (-7, 14), (0, 1)))[..., None], 10, axis=2)
    assert r.find_shift(here, there) == pytest.approx((1.4, -0.7), abs=0.05)


@pytest.mark.parametrize("beta", [1.5, 2.5])
def test_a_known_slope_is_found_to_005(beta: float) -> None:
    """WP-2.16d B5: amplitudes f^(-beta/2) and random phases give a power spectrum of slope
    -beta. 0.05 is the brief's; the Hann window's mixing of frequencies is the error."""
    n = 244
    f = np.hypot(np.fft.fftfreq(n, 10.0)[:, None], np.fft.fftfreq(n, 10.0)[None, :])
    f[0, 0] = 1.0
    noise = np.random.default_rng(4).standard_normal((n, n))
    phase = np.angle(np.fft.fft2(noise))
    picture = np.fft.ifft2(f ** (-beta / 2) * np.exp(1j * phase)).real
    frequency, power = m.radial_spectrum(m.power_2d(picture))
    assert m.slope(frequency, power) == pytest.approx(-beta, abs=0.05)


def edge_image(angle_deg: float, sigma_px: float) -> tuple[FloatArray, r.Edge]:
    """A step from 0.1 to 0.4 across a line, blurred by a Gaussian and then integrated over
    pixels, by sums on a grid 20 times finer."""
    size, fine = 60, 20
    c = (np.arange(size * fine) + 0.5) / fine - size / 2
    a = math.radians(angle_deg)
    d = c[None, :] * -math.sin(a) + c[:, None] * math.cos(a)
    blurred = ndimage.gaussian_filter(np.where(d > 0, 0.4, 0.1), sigma_px * fine, mode="nearest")
    pixels = blurred.reshape(size, fine, size, fine).mean(axis=(1, 3))
    ax, ay, middle = math.cos(a) * 20, math.sin(a) * 20, size / 2
    return pixels, ((middle - ax, middle - ay), (middle + ax, middle + ay))


@pytest.mark.parametrize(("angle", "sigma"), [(8.0, 0.3), (23.0, 0.6), (67.0, 0.9)])
def test_a_known_blur_gives_its_mtf_to_002(angle: float, sigma: float) -> None:
    """WP-2.16d B7: a Gaussian of known width, then pixel integration. The MTF at Nyquist is
    exp(-pi^2 sigma^2 / 2) times the pixel's 2/pi; 0.02 is the brief's."""
    picture, edge = edge_image(angle, sigma)
    found = e.fit_edge(picture, edge)
    assert found is not None
    expected = math.exp(-(math.pi**2) * sigma**2 / 2) * 2 / math.pi
    assert found["mtf"] == pytest.approx(expected, abs=0.02)


def test_an_edge_without_a_step_is_not_used() -> None:
    picture = 0.2 + 0.01 * np.random.default_rng(1).standard_normal((60, 60))
    assert e.fit_edge(picture, ((10.0, 20.0), (50.0, 30.0))) is None
    assert e.fit_edge(picture, ((100.0, 100.0), (130.0, 130.0))) is None


def test_offset_and_contrast_are_measured_exactly() -> None:
    """WP-2.16d B1, B4: a picture stretched about its mean and moved by a constant, against
    itself. 1e-12 and 1e-9 are rounding of the sums."""
    real = 0.2 + 0.02 * np.random.default_rng(5).standard_normal((100, 100, 10))
    mean = real.mean(axis=(0, 1))
    blocks = m.Blocks.make((100, 100), 20)
    means, contrasts = m.b1_b4(mean + 1.3 * (real - mean) + 0.011, real, blocks)
    for name in r.BANDS:
        assert means["bands"][name]["difference"] == pytest.approx(0.011, abs=1e-12)
    for name in r.CONTRAST_BANDS:
        assert contrasts["bands"][name]["ratio"] == pytest.approx(1.3, abs=1e-9)
    assert (means["status"], contrasts["status"]) == ("pass", "pass")


def test_the_shifted_correlations_are_pearson_s() -> None:
    """WP-2.16d B6: the Fourier sums against numpy's correlation of rolled arrays, with no
    data in one of them."""
    a, b = np.random.default_rng(6).standard_normal((2, 40, 48))
    b[3:9, 5:11] = np.nan
    got = m.shifted_correlations(a, b)
    good = np.isfinite(b)
    for shift in ((0, 0), (5, 7), (39, 20)):
        expected = np.corrcoef(np.roll(a, shift, (0, 1))[good], b[good])[0, 1]
        assert got[shift] == pytest.approx(expected, abs=1e-9)
    assert m.far_shifts((40, 48))[0, 20]
    assert not m.far_shifts((40, 48))[0, 19]


def test_pure_pixels_keep_a_pixel_from_borders() -> None:
    share = np.zeros((10, 10))
    share[2:8, 2:8] = 0.95
    assert r.pure_pixels(share).sum() == 16


# ---------------------------------------------------------------------- the seven together


def test_an_image_compared_with_itself_passes_all_seven(
    base: tuple[FloatArray, dict[str, FloatArray]],
) -> None:
    """WP-2.16d: itself passes B1 to B7, with shift 0."""
    picture, shares = base
    results = run_compare(picture, picture, shares)
    assert failed(results) == set()
    assert results["registration"]["length_m"] < 0.5
    assert results["B7"]["difference"] == pytest.approx(0, abs=1e-6)


def test_a_shift_of_200_m_fails_b6(base: tuple[FloatArray, dict[str, FloatArray]]) -> None:
    """WP-2.16d: moved by 200 m. B6 itself fails; the whole comparison, whose registration
    cannot take that out, gives no pass either (the verdicts are withheld at the limit)."""
    picture, shares = base
    moved = r.inner(np.roll(picture, 20, axis=1))
    there = r.inner(picture)
    assert m.b6(moved, there, m.Blocks.make((244, 244), 20))["status"] == "fail"
    results = run_compare(np.roll(picture, 20, axis=1), picture, shares)
    assert results["B6"]["status"] in ("fail", "withheld")


def test_a_wrong_mean_fails_b1_alone(base: tuple[FloatArray, dict[str, FloatArray]]) -> None:
    """WP-2.16d: every band 0.07 too bright (no limit reaches 0.07 here). A constant moves no
    contrast, slope, correlation or edge; the medians and angles of B2 and B3 are computed
    from the same values and may follow."""
    picture, shares = base
    results = run_compare(picture + 0.07, picture, shares)
    assert "B1" in failed(results)
    assert failed(results) <= {"B1", "B2", "B3"}


def test_a_wrong_contrast_fails_b4(base: tuple[FloatArray, dict[str, FloatArray]]) -> None:
    """WP-2.16d: 1.7 times the contrast about the same mean (the limit is 1.5). Much more
    would turn dark water negative and upset NDVI."""
    picture, shares = base
    mean = picture.mean(axis=(0, 1))
    results = run_compare(mean + 1.7 * (picture - mean), picture, shares)
    assert "B4" in failed(results)
    assert failed(results) <= {"B2", "B3", "B4"}


def test_a_wrong_spectrum_fails_b2_and_b3(
    base: tuple[FloatArray, dict[str, FloatArray]],
) -> None:
    """WP-2.16d: grass alone, its red edge, near and short-wave infrared pulled down, B04 and
    B08 (which B5 to B7 use) left as they are."""
    picture, shares = base
    wrong = picture.copy()
    grass = shares["grass"] > 0.5
    for band in ("B05", "B06", "B07", "B8A", "B11", "B12"):
        wrong[grass, r.band(band)] *= 0.4
    results = run_compare(wrong, picture, shares)
    assert results["B2"]["classes"]["grass"]["pass"] is False
    assert results["B3"]["classes"]["grass"]["pass"] is False
    assert {"B2", "B3"} <= failed(results) <= {"B1", "B2", "B3", "B4"}


def test_a_wrong_sharpness_fails_b7(base: tuple[FloatArray, dict[str, FloatArray]]) -> None:
    """WP-2.16d: the same ground seen less sharply (0.8 pixel more blur). B5 sees it too
    (less power at short wavelengths); B1, B4 and B6 do not."""
    picture, shares = base
    soft = ndimage.gaussian_filter(picture, (0.8, 0.8, 0))
    results = run_compare(soft, picture, shares)
    assert results["B7"]["difference"] < -0.1
    assert {"B7"} <= failed(results) <= {"B5", "B7"}


def test_too_few_edges_and_no_pure_pixels_are_not_computed(
    base: tuple[FloatArray, dict[str, FloatArray]],
) -> None:
    picture, shares = base
    none = {k: np.zeros_like(v) for k, v in shares.items()}
    results, _ = m.compare(picture, picture, none, field_edges_px()[:2], replicates=10)
    for name in ("B2", "B3", "B7"):
        assert results[name]["status"] == "not_computed"


# ------------------------------------------------------------------- map, seal, whole path


def osm_text() -> str:
    """The made-up fields as a map, in latitude and longitude."""
    nodes, ways = [], []
    number = 1
    for field, middle in enumerate(FIELDS):
        refs = []
        for column, row in field_corners(middle):
            lat, lon = from_utm(
                synthetic.WEST_M + 10 * column,
                synthetic.NORTH_M - 10 * row,
                zone=31,
                south=False,
            )
            nodes.append(f'<node id="{number}" lat="{float(lat):.9f}" lon="{float(lon):.9f}"/>')
            refs.append(number)
            number += 1
        inner = "".join(f'<nd ref="{r}"/>' for r in [*refs, refs[0]])
        ways.append(f'<way id="{field + 1}">{inner}<tag k="landuse" v="meadow"/></way>')
    return f'<?xml version="1.0"?><osm version="0.6">{"".join(nodes + ways)}</osm>'


def test_field_edges_come_from_the_map(tmp_path: Path) -> None:
    """WP-2.16d B7: the twelve sides of the three made-up fields, to 0.01 pixel."""
    path = tmp_path / "made-up.osm"
    path.write_text(osm_text(), "utf-8")
    found = e.field_edges(read_osm(path))
    assert len(found) == 12
    for side in field_edges_px():
        ends = np.array(sorted(side, key=sum))
        assert any(np.allclose(sorted(e, key=sum), ends, rtol=0, atol=0.01) for e in found)


def jp2_bytes(values: NDArray[np.uint16]) -> bytes:
    """A lossless 15-bit JPEG 2000 (as ``test_l5_data`` makes them)."""
    stored = values.astype(np.int64) + (1 << 15) - (1 << 14)
    buffer = io.BytesIO()
    Image.fromarray(stored.astype(np.uint16)).save(buffer, "JPEG2000", irreversible=False)
    data = bytearray(buffer.getvalue())
    data[data.index(b"\xff\x4f\xff\x51") + 42] = 14
    data[data.index(b"ihdr") + 14] = 14
    return bytes(data)


def stand_in(folder: Path, picture: FloatArray) -> None:
    """The real folder's layout with made-up numbers: ten band files on a grid that starts at
    the study area, and the two metadata files."""
    folder.mkdir(parents=True)
    sizes = {10: SIZE, 20: SIZE // 2, 60: SIZE // 6}
    size_xml = "".join(
        f'<Size resolution="{r}"><NROWS>{n}</NROWS><NCOLS>{n}</NCOLS></Size>'
        for r, n in sizes.items()
    )
    positions = "".join(
        f'<Geoposition resolution="{r}"><ULX>{synthetic.WEST_M:.0f}</ULX>'
        f"<ULY>{synthetic.NORTH_M:.0f}</ULY><XDIM>{r}</XDIM><YDIM>-{r}</YDIM></Geoposition>"
        for r in sizes
    )
    values = "<VALUES>30 30</VALUES><VALUES>30 30</VALUES>"
    step = '<COL_STEP unit="m">5000</COL_STEP><ROW_STEP unit="m">5000</ROW_STEP>'
    sun = "".join(
        f"<{k}>{step}<Values_List>{values}</Values_List></{k}>" for k in ("Zenith", "Azimuth")
    )
    (folder / "MTD_TL.xml").write_text(
        '<?xml version="1.0"?><T><SENSING_TIME>2025-06-12T10:46:00Z</SENSING_TIME>'
        "<HORIZONTAL_CS_CODE>EPSG:32631</HORIZONTAL_CS_CODE>"
        f"<Tile_Geocoding>{size_xml}{positions}</Tile_Geocoding>"
        f"<Sun_Angles_Grid>{sun}</Sun_Angles_Grid></T>",
        "utf-8",
    )
    twenty = {"B05", "B06", "B07", "B8A", "B11", "B12"}
    entries, offsets = "", ""
    for name in r.BANDS:
        number = synthetic.BANDS.index(name)
        resolution = 20 if name in twenty else 10
        entries += (
            f'<Spectral_Information bandId="{number}"><RESOLUTION>{resolution}</RESOLUTION>'
            "<Wavelength><MIN>400</MIN></Wavelength><Spectral_Response><STEP>1</STEP>"
            "<VALUES>1 1</VALUES></Spectral_Response></Spectral_Information>"
        )
        offsets += f'<RADIO_ADD_OFFSET band_id="{number}">-1000</RADIO_ADD_OFFSET>'
        layer = picture[..., r.band(name)]
        if resolution == 20:
            layer = layer.reshape(SIZE // 2, 2, SIZE // 2, 2).mean(axis=(1, 3))
        digital = np.rint(layer * 10000 + 1000).astype(np.uint16)
        (folder / f"T31UFT_20250612T103701_{name}.jp2").write_bytes(jp2_bytes(digital))
    (folder / "MTD_MSIL1C.xml").write_text(
        '<?xml version="1.0"?><P><QUANTIFICATION_VALUE>10000</QUANTIFICATION_VALUE>'
        f"<SPACECRAFT_NAME>Made-up</SPACECRAFT_NAME>{offsets}<U>0.97</U>{entries}</P>",
        "utf-8",
    )


def made_up_picture(folder: Path, picture: FloatArray) -> Path:
    folder.mkdir(parents=True)
    whole = np.zeros((SIZE, SIZE, len(synthetic.BANDS)), np.float32)
    for name in r.BANDS:
        whole[..., synthetic.BANDS.index(name)] = picture[..., r.band(name)]
    path = folder / "synthetic_utrecht.npz"
    np.savez_compressed(path, toa_reflectance=whole, bands=np.array(synthetic.BANDS))
    return path


def made_up_run(folder: Path, shares: dict[str, FloatArray]) -> Path:
    """The tiles of a run, as :mod:`validation.l5.synthetic` leaves them."""
    (folder / "main").mkdir(parents=True)
    materials = ["grass", "water", "asphalt", "clay_tile_roof", "sand"]
    named = [shares[k] for k in ("grass", "water", "asphalt", "roofs")]
    layers = np.stack([*named, 1 - sum(named) - shares["woods"]], axis=-1).astype(np.float32)
    margin, side, last = 6, synthetic.TILE_PX, synthetic.TILES - 1
    padded = np.pad(layers, ((margin, margin), (margin, margin), (0, 0)), mode="edge")

    def span(k: int) -> slice:
        low = margin + k * side - (margin if k == 0 else 0)
        return slice(low, margin + (k + 1) * side + (margin if k == last else 0))

    for row in range(synthetic.TILES):
        for column in range(synthetic.TILES):
            np.savez_compressed(
                folder / "main" / f"tile_{row}_{column}.npz",
                abundance=padded[span(row), span(column)],
                _materials=np.array(json.dumps(materials)),
            )
    return folder


def numbers_of(npz: Path) -> str:
    """The committed numbers of a made-up picture: its band means."""
    with np.load(npz) as data:
        means = data["toa_reflectance"].astype(np.float64).mean(axis=(0, 1))
    return json.dumps(
        {"toa_reflectance": {b: {"mean": v} for b, v in zip(synthetic.BANDS, means, strict=True)}}
    )


def committed_store(
    folder: Path, run: Path | None = None, pictures: dict[str, Path] | None = None
) -> Path:
    """A repository of its own with the files of :data:`u.BEFORE` committed."""
    folder.mkdir()
    for name in u.BEFORE:
        (folder / name).write_text("made up\n", "utf-8")
    if run is not None:
        assert pictures is not None
        for key, name in u.NUMBERS.items():
            (folder / name).write_text(numbers_of(pictures[key]), "utf-8")
        u.write_masks(run, folder / "masks-out", pictures, folder)

    def git(*arguments: str) -> None:
        subprocess.run(
            ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com",
             "-c", "commit.gpgsign=false", *arguments],
            check=True,
            capture_output=True,
        )  # fmt: skip

    git("init", "-q")
    git("add", *u.BEFORE)
    git("commit", "-q", "-m", "made up")
    return folder


def test_without_unseal_nothing_of_the_real_folder_is_opened(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.16d seal: refused with a reason, before the real folder is read."""
    monkeypatch.setattr(u, "read_real", lambda _: pytest.fail("the real folder was read"))
    code = u.main(
        ["--synthetic", str(tmp_path / "s.npz"), "--abundance", str(tmp_path),
         "--real", str(tmp_path / "sentinel2" / "utrecht"), "--out", str(tmp_path / "out")]
    )  # fmt: skip
    assert code == 2
    assert "--unseal" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_unseal_needs_the_files_committed_and_unchanged(tmp_path: Path) -> None:
    """WP-2.16d seal: a changed or missing file refuses."""
    store = committed_store(tmp_path / "store")
    assert set(u.check_unsealed(True, store, ())) == set(u.BEFORE)
    for name in u.BEFORE:
        (store / name).write_text("changed\n", "utf-8")
        with pytest.raises(jp2.SealedImageError, match=name):
            u.check_unsealed(True, store, ())
        (store / name).write_text("made up\n", "utf-8")
    (store / u.BEFORE[0]).unlink()
    with pytest.raises(jp2.SealedImageError):
        u.check_unsealed(True, store, ())
    with pytest.raises(jp2.SealedImageError, match="--unseal"):
        u.check_unsealed(False, store, ())


def test_masks_of_another_run_are_refused(
    base: tuple[FloatArray, dict[str, FloatArray]], tmp_path: Path
) -> None:
    """WP-2.16d: only the masks whose checksum is committed."""
    _, shares = base
    run = made_up_run(tmp_path / "run", shares)
    picture = made_up_picture(tmp_path / "picture", base[0])
    store = committed_store(tmp_path / "store", run, {"first": picture, "second": picture})
    got = u.checked_shares(run, store)
    np.testing.assert_allclose(got["grass"], shares["grass"], atol=1e-6)
    other = dict(shares, grass=shares["grass"] * 0.5)
    with pytest.raises(ValueError, match="checksum"):
        u.checked_shares(made_up_run(tmp_path / "other", other), store)


def test_the_whole_path_on_a_stand_in_gives_the_same_bytes(
    base: tuple[FloatArray, dict[str, FloatArray]], tmp_path: Path
) -> None:
    """WP-2.16d entry point: JPEG 2000 reading included; same input and seed, same bytes; both
    pictures through the same masks."""
    picture, shares = base
    stand_in(tmp_path / "real", picture)
    first = made_up_picture(tmp_path / "first", picture)
    second = made_up_picture(tmp_path / "second", picture * 1.01)
    run = made_up_run(tmp_path / "run", shares)
    (tmp_path / "map.osm").write_text(osm_text(), "utf-8")
    store = committed_store(tmp_path / "store", run, {"first": first, "second": second})
    for out in ("a", "b"):
        results = u.run(
            first, second, run, tmp_path / "real", tmp_path / out, osm=tmp_path / "map.osm",
            unseal=True, stored=store, code=(), replicates=REPLICATES,
        )  # fmt: skip
    for other in (None, first):  # one picture, or not the recorded one
        with pytest.raises(ValueError, match="SHA-256"):
            u.run(
                first, other, run, tmp_path / "real", tmp_path / "c", osm=tmp_path / "map.osm",
                unseal=True, stored=store, code=(),
            )  # fmt: skip
    assert (tmp_path / "a" / "results.json").read_bytes() == (
        tmp_path / "b" / "results.json"
    ).read_bytes()
    assert results["headline"] == "second"
    one, two = (results["pictures"][k] for k in ("first", "second"))
    assert one["masks"] == two["masks"]
    assert results["field_edges"]["count"] == 12
    assert results["field_edges"]["lengths_m"] == pytest.approx([360.0] * 12, abs=0.1)
    text = (tmp_path / "a" / "results.json").read_text("utf-8")
    for word in ("field_edges_px", "offset_px", "sigma_px", '"lat', '"lon'):
        assert word not in text
    assert one["masks"]["pure_pixels"]["grass"] > r.MIN_PURE
    # the digital numbers round to 0.0001, so the first is very nearly the real one
    assert {k: v.split(",")[0] for k, v in one["limits"].items()} == ALL_PASS
    assert one["limits"]["B2"] == "pass, 4 of 5 classes judged"
    assert one["limits"]["B3"] == "pass, 3 of 5 classes judged"
    for number in (1, 2, 6):
        assert (tmp_path / "a" / f"figure{number}.png").is_file()
        assert (tmp_path / "a" / f"figure{number}_first.png").is_file()
    for number in (5, 7):
        svg = (tmp_path / "a" / f"figure{number}.svg").read_text("utf-8")
        for text in ("Copernicus Sentinel data 2025", "OpenStreetMap contributors", "Simulated"):
            assert text in svg
        assert number == 7 or "4 of 5 classes judged" in svg


def test_a_real_folder_is_read_exactly_and_a_missing_band_refused(
    base: tuple[FloatArray, dict[str, FloatArray]], tmp_path: Path
) -> None:
    picture, _ = base
    stand_in(tmp_path / "real", picture)
    # half a digital number
    np.testing.assert_allclose(
        u.read_real(tmp_path / "real", unsealed=True)[..., 0], picture[..., 0], atol=6e-5
    )
    (tmp_path / "real" / "T31UFT_20250612T103701_B08.jp2").unlink()
    with pytest.raises(crops.CropError, match="B08"):
        u.read_real(tmp_path / "real", unsealed=True)


def test_a_run_without_its_tiles_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="abundance"):
        u.read_shares(tmp_path)


def test_the_command_writes_the_masks(
    base: tuple[FloatArray, dict[str, FloatArray]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.16d: the masks' checksum is written where it is committed, the raster elsewhere."""
    picture, shares = base
    run = made_up_run(tmp_path / "run", shares)
    npz = made_up_picture(tmp_path / "picture", picture)
    for name in u.NUMBERS.values():
        (tmp_path / name).write_text(numbers_of(npz), "utf-8")
    monkeypatch.setattr(u, "STORED", tmp_path)
    arguments = ["--write-masks", "--abundance", str(run), "--out", str(tmp_path / "o"),
                 "--synthetic", str(npz), "--second", str(npz)]  # fmt: skip
    assert u.main(arguments) == 0
    record = json.loads((tmp_path / u.MASKS).read_text("utf-8"))
    assert record["pure_pixels_before_shift"]["grass"] > r.MIN_PURE
    assert (tmp_path / "o" / "utrecht_masks.npz").is_file()


@pytest.mark.parametrize("way", ["folder", "link_to_folder", "link_to_file", "tile_name"])
def test_the_sealed_product_is_known_however_it_is_reached(tmp_path: Path, way: str) -> None:
    """WP-2.16d seal: by the resolved path of the folder or of a file in it, or by its tile's
    names; no window or projection changes it."""
    sealed = tmp_path / "data" / "Sentinel2" / "utrecht"
    sealed.mkdir(parents=True)
    (sealed / "MTD_TL.xml").write_text("made up", "utf-8")
    other = tmp_path / "other"
    if way == "folder":
        other = sealed
    elif way == "link_to_folder":
        other.symlink_to(sealed)
    else:
        other.mkdir()
        if way == "link_to_file":
            (other / "MTD_TL.xml").symlink_to(sealed / "MTD_TL.xml")
        else:
            (other / "t31uft_x_B04.jp2").write_text("made up", "utf-8")
    assert u.is_sealed(other)
    with pytest.raises(jp2.SealedImageError):
        u.read_real(other, u.Area(600000.0, 7400000.0, 32733))
    assert not u.is_sealed(tmp_path / "data")


def test_missing_data_is_not_computed_not_failed(
    base: tuple[FloatArray, dict[str, FloatArray]],
) -> None:
    """WP-2.16d: a fifth of the real picture without data."""
    picture, shares = base
    holed = picture.copy()
    holed[:, : SIZE // 5] = np.nan
    results = run_compare(picture, holed, shares)
    for name in ("B1", "B4", "B5", "B6"):
        assert results[name]["status"] == "not_computed"
        assert all(v["pass"] is None for v in results[name]["bands"].values())


@pytest.mark.parametrize(
    ("material", "wanted"),
    [
        ("aggregate", "asphalt"), ("illustrative_crack", "asphalt"),
        ("illustrative_grime", "asphalt"), ("illustrative_oil", "asphalt"),
        ("illustrative_paint", "asphalt"), ("asphalt", "asphalt"), ("litter", "woods"),
        ("illustrative_bark", "woods"), ("leaves", "woods"), ("soil", None),
        ("illustrative_car_white", None), ("clay_tile", "roofs"),
    ],
)  # fmt: skip
def test_worn_asphalt_and_the_woods_floor_count_with_them(
    material: str, wanted: str | None
) -> None:
    """WP-2.16d, after the review: each material to its one class."""
    assert [c for c in r.CLASSES if u.class_of(material, c)] == ([wanted] if wanted else [])


@pytest.mark.parametrize(("east", "south"), [(1.5, 0.0), (2.5, -1.5)])
def test_the_edges_follow_the_registration(
    base: tuple[FloatArray, dict[str, FloatArray]], east: float, south: float
) -> None:
    """WP-2.16d B7, after the review: the real picture lies this far from the map; the same
    edges are found and measure the same sharpness. 0.02 is the fit's own tolerance."""
    picture, shares = base
    there = run_compare(picture, picture, shares)["B7"]
    moved = run_compare(picture, r.shift_picture(picture, east, south), shares)["B7"]
    assert moved["edges_usable_in_both"] >= there["edges_usable_in_both"] - 1
    assert moved["edges_usable_real"] >= moved["edges_usable_in_both"]
    assert moved["edges_usable_synthetic"] >= moved["edges_usable_in_both"]
    assert moved["difference"] == pytest.approx(0, abs=0.02)


def test_a_shift_of_5_pixels_withholds_every_verdict(
    base: tuple[FloatArray, dict[str, FloatArray]],
) -> None:
    """WP-2.16d, after the review: the design stops the study there."""
    picture, shares = base
    results = run_compare(picture, np.roll(picture, 5, axis=1), shares)
    assert results["registration"]["at_the_limit"]
    assert "limit of the search" in results["withheld"]
    for i in range(1, 8):
        assert results[f"B{i}"]["status"] == "withheld"
    assert results["B1"]["bands"]["B04"]["pass"] is None
    assert results["B2"]["classes"]["grass"]["pass"] is None
    assert m.stop_reason({"at_the_limit": False, "above_15_m": True}) is not None


def test_the_tile_id_and_the_code_are_guarded(tmp_path: Path) -> None:
    """WP-2.16d, after the review: a copy under other names is still the sealed tile; changed
    code refuses."""
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "MTD_TL.xml").write_text(
        '<T><TILE_ID metadataLevel="Brief">S2A_OPER_MSI_L1C_TL_X_T31UFT_N05.11</TILE_ID></T>',
        "utf-8",
    )
    assert u.is_sealed(copy)
    store = committed_store(tmp_path / "store")
    code = (store / "utrecht_choices.md",)
    assert u.check_unsealed(True, store, code)
    with pytest.raises(jp2.SealedImageError, match="code_that_is_not"):
        u.check_unsealed(True, store, (store / "code_that_is_not_committed.py",))


def test_a_picture_other_than_the_committed_numbers_is_refused(
    base: tuple[FloatArray, dict[str, FloatArray]], tmp_path: Path
) -> None:
    npz = made_up_picture(tmp_path / "picture", base[0])
    (tmp_path / "numbers.json").write_text(numbers_of(npz), "utf-8")
    u.check_numbers(npz, tmp_path / "numbers.json")
    other = made_up_picture(tmp_path / "other", base[0] * 1.001)
    with pytest.raises(ValueError, match="not the picture"):
        u.check_numbers(other, tmp_path / "numbers.json")
