"""Write the Wyvern Dragonette sensor presets from Wyvern's published response curves.

Not run by the build. It needs a directory holding the five ``drag_00N_rsr_curve.csv`` files of
https://github.com/Nrevyw/wyvern-public-resources (MIT, ``relative-spectral-responses/``) at
commit ``e79690fc187b7437b081a7621556fb8dadb2bd66``; their SHA-256 sums are checked.

    mise exec -- uv run python scripts/wyvern_presets.py DIRECTORY

Each file holds, per band, a relative response (1 at the peak) every 1 nm from 0.400 to 1.000
micrometres. A preset stores each curve as the points needed so that linear interpolation between
them reproduces every published sample within :data:`TOLERANCE` (Ramer-Douglas-Peucker with a
vertical error bound), values rounded to 6 decimals.
"""

import csv
import hashlib
import sys
import textwrap
from pathlib import Path

import numpy as np

COMMIT = "e79690fc187b7437b081a7621556fb8dadb2bd66"
SHA256 = {
    1: "89cdeb3298c861eb4443b09bedbff0945361efa97a8980bd9cd17c6ecad95b2d",
    2: "325979d23db93bb34e2edcdd57dd1653e43749012057ac198ea36efa96fb0bc6",
    3: "9cbf472c2c883eb214b603c3d729e46c7a3923951e3e4cb348b7cd6ae2e1e4c5",
    4: "f79a7c7887a1e127884987b7b4f3200120c6aef19cd1cf655f0b8a61edfac1dd",
    5: "6cdc83ddcf64766b3302d01a40ede1af53b1735c2f72874cf9b6ddecee1681fc",
}
TOLERANCE = 5e-6
"""Largest difference from a published sample, in units of the peak response."""

# Wyvern Data Product Guide, read 2026-12-22 (see REFERENCES): orbit altitude at epoch
# 2026-09-01 (km), mean SNR over all bands.
ALTITUDE_KM = {1: 524.7, 2: 500.2, 3: 514.6, 4: 533.5, 5: 516.0}
MEAN_SNR = {1: 91, 2: 97, 3: 109, 4: 165, 5: 133}
# Effective integration time (ms), fitted so that the mean band SNR at the assumed reference
# radiance equals MEAN_SNR (tests/instrument/spec/test_public_presets.py checks it).
INTEGRATION_MS: dict[int, float] = {1: 3.169, 2: 2.562, 3: 3.368, 4: 7.999, 5: 4.943}

SLIDES = "https://earth.esa.int/eogateway/documents/d/earth-online/08_2_vh-roda-2025-a-semple"
# Standard deviation (pixels) of the Gaussian that, with the square pixel, gives a system FWHM of
# 2.8 pixels.
BLUR_SIGMA_PX = 1.15

GUIDE = "https://guide.wyvern.space/data-product-guide/technical-specifications"
REPOSITORY = "https://github.com/Nrevyw/wyvern-public-resources"
REFERENCES = (
    f"Wyvern, relative spectral response curves (theoretical), MIT licence, Copyright (c) 2024 "
    f"Wyvern, {REPOSITORY}/tree/{COMMIT}/relative-spectral-responses (accessed 2026-12-22)",
    f"Wyvern Data Product Guide, product specifications (5.3 m GSD, 20 km swath, 10-bit, mean "
    f"SNR), {GUIDE}/product-specifications/ (accessed 2026-12-22)",
    f"Wyvern Data Product Guide, orbit altitudes, {GUIDE}/dragonette-constellation/ "
    f"(accessed 2026-12-22)",
    f"Wyvern, signal-to-noise per band, {REPOSITORY}/blob/{COMMIT}/"
    f"signal-to-noise/snr_mean_std.csv "
    f"(accessed 2026-12-22)",
    f"NASA CSDA, VH-RODA 2025 slides on true spatial resolution (FWHM 2.8 pixels, Dragonette-3 "
    f"at 869 nm), {SLIDES} (read through a web search excerpt, 2026-12-22)",
)


def simplify(x: np.ndarray, y: np.ndarray, tolerance: float) -> np.ndarray:
    """Indices of the points of (x, y) to keep (Ramer-Douglas-Peucker, vertical error)."""
    keep = np.zeros(len(x), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(x) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        inside = slice(first + 1, last)
        line = np.interp(x[inside], [x[first], x[last]], [y[first], y[last]])
        error = np.abs(y[inside] - line)
        worst = int(error.argmax())
        if error[worst] > tolerance:
            middle = first + 1 + worst
            keep[middle] = True
            stack += [(first, middle), (middle, last)]
    return np.flatnonzero(keep)


def width(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Half-maximum midpoint and full width at half maximum, nm."""
    half = y.max() / 2
    above = np.flatnonzero(y >= half)
    i, j = above[0], above[-1]
    low = np.interp(half, [y[i - 1], y[i]], [x[i - 1], x[i]])
    high = np.interp(half, [y[j + 1], y[j]], [x[j + 1], x[j]])
    return float((low + high) / 2), float(high - low)


def read(directory: Path, number: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Band names, wavelengths (nm) and responses (samples x bands) of one satellite."""
    path = directory / f"drag_00{number}_rsr_curve.csv"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[number]:
        raise SystemExit(f"{path} is not the file of commit {COMMIT}")
    rows = list(csv.reader(data.decode("utf-8").splitlines()))
    table = np.array(rows[1:], dtype=float)
    return rows[0][1:], np.rint(table[:, 0] * 1000), table[:, 1:]


def flow(values: list[str]) -> str:
    """A YAML flow list wrapped to 100 columns."""
    text = textwrap.fill(", ".join(values), width=88)
    return "[" + text.replace("\n", "\n          ") + "]"


def short(value: float) -> str:
    """Six decimals without trailing zeros."""
    return f"{value:.6f}".rstrip("0").rstrip(".")


def description(number: int, count: int, low: int, high: int) -> str:
    d1 = (
        " For this satellite the curves are much narrower (FWHM 12 to 24 nm) than the widths the "
        "guide gives (20 to 32 nm); the curves are used."
        if number == 1
        else ""
    )
    size = (
        " (a size that fits a 6U satellite, as Dragonette-001 to -003 are)"
        if number <= 3
        else " (the size chosen for the 6U Dragonette-001 to -003; this satellite is not 6U)"
    )
    return f"""Wyvern Dragonette-00{number}, {count} bands ({low} to {high} nm) with
Wyvern's published relative spectral response curves, which Wyvern calls theoretical (not
measured in orbit).{d1}
Published: the curves, 5.3 m GSD at nadir, 20 km swath, 10-bit sensor, orbit altitude
{ALTITUDE_KM[number]} km, mean signal to noise {MEAN_SNR[number]}:1 (estimated from images, at no
stated radiance).
ASSUMED, not published by Wyvern: the 95 mm aperture{size}, the
effective integration time {INTEGRATION_MS[number]} ms (fitted so that the mean band SNR at a flat
radiance of 0.1 W m^-2 sr^-1 nm^-1 equals the published mean; it stands for time-delay integration
and binning and is not a camera setting), ORSS generic detector values (quantum efficiency,
transmission, full well, read noise, dark current). Per-band SNR therefore differs from Wyvern's
by the shape of those values. The blur gives a FWHM of 2.8 pixels in all bands: NASA's figure for
one satellite (Dragonette-3, 869 nm; the same slides give 2.8 to 5.5 over their data), read only
in a search excerpt and applied to all five. The camera covers a 256-pixel chip (1357 m).
Built from public information; not an official product of Wyvern."""


def preset(directory: Path, number: int) -> str:
    names, wl, responses = read(directory, number)
    low, high = int(names[0]), int(names[-1])
    lines = [
        f"# Wyvern Dragonette-00{number}: ORSS sensor preset.",
        "# Written by scripts/wyvern_presets.py; do not edit by hand.",
        "#",
        "# The spectral response tables are Wyvern's (MIT licence, see WYVERN-LICENSE.txt beside",
        f"# this file), from {REPOSITORY} at commit",
        f"# {COMMIT}, reduced to the points that reproduce every 1 nm sample within",
        f"# {TOLERANCE:g} of the peak. center_nm and fwhm_nm are the half-maximum midpoint and",
        "# width of each table. Band ids are Wyvern's nominal centre wavelengths.",
        "kind: sensor",
        "schema_version: 0",
        "metadata:",
        f"  name: Wyvern Dragonette-00{number}",
        "  description: |-",
        textwrap.indent(description(number, len(names), low, high), "    "),
        "  references:",
        *(f'    - "{ref}"' for ref in REFERENCES),
        "bands:",
        "  type: list",
        "  items:",
    ]
    for column, name in enumerate(names):
        y = responses[:, column]
        kept = simplify(wl, y, TOLERANCE)
        x_kept, y_kept = wl[kept], np.round(y[kept], 6)
        centre, fwhm = width(x_kept, y_kept)
        lines += [
            f"    - id: b{name}",
            f"      center_nm: {round(centre, 2)}",
            f"      fwhm_nm: {round(fwhm, 2)}",
            "      response:",
            f"        wavelength_nm: {flow([str(int(v)) for v in x_kept])}",
            f"        relative_response: {flow([short(v) for v in y_kept])}",
        ]
    lines += [
        "camera:",
        "  type: gsd",
        "  gsd_m: 5.3",
        "  swath_m: 1356.8",
        "platform:",
        f"  altitude_m: {round(ALTITUDE_KM[number] * 1000)}",
        "detector:",
        "  bit_depth: 10  # published",
        "  # Assumed (see the description): fitted time and generic values.",
        f"  integration_time_s: {INTEGRATION_MS[number] / 1000:.6g}",
        "  quantum_efficiency: 0.7",
        "  full_well_electrons: 100000",
        "  read_noise_electrons: 10",
        "  dark_current_electrons_per_s: 10",
        "optics:",
        "  aperture_diameter_mm: 95  # assumed",
        "  transmission: 0.9  # assumed",
        "  # A system FWHM of 2.8 pixels (NASA, one satellite; see the description).",
        f"  blur: {{type: parts, gaussian_px: {BLUR_SIGMA_PX}}}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    directory = Path(sys.argv[1])
    out = Path(__file__).parents[1] / "src/orss/instrument/spec/presets"
    for number in SHA256:
        path = out / f"wyvern_dragonette_00{number}.yaml"
        path.write_text(preset(directory, number), encoding="utf-8")
        sys.stdout.write(f"{path.name} {path.stat().st_size}\n")


if __name__ == "__main__":
    main()
