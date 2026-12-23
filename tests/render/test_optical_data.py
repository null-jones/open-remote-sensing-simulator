"""The optical constants of the package (CC0, refractiveindex.info). The values expected here
were computed by a second reader of the same files (the coordinator's, on arrival) and, for the
panes and metals, by formulae written again in this file."""

import hashlib
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from orss.errors import RenderError
from orss.render.fresnel import slab_reflectance_transmittance
from orss.render.optical_constants import NAMED_CONSTANTS, named_constants

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src" / "orss" / "render" / "optical_data"


def _checksums() -> dict[str, str]:
    """The table of the README beside the files."""
    rows = re.findall(
        r"^\| `([^`]+)` \|.*\| `([0-9a-f]{64})` \|$", (DATA / "README.md").read_text(), re.M
    )
    return dict(rows)


def test_the_files_are_the_ones_fetched() -> None:
    sums = _checksums()
    found = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()}
    assert found == {*sums, "README.md"}
    assert {entry.file for entry in NAMED_CONSTANTS.values()} == set(sums) - {"LICENSE"}
    for name, expected in sums.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected, name


def test_the_wheel_holds_them(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(tmp_path)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        # the built Studio is not part of what is tested here
        env={**os.environ, "ORSS_WHEEL_WITHOUT_STUDIO": "1"},
    )
    (wheel,) = tmp_path.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        for name, expected in _checksums().items():
            content = archive.read(f"orss/render/optical_data/{name}")
            assert hashlib.sha256(content).hexdigest() == expected, name


def _normal_reflectance(name: str, wavelength_nm: float) -> float:
    n, k = named_constants(name).evaluate(np.array([wavelength_nm]))
    index = complex(n[0], k[0])
    return abs((index - 1) / (index + 1)) ** 2


@pytest.mark.parametrize(
    ("name", "wavelength_nm", "expected"),
    [
        ("aluminium", 550, 0.915),
        ("aluminium", 850, 0.870),
        ("chromium", 550, 0.651),
        ("iron", 550, 0.567),
        ("zinc", 550, 0.767),
        ("zinc", 1000, 0.558),
        ("stainless_steel", 550, 0.641),
    ],
)
def test_the_metals_reflect_as_checked_on_arrival(
    name: str, wavelength_nm: float, expected: float
) -> None:
    assert _normal_reflectance(name, wavelength_nm) == pytest.approx(expected, abs=1.5e-3)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("glass_clear", 0.730),
        ("glass_low_iron", 0.874),
        ("glass_green", 0.354),
        ("glass_grey", 0.511),
    ],
)
def test_a_4_mm_pane_transmits_as_checked_on_arrival(name: str, expected: float) -> None:
    wavelength = np.array([1000.0])
    n, k = named_constants(name).evaluate(wavelength)
    _, through = slab_reflectance_transmittance(1.0, wavelength, n, k, 4.0)
    assert np.ravel(through)[0] == pytest.approx(expected, abs=1.5e-3)


@pytest.mark.parametrize(
    ("name", "low_nm", "high_nm"),
    [
        ("glass_clear", 310, 4600),
        ("glass_low_iron", 310, 4600),
        ("glass_green", 320, 4600),
        ("glass_grey", 320, 4600),
        ("zinc", 360, 55555),
        ("stainless_steel", 200, 2500),
    ],
)
def test_nothing_is_extrapolated(name: str, low_nm: float, high_nm: float) -> None:
    outside = np.array([low_nm - 1.0, high_nm + 1.0])
    inside = np.array([low_nm + 1.0, high_nm - 1.0])
    constants = named_constants(name)
    assert np.all(np.isnan(np.stack(constants.evaluate(outside))[1]))
    assert np.all(np.isfinite(np.stack(constants.evaluate(inside))))
    assert constants.licence == "CC0-1.0"


def test_an_unknown_name_says_what_there_is() -> None:
    with pytest.raises(RenderError, match="glass_clear"):
        named_constants("brass")
