"""Run the tests of :mod:`validation.report.entries` and turn each into a row of the report."""

from __future__ import annotations

import getpass
import math
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from validation.l1 import checks
from validation.l1.cases import Case
from validation.l1.checks import RenderFunction, Transfer
from validation.l1.compare import Comparison
from validation.l1.geometry import FloatArray
from validation.l1.oracles import Oracle
from validation.l1.path_histories import with_limit
from validation.report import figures
from validation.report.entries import (
    ALL,
    RECIPROCAL_DIRECTION,
    SUPERPOSED_SKIES,
    Entry,
)
from validation.report.model import ComparisonRecord, Headline, Line, Row, Seed

REPO = Path(__file__).resolve().parents[2]
#: independent renders of each image (``validation.l1.checks``)
RENDERS = 16
SUNS = 1024
REPLICATES = 16
_SKY_NAMES = {"isotropic": "even sky", "gradient": "sky brighter to one side"}


def scrub(text: str) -> str:
    """Text with no absolute path, user name, e-mail address or memory address of this machine."""
    text = text.replace(str(REPO), "<repository>")
    temporary = {tempfile.gettempdir(), str(Path(tempfile.gettempdir()).resolve())}
    # longest first: on macOS one spelling (/private/var/...) holds the other
    for root in sorted(temporary, key=len, reverse=True):
        text = re.sub(re.escape(root) + r"[^\s'\":]*", "<temporary path>", text)
    home = str(Path.home())
    if len(home) > 1:
        text = re.sub(re.escape(home) + r"[^\s'\":]*", "<path>", text)
    text = re.sub(r"(?<![\w.<>/-])/(?:[^/\s'\":]+/)+[^\s'\":]*", "<path>", text)
    text = re.sub(r"[A-Za-z]:\\[^\s'\":]+", "<path>", text)
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<e-mail>", text)
    try:
        user = getpass.getuser()
    except (OSError, KeyError):  # pragma: no cover - no user database
        user = ""
    if len(user) >= 3:
        text = re.sub(rf"(?i)(?<![A-Za-z0-9]){re.escape(user)}(?![A-Za-z0-9])", "<user>", text)
    return re.sub(r"0x[0-9a-fA-F]{6,}", "0x...", text)


@dataclass
class _Recorder:
    """A renderer that keeps what it returned, so that the report can show it."""

    render: RenderFunction
    calls: list[tuple[Case, Transfer]] = field(default_factory=list)

    def __call__(self, case: Case, seed: np.random.SeedSequence) -> Transfer:
        out = self.render(case, seed)
        self.calls.append((case, out))
        return out


@dataclass(frozen=True)
class _Side:
    """The two numbers per wavelength behind one comparison."""

    quantity: str
    unit: str
    labels: tuple[str, str]
    expected: FloatArray
    simulated: FloatArray
    standard_error: FloatArray
    comparison: Comparison

    @property
    def scale(self) -> float:
        return float(np.abs(self.expected).max())


def _ratio(difference: FloatArray, error: FloatArray) -> FloatArray:
    out = np.where(np.abs(difference) > 0, np.inf, 0.0)
    return np.asarray(np.divide(np.abs(difference), error, out=out, where=error > 0))


def _headline(side: _Side, wavelength_nm: FloatArray) -> tuple[Headline, int]:
    """The wavelength where the two sides differ most for their noise."""
    difference = side.simulated - side.expected
    band = max(
        range(len(difference)),
        key=lambda i: (_ratio(difference, side.standard_error)[i], abs(difference[i])),
    )
    expected, simulated = float(side.expected[band]), float(side.simulated[band])
    error = float(side.standard_error[band])
    relative = abs(expected) > 0
    return (
        Headline(
            quantity=side.quantity,
            wavelength_nm=float(wavelength_nm[band]),
            unit=side.unit,
            expected_label=side.labels[0],
            simulated_label=side.labels[1],
            expected=expected,
            simulated=simulated,
            standard_error=error,
            difference_pct=100 * (simulated - expected) / abs(expected) if relative else None,
            uncertainty_pct=100 * error / abs(expected) if relative else None,
        ),
        band,
    )


def _means(stack: FloatArray) -> FloatArray:
    """``(renders, bands)``: each render averaged over everything but wavelength."""
    return np.asarray(stack.reshape(len(stack), -1, stack.shape[-1]).mean(axis=1))


def _error(stack: FloatArray) -> FloatArray:
    return np.asarray(stack.std(axis=0, ddof=1) / math.sqrt(len(stack)))


def _describe(image: str) -> tuple[str, str]:
    """Plain name and unit of an image of ``run_case``."""
    if image == "K_dir":
        return "brightness from direct sunlight (K_dir)", "1/sr"
    if image.startswith("K_sky "):
        sky = image.removeprefix("K_sky ")
        kind = sky.split("_")[0]
        name = _SKY_NAMES.get(kind, "sky with a bright patch")
        return f"brightness from the sky (K_sky, {name})", "per unit sky radiance"
    if image == "shadow fraction":
        return "shadowed fraction of the pixels", "fraction"
    return f"fraction of the pixels covered ({image.removeprefix('abundance of ')})", "fraction"


def _scene_case(
    entry: Entry,
    case: Case,
    seed: np.random.SeedSequence,
    render: RenderFunction,
    figures_dir: Path,
) -> tuple[list[Comparison], list[Line]]:
    recorder = _Recorder(render)
    known: list[Oracle] = []

    def solve(c: Case) -> Oracle:
        # solve this case once; a copy of it (another scene or camera) is solved afresh
        if c is not cached:
            return case.solver(c)
        if not known:
            known.append(case.solver(c))
        return known[0]

    cached = replace(case, solver=solve)
    comparisons = checks.run_case(recorder, cached, seed)
    oracle = cached.oracle()
    results = [transfer for _, transfer in recorder.calls]

    images = {
        f"K_sky {s.name}": (np.stack([r.k_sky[j] for r in results]), oracle.k_sky[j])
        for j, s in enumerate(case.sky)
    }
    if math.isfinite(oracle.k_dir_bound_per_sr):
        k_dir = np.stack([r.k_dir_per_sr for r in results])
        images["K_dir"] = (k_dir, oracle.k_dir_per_sr)
    for name, stack, expected in checks._truth_layers(results, oracle):
        images[name] = (stack, expected)

    sides = []
    for name, (stack, expected) in images.items():
        pixel, mean = (c for c in comparisons if c.name.startswith(f"{case.name}, {name}, "))
        means = stack[:, oracle.mask].mean(axis=1)
        quantity, unit = _describe(name)
        side = _Side(
            quantity,
            unit,
            ("expected", "simulated"),
            expected[oracle.mask].mean(axis=0),
            means.mean(axis=0),
            _error(means),
            mean,
        )
        radiance = name.startswith("K_")
        largest = float(np.abs(expected[oracle.mask]).max())
        fine = 100 * mean.detectable / largest if radiance and largest > 0 else None
        failed = not (pixel.passed and mean.passed)
        order = (failed, radiance, max(pixel.max_abs_z, mean.max_abs_z), largest)
        sides.append((order, name, side, fine))

    def line(chosen: list[tuple], figure: str) -> Line:  # type: ignore[type-arg]
        """The line for the worst of these images, with the figures of all of them."""
        _, name, side, _ = max(chosen, key=lambda item: item[0])
        wavelength = case.wavelength_nm
        if name.startswith(("abundance", "shadow")):
            wavelength = np.array([wavelength[0]])
        headline, band = _headline(side, wavelength)
        stack, expected = images[name]
        per_band = len(wavelength) == len(case.wavelength_nm)
        at = f", {headline.wavelength_nm:g} nm" if per_band else ""
        figures.maps(
            figures_dir / figure,
            f"{side.quantity}{at} [{side.unit}]",
            expected[..., band],
            stack.mean(axis=0)[..., band],
            oracle.mask,
        )
        return Line(
            headline=headline,
            max_abs_z=max(item[0][2] for item in chosen),
            resolution_pct=max((i[3] for i in chosen if i[3] is not None), default=None),
            figure=f"figures/{figure}",
        )

    direct = [item for item in sides if item[1] == "K_dir"]
    if not (entry.direct_sun_line and direct):
        return comparisons, [line(sides, f"{entry.id}.png")]
    others = [item for item in sides if item[1] != "K_dir"]
    return comparisons, [line(direct, f"{entry.id}.png"), line(others, f"{entry.id}_sky.png")]


def _check_sides(
    entry: Entry, case: Case, seed: np.random.SeedSequence, render: RenderFunction
) -> tuple[list[Comparison], list[_Side]]:
    """Run one check and recover the two sides of each of its comparisons."""
    recorder = _Recorder(render)
    n = entry.renders
    calls = recorder.calls
    out: list[Comparison]
    if entry.check == "superposition":
        result = checks.check_sky_superposition(recorder, case, *SUPERPOSED_SKIES, seed, renders=n)
        sky = np.stack([t.k_sky for _, t in calls])
        mixed, direct = _means(2 * sky[:, 1] + 3 * sky[:, 2]), _means(sky[:, 3])
        side = _Side(
            "brightness from the combined sky (K_sky)",
            "per unit sky radiance",
            ("mix of two renders", "render of the mix"),
            mixed.mean(axis=0),
            direct.mean(axis=0),
            _error(direct - mixed),
            result,
        )
        return [result], [side]
    if entry.check == "linearity":
        out = checks.check_reflectance_linearity(recorder, case, seed, renders=n)
        sides = []
        for result, (name, unit, attribute) in zip(
            out,
            (
                ("brightness from direct sunlight (K_dir)", "1/sr", "k_dir_per_sr"),
                ("brightness from the sky (K_sky, mean of skies)", "per unit sky", "k_sky"),
            ),
            strict=True,
        ):
            full = _means(np.stack([getattr(t, attribute) for _, t in calls[:n]]))
            double = 2 * _means(np.stack([getattr(t, attribute) for _, t in calls[n:]]))
            sides.append(
                _Side(
                    name,
                    unit,
                    ("full reflectance", "2 x half reflectance"),
                    full.mean(axis=0),
                    double.mean(axis=0),
                    _error(double - full),
                    result,
                )
            )
        return out, sides
    if entry.check == "reciprocity":
        result = checks.check_reciprocity(recorder, case, RECIPROCAL_DIRECTION, seed, renders=n)
        total = np.stack([t.k_dir_per_sr.sum(axis=(0, 1)) * c.view.pixel_area_m2 for c, t in calls])
        forward, back = total[:n], total[n:]
        side = _Side(
            "total light sent out by the object (K_dir summed over the image)",
            "m2/sr",
            ("sun to camera", "camera to sun"),
            forward.mean(axis=0),
            back.mean(axis=0),
            _error(back - forward),
            result,
        )
        return [result], [side]
    out = checks.check_sky_from_sun(recorder, case, seed, suns=SUNS, replicates=REPLICATES)
    terms = [checks.sun_term(case, lit, transfer) for lit, transfer in calls[:SUNS]]
    nets = np.array(terms).reshape(REPLICATES, SUNS // REPLICATES, len(case.sky), -1).mean(axis=1)
    sky = np.stack([t.k_sky.mean(axis=(1, 2)) for _, t in calls[SUNS:]])
    sides = []
    for j, (shape, result) in enumerate(zip(case.sky, out, strict=True)):
        quantity, unit = _describe(f"K_sky {shape.name}")
        variance = nets[:, j].var(axis=0, ddof=1) / len(nets)
        variance += sky[:, j].var(axis=0, ddof=1) / len(sky)
        sides.append(
            _Side(
                quantity,
                unit,
                ("sky rendered directly", "sum of suns"),
                sky[:, j].mean(axis=0),
                nets[:, j].mean(axis=0),
                np.sqrt(variance),
                result,
            )
        )
    return out, sides


def _check(
    entry: Entry,
    case: Case,
    seed: np.random.SeedSequence,
    render: RenderFunction,
    figures_dir: Path,
) -> tuple[list[Comparison], list[Line]]:
    comparisons, sides = _check_sides(entry, case, seed, render)
    side = max(sides, key=lambda s: (not s.comparison.passed, s.comparison.max_abs_z, s.scale))
    headline, _ = _headline(side, case.wavelength_nm)
    figure = f"{entry.id}.png"
    figures.bars(
        figures_dir / figure,
        f"{side.quantity} [{side.unit}]",
        [f"{w:g} nm" for w in case.wavelength_nm],
        side.labels,
        side.expected,
        side.simulated,
        side.standard_error,
        side.comparison.tolerance,
    )
    fine = [100 * s.comparison.detectable / s.scale for s in sides if s.scale > 0]
    line = Line(
        headline=headline,
        max_abs_z=max(c.max_abs_z for c in comparisons),
        resolution_pct=max(fine, default=None),
        figure=f"figures/{figure}",
    )
    return comparisons, [line]


def run_entry(entry: Entry, render: RenderFunction, root_seed: int, figures_dir: Path) -> Row:
    """One row. An exception makes it an ``error`` row, which counts as a failure."""
    index = ALL.index(entry)
    started = time.perf_counter()
    seed = np.random.SeedSequence(root_seed, spawn_key=(index,))
    name, message = entry.id, ""
    comparisons: list[Comparison] = []
    lines: list[Line] = []
    try:
        case = with_limit(entry.build())
        name = case.name
        if entry.check is None:
            comparisons, lines = _scene_case(entry, case, seed, render, figures_dir)
        else:
            comparisons, lines = _check(entry, case, seed, render, figures_dir)
        status = "pass" if all(c.passed for c in comparisons) else "fail"
        message = "; ".join(f"{c.name}: {c.reason}" for c in comparisons if not c.passed)
    except Exception as error:  # any failure to run is a failed test, and the others go on
        status = "error"
        message = f"{type(error).__name__}: {error}"
        sys.stderr.write(f"{entry.id}: {scrub(message)}\n")
    return Row(
        id=entry.id,
        name=name,
        kind="scene case" if entry.check is None else "consistency check",
        tests=entry.tests,
        status=status,  # type: ignore[arg-type]
        message=scrub(message)[:600],
        lines=lines,
        max_abs_z=max((c.max_abs_z for c in comparisons), default=None),
        resolution_pct=max(
            (x.resolution_pct for x in lines if x.resolution_pct is not None), default=None
        ),
        limit=entry.limit,
        comparisons=[
            ComparisonRecord(
                name=c.name,
                passed=c.passed,
                max_abs_z=c.max_abs_z,
                max_abs_error=c.max_abs_error,
                tolerance=c.tolerance,
                failures=c.failures,
                reason=c.reason,
            )
            for c in comparisons
        ],
        seed=Seed(entropy=root_seed, spawn_key=[index]),
        seconds=round(time.perf_counter() - started, 2),
    )


def run_entries(
    entries: Sequence[Entry], render: RenderFunction, root_seed: int, figures_dir: Path
) -> list[Row]:
    rows = []
    for i, entry in enumerate(entries):
        row = run_entry(entry, render, root_seed, figures_dir)
        sys.stdout.write(f"[{i + 1}/{len(entries)}] {row.id}: {row.status} ({row.seconds:.1f} s)\n")
        sys.stdout.flush()
        rows.append(row)
    return rows
