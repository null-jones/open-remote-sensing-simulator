"""Refractive indices: the tables of the package, and a reader for more.

The reader takes the YAML form of the refractiveindex.info database (M. N. Polyanskiy, Sci.
Data 11, 94, 2024; CC0 1.0): blocks of ``tabulated nk``, ``tabulated n``, ``tabulated k`` and
``formula 5``, wavelengths in micrometres. The file is untrusted: it is size-limited, only
strings, lists and mappings are built from it, and nothing in it is evaluated. The package
holds unchanged copies of ten entries, which :func:`named_constants` reads
(``optical_data/README.md``, ``docs/science/physics/optics.md``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

from orss._fsutil import read_untrusted
from orss.errors import RenderError

__all__ = [
    "NAMED_CONSTANTS",
    "SODA_LIME_GLASS",
    "NamedConstants",
    "OpticalConstants",
    "load_optical_constants",
    "named_constants",
    "parse_optical_constants",
]

FloatArray = NDArray[np.float64]
Spectrum = Callable[[FloatArray], FloatArray]

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_ROWS = 100_000
_MAX_EVENTS = 10_000
_MAX_DEPTH = 8
_MAX_COEFFICIENTS = 17


@dataclass(frozen=True, eq=False)
class OpticalConstants:
    """``n`` and ``k`` of a material against wavelength, with where they came from.

    Attributes:
        name: what the material is.
        source: the citation.
        licence: an SPDX identifier, or what is known of the terms.
    """

    name: str
    source: str
    licence: str
    _n: Spectrum
    _k: Spectrum

    def evaluate(self, wavelength_nm: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """``(n, k)``, dimensionless, at ``wavelength_nm`` (nm); NaN outside the data."""
        wavelength_um = np.asarray(wavelength_nm, np.float64) / 1000.0
        return self._n(wavelength_um), self._k(wavelength_um)


def _table(wavelength_um: FloatArray, values: FloatArray) -> Spectrum:
    def evaluate(at_um: FloatArray) -> FloatArray:
        out: FloatArray = np.interp(at_um, wavelength_um, values, left=np.nan, right=np.nan)
        return out

    return evaluate


def _cauchy(low_um: float, high_um: float, coefficients: tuple[float, ...]) -> Spectrum:
    """``n = c1 + c2 L^c3 + c4 L^c5 + ...``, ``L`` in micrometres (the database's formula 5)."""

    def evaluate(at_um: FloatArray) -> FloatArray:
        inside = (at_um >= low_um) & (at_um <= high_um)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            out = np.full(at_um.shape, coefficients[0])
            for factor, power in zip(coefficients[1::2], coefficients[2::2], strict=True):
                out = out + factor * np.where(inside, at_um, 1.0) ** power
        result: FloatArray = np.where(inside, out, np.nan)
        return result

    return evaluate


def _constant(value: float) -> Spectrum:
    def evaluate(at_um: FloatArray) -> FloatArray:
        out: FloatArray = np.where(np.isnan(at_um), np.nan, value)
        return out

    return evaluate


#: Clear soda-lime window glass, 0.31 to 4.6 um: M. Rubin, "Optical properties of soda lime
#: silica glasses", Solar Energy Materials 12, 275-288 (1985), real index only. Its absorption
#: table is not built in, so ``k = 0``: panes are taken as non-absorbing, which overstates
#: their transmittance, most near 1000 nm.
SODA_LIME_GLASS = OpticalConstants(
    name="clear soda-lime glass, absorption neglected",
    source="M. Rubin, Solar Energy Materials 12, 275-288 (1985), dispersion formula",
    licence="published formula, cited",
    _n=_cauchy(0.31, 4.6, (1.5130, -0.003169, 2.0, 0.003962, -2.0)),
    _k=_constant(0.0),
)


def _bad(name: str, why: str) -> RenderError:
    return RenderError(f"optical constants {name!r}: {why}")


def _plain_yaml(text: str, name: str) -> object:
    """Strings, lists and mappings only; no anchors, aliases or tags; bounded."""
    loader = getattr(yaml, "CBaseLoader", yaml.BaseLoader)
    try:
        depth = 0
        for count, event in enumerate(yaml.parse(text, Loader=loader)):
            if count >= _MAX_EVENTS:
                raise _bad(name, "too many values")
            if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None) is not None:
                raise _bad(name, "YAML anchors and aliases are not allowed")
            if getattr(event, "tag", None) is not None:
                raise _bad(name, "YAML tags are not allowed")
            if isinstance(event, yaml.CollectionStartEvent):
                depth += 1
                if depth > _MAX_DEPTH:
                    raise _bad(name, "nested too deeply")
            elif isinstance(event, yaml.CollectionEndEvent):
                depth -= 1
        # BaseLoader builds only str, list and dict
        return yaml.load(text, Loader=loader)  # noqa: S506
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = "" if mark is None else f" at line {mark.line + 1}"
        raise _bad(name, f"not valid YAML{where}") from exc


def _numbers(text: object, name: str, what: str) -> list[float]:
    if not isinstance(text, str):
        raise _bad(name, f"{what} must be text holding numbers")
    try:
        out = [float(word) for word in text.split()]
    except ValueError as exc:
        raise _bad(name, f"{what} holds something that is not a number: {str(exc)[-60:]}") from exc
    if not all(np.isfinite(out)):
        raise _bad(name, f"{what} must be finite")
    return out


def _rows(block: dict[str, object], kind: str, columns: int, name: str) -> FloatArray:
    data = block.get("data")
    if not isinstance(data, str):
        raise _bad(name, f"a '{kind}' block needs 'data', one row a line")
    lines = [line for line in data.splitlines() if line.strip()]
    if not lines or len(lines) > MAX_ROWS:
        raise _bad(name, f"a '{kind}' block needs 1 to {MAX_ROWS} rows")
    rows = []
    for i, line in enumerate(lines, 1):
        row = _numbers(line, name, f"row {i} of '{kind}'")
        if len(row) != columns:
            raise _bad(name, f"row {i} of '{kind}' needs {columns} numbers, got {len(row)}")
        rows.append(row)
    table = np.array(rows)
    if table[0, 0] <= 0 or np.any(np.diff(table[:, 0]) <= 0):
        raise _bad(name, f"the wavelengths of '{kind}' must be positive and strictly increasing")
    return table


def _formula(block: dict[str, object], name: str) -> Spectrum:
    span = _numbers(block.get("wavelength_range", block.get("range")), name, "wavelength_range")
    if len(span) != 2 or not 0 < span[0] < span[1]:
        raise _bad(name, "wavelength_range needs two increasing wavelengths in micrometres")
    c = _numbers(block.get("coefficients"), name, "coefficients")
    if len(c) % 2 != 1 or len(c) > _MAX_COEFFICIENTS:
        raise _bad(
            name, f"formula 5 takes an odd number of coefficients, up to {_MAX_COEFFICIENTS}"
        )
    return _cauchy(span[0], span[1], tuple(c))


def parse_optical_constants(
    text: str, *, name: str, licence: str = "unknown", transparent: bool = False
) -> OpticalConstants:
    """Read the YAML form of a refractiveindex.info entry.

    Args:
        text: the file's contents.
        name: what to call the material, also in error messages.
        licence: an SPDX identifier for the data.
        transparent: take ``k`` as 0 where the file has no ``k``. Otherwise such a file is
            refused: a missing absorption is not a zero one.

    Raises:
        RenderError: the text is not such an entry, or uses a block type that is not read.
    """
    if len(text) > MAX_FILE_BYTES:
        raise _bad(name, f"larger than {MAX_FILE_BYTES} characters")
    document = _plain_yaml(text, name)
    blocks = document.get("DATA") if isinstance(document, dict) else None
    if not isinstance(document, dict) or not isinstance(blocks, list) or not blocks:
        raise _bad(name, "needs a 'DATA' list of blocks")
    found: dict[str, Spectrum] = {}
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if not isinstance(block, dict) or not isinstance(kind, str):
            raise _bad(name, "every block of 'DATA' needs a 'type'")
        new: dict[str, Spectrum]
        if kind == "tabulated nk":
            t = _rows(block, kind, 3, name)
            new = {"n": _table(t[:, 0], t[:, 1]), "k": _table(t[:, 0], t[:, 2])}
            positive, non_negative = t[:, 1], t[:, 2]
        elif kind in ("tabulated n", "tabulated k"):
            t = _rows(block, kind, 2, name)
            part = kind[-1]
            new = {part: _table(t[:, 0], t[:, 1])}
            positive = t[:, 1] if part == "n" else np.empty(0)
            non_negative = t[:, 1]
        elif kind == "formula 5":
            new = {"n": _formula(block, name)}
            positive = non_negative = np.empty(0)
        else:
            raise _bad(
                name,
                f"block type {kind[:40]!r} is not read; use 'tabulated nk', 'tabulated n', "
                "'tabulated k' or 'formula 5'",
            )
        if np.any(positive <= 0) or np.any(non_negative < 0):
            raise _bad(name, "n must be positive and k not negative")
        if found.keys() & new.keys():
            raise _bad(name, f"{' and '.join(sorted(found.keys() & new.keys()))} given twice")
        found.update(new)
    if "n" not in found:
        raise _bad(name, "has no n")
    if "k" not in found:
        if not transparent:
            raise _bad(name, "has no k; pass transparent=True to take it as 0")
        found["k"] = _constant(0.0)
    reference = document.get("REFERENCES")
    source = " ".join(reference.split())[:500] if isinstance(reference, str) else "not stated"
    return OpticalConstants(name, source, licence, found["n"], found["k"])


def load_optical_constants(
    path: Path, *, licence: str = "unknown", transparent: bool = False
) -> OpticalConstants:
    """:func:`parse_optical_constants` of a file, named after it.

    Raises:
        RenderError: as :func:`parse_optical_constants`, or the file is not UTF-8.
        ProductError, LimitExceededError: it is missing, a symlink, not a regular file or
            larger than 2 MiB.
    """
    raw = read_untrusted(path, "optical constants", MAX_FILE_BYTES)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _bad(path.name, "not UTF-8") from exc
    return parse_optical_constants(text, name=path.stem, licence=licence, transparent=transparent)


@dataclass(frozen=True)
class NamedConstants:
    """One of the package's tables: what it is, its file under ``optical_data`` and whom to cite."""

    label: str
    file: str
    citation: str


_RUBIN = (
    "M. Rubin, Optical properties of soda lime silica glasses, "
    "Sol. Energy Mater. 12, 275-288 (1985)"
)

#: the tables of the package by the name scene documents use for them
NAMED_CONSTANTS: dict[str, NamedConstants] = {
    "glass_clear": NamedConstants(
        "clear soda-lime glass", "glass/soda-lime-Rubin-clear.yml", _RUBIN
    ),
    "glass_low_iron": NamedConstants(
        "low-iron soda-lime glass", "glass/soda-lime-Rubin-lowiron.yml", _RUBIN
    ),
    "glass_green": NamedConstants(
        "green soda-lime glass", "glass/soda-lime-Rubin-green.yml", _RUBIN
    ),
    "glass_grey": NamedConstants("grey soda-lime glass", "glass/soda-lime-Rubin-grey.yml", _RUBIN),
    "aluminium": NamedConstants(
        "aluminium",
        "metal/Al-Rakic.yml",
        "A. D. Rakic, Appl. Opt. 34, 4755-4767 (1995)",
    ),
    "chromium": NamedConstants(
        "chromium",
        "metal/Cr-Rakic-BB.yml",
        "A. D. Rakic et al., Appl. Opt. 37, 5271-5283 (1998)",
    ),
    "iron": NamedConstants(
        "iron",
        "metal/Fe-Querry.yml",
        "M. R. Querry, Contractor Report CRDC-CR-85034 (1985)",
    ),
    "water": NamedConstants(
        "liquid water (its k is far too high below 700 nm)",
        "water/Segelstein.yml",
        "D. J. Segelstein, Master thesis, University of Missouri-Kansas City (1981)",
    ),
    "stainless_steel": NamedConstants(
        "austenitic stainless steel",
        "metal/stainless-steel-Karlsson-austenitic.yml",
        "B. Karlsson and C. G. Ribbing, J. Appl. Phys. 53, 6340-6346 (1982)",
    ),
}


@lru_cache(maxsize=len(NAMED_CONSTANTS))
def named_constants(name: str) -> OpticalConstants:
    """The table of :data:`NAMED_CONSTANTS` called ``name``; NaN outside its range.

    Raises:
        RenderError: there is no table of that name.
    """
    entry = NAMED_CONSTANTS.get(name)
    if entry is None:
        raise _bad(name, f"not one of {', '.join(sorted(NAMED_CONSTANTS))}")
    text = files("orss.render").joinpath("optical_data", entry.file).read_text("utf-8")
    parsed = parse_optical_constants(text, name=name, licence="CC0-1.0")
    return replace(parsed, name=entry.label, source=entry.citation)
