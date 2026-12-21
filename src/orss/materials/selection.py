"""What goes into a material pack, and how each spectrum is processed.

* :class:`Selection`: quantity, allowed measurement geometries, required wavelength
  coverage, and optional material-category and material-name filters.
* :class:`ProcessingOptions`: missing-sample marking, gap filling, clipping, the coverage
  floor, the scale check and the interpolate-versus-rebin rule, with defaults justified in
  ``docs/physics/materials.md`` section 4.
* :class:`ClassRule`: ordered rules that assign a spectrum to a material class; a spectrum
  no rule matches takes its ``material_category`` as its class.

All three are frozen and validated on construction; invalid values raise
:class:`~orss.errors.InvalidSelectionError` with a message saying what would be valid.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Final

from orss.errors import InvalidSelectionError
from orss.materials import _spec

__all__ = [
    "ALBEDO_GEOMETRIES",
    "DEFAULT_GEOMETRIES",
    "DEFAULT_SUNLIT_WATER_BANDS_NM",
    "REFLECTANCE_FACTOR_GEOMETRIES",
    "SELECTABLE_QUANTITIES",
    "ClassRule",
    "ProcessingOptions",
    "Selection",
    "reflectance_kind",
]

#: Geometries whose reflectance is an albedo (a hemispherical integral of the reflected
#: light): directional-hemispherical (DHR, "black-sky albedo") and bihemispherical (BHR).
ALBEDO_GEOMETRIES: Final = frozenset({"directional_hemispherical", "bihemispherical"})

#: Geometries whose reflectance is a reflectance factor (ratio to an ideal Lambertian
#: reflector in the same conical or directional view); it can exceed 1 and differs from
#: the albedo for any non-Lambertian surface (Schaepman-Strub et al. 2006).
REFLECTANCE_FACTOR_GEOMETRIES: Final = frozenset(
    {"biconical", "hemispherical_conical", "hemispherical_directional", "bidirectional"}
)

#: The default allowlist: albedos, and the laboratory (biconical) and field
#: (hemispherical-conical, hemispherical-directional) reflectance factors that the plan
#: (section 4.3, rule 6) accepts with a recorded caveat. Single-geometry goniometric
#: measurements (``bidirectional``), ``directional`` and ``unknown`` are not in it.
DEFAULT_GEOMETRIES: Final = ALBEDO_GEOMETRIES | frozenset(
    {"biconical", "hemispherical_conical", "hemispherical_directional"}
)

#: Quantities a pack can hold: dimensionless fractions with a nominal range 0 to 1.
#: Absorbance (log10 of a fraction) is not one of them.
SELECTABLE_QUANTITIES: Final = frozenset({"reflectance", "transmittance", "emissivity"})

_CLASS_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}")
#: A ``material_subcategory`` as OpenSpecLib writes it: printable text, at most 128 characters
#: (the format fixes no vocabulary for it).
_SUBCATEGORY = re.compile(r"[^\s][^\x00-\x1f]{0,127}")
#: A collection id (``slum``, ``usgs_splib07``).
_COLLECTION_ID = re.compile(r"[a-z0-9][a-z0-9_.\-]{0,63}")


def reflectance_kind(geometry: str) -> str:
    """``"albedo"``, ``"reflectance_factor"`` or the geometry itself (``"unknown"``, ...)."""
    if geometry in ALBEDO_GEOMETRIES:
        return "albedo"
    if geometry in REFLECTANCE_FACTOR_GEOMETRIES:
        return "reflectance_factor"
    return geometry


def _vocabulary_set(values: object, name: str, vocabulary: frozenset[str]) -> frozenset[str]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise InvalidSelectionError(
            f"{name} must be a set of strings such as {{{sorted(vocabulary)[0]!r}}}, got {values!r}"
        )
    try:
        result = frozenset(values)
    except TypeError:
        raise InvalidSelectionError(
            f"{name} must hold strings, got {values!r}; valid: {sorted(vocabulary)}"
        ) from None
    unknown = sorted(str(v) for v in result if v not in vocabulary)
    if unknown:
        raise InvalidSelectionError(
            f"{name}: {unknown} are not OpenSpecLib v1 values; valid: {sorted(vocabulary)}"
        )
    if not result:
        raise InvalidSelectionError(f"{name} must not be empty; valid: {sorted(vocabulary)}")
    return result


def _names(values: object, name: str, pattern: re.Pattern[str]) -> frozenset[str]:
    """A non-empty set of strings that each fully match ``pattern``."""
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise InvalidSelectionError(f"{name} must be a set of strings, got {values!r}")
    try:
        result = frozenset(values)
    except TypeError:
        raise InvalidSelectionError(f"{name} must hold strings, got {values!r}") from None
    if not result:
        raise InvalidSelectionError(f"{name} must not be empty (use null for no criterion)")
    bad = sorted(repr(v) for v in result if not isinstance(v, str) or not pattern.fullmatch(v))
    if bad:
        raise InvalidSelectionError(
            f"{name}: {bad} are not valid; each must match {pattern.pattern!r}"
        )
    return result


def _patterns(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise InvalidSelectionError(
            f"{name} must be a sequence of glob patterns such as ('asphalt*',), got {values!r}"
        )
    result = tuple(values)
    if not result or not all(isinstance(p, str) and p for p in result):
        raise InvalidSelectionError(f"{name} must hold at least one non-empty glob pattern")
    return result


def _matches(patterns: tuple[str, ...], text: str) -> bool:
    lowered = text.casefold()
    return any(fnmatchcase(lowered, pattern.casefold()) for pattern in patterns)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidSelectionError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise InvalidSelectionError(f"{name} must be finite, got {value!r}")
    return number


def _fields(
    data: object,
    what: str,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> Mapping[str, Any]:
    """Check the keys of a ``from_dict`` argument: a mapping with every ``required`` key, any
    ``optional`` key and no other, raising :class:`InvalidSelectionError` that names the field
    path (``what.key``) and the valid keys."""
    if not isinstance(data, Mapping):
        raise InvalidSelectionError(
            f"{what} must be an object (mapping) with the keys {list(required + optional)}, "
            f"got {type(data).__name__} {data!r}"
        )
    valid = required + optional
    missing = [key for key in required if key not in data]
    unknown = sorted(str(key) for key in data if key not in valid)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"{what}: missing {missing}")
        if unknown:
            parts.append(f"{what}: unknown {unknown}")
        raise InvalidSelectionError(f"{'; '.join(parts)}; valid keys are {list(valid)}")
    return data


def _members(value: object, name: str, what: str) -> list[Any]:
    """``value`` as a list, or an error naming ``name`` (a JSON array is expected)."""
    if isinstance(value, str | bytes | Mapping) or not isinstance(value, Iterable):
        raise InvalidSelectionError(f"{name} must be {what}, got {value!r}")
    return list(value)


@dataclass(frozen=True)
class Selection:
    """Which spectra are candidates for a pack.

    Args:
        quantity: ``"reflectance"`` (default), ``"transmittance"`` or ``"emissivity"``.
        geometries: allowed values of the ``geometry`` column (OpenSpecLib vocabulary).
            ``"unknown"`` is excluded unless listed here. Default
            :data:`DEFAULT_GEOMETRIES`; :data:`ALBEDO_GEOMETRIES` for albedos only.
        coverage_nm: ``(start_nm, stop_nm)`` that the first to last finite sample of every
            spectrum must cover: an extent requirement, stricter than the measured-fraction
            floor and ``ProcessingOptions.required_ranges_nm``, which are the usual tools.
            ``None`` (default): no such requirement. When given it must contain the pack
            grid's span.
        categories: allowed ``material_category`` values, or ``None`` for all.
        name_patterns: glob patterns (``*``, ``?``, ``[...]``), matched case-insensitively
            against the whole ``material_name``; a spectrum is kept if any matches.
            ``None`` for all.
        include_simulated: keep spectra whose source row is flagged ``simulated`` (a modelled
            or synthetic spectrum, not a measurement). Default False: they are excluded as
            ``simulated_excluded``. A row that does not state its processing is not flagged.
        assume_laboratory_geometry: admit a spectrum whose geometry OpenSpecLib records as
            ``unknown`` when it is a laboratory measurement
            (:func:`orss.materials.is_laboratory_measurement`) and not simulated, as a
            **reflectance factor** (``reflectance_kind`` ``"reflectance_factor"``, tier ``"B"``,
            scale ``"sample"``), with the record flag ``geometry_assumed`` set so that a run can
            leave such spectra out (``pack.for_run(include_geometry_assumed=False)``). Field and
            airborne spectra and simulated spectra of unknown geometry stay excluded. Default
            True (owner decision of 2026-12-21, WP-1.3k). It has no effect when ``"unknown"`` is
            in ``geometries``: every spectrum of unknown geometry is then admitted as it is,
            unflagged.
    """

    quantity: str = "reflectance"
    geometries: frozenset[str] = DEFAULT_GEOMETRIES
    coverage_nm: tuple[float, float] | None = None
    categories: frozenset[str] | None = None
    name_patterns: tuple[str, ...] | None = None
    include_simulated: bool = False
    assume_laboratory_geometry: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.include_simulated, bool):
            raise InvalidSelectionError(
                f"include_simulated must be True or False, got {self.include_simulated!r}"
            )
        if not isinstance(self.assume_laboratory_geometry, bool):
            raise InvalidSelectionError(
                "assume_laboratory_geometry must be True or False, got "
                f"{self.assume_laboratory_geometry!r}"
            )
        if not isinstance(self.quantity, str) or self.quantity not in SELECTABLE_QUANTITIES:
            raise InvalidSelectionError(
                f"quantity must be one of {sorted(SELECTABLE_QUANTITIES)}, got "
                f"{self.quantity!r} (absorbance is not a fraction and cannot be packed)"
            )
        object.__setattr__(
            self, "geometries", _vocabulary_set(self.geometries, "geometries", _spec.GEOMETRIES)
        )
        if self.coverage_nm is not None:
            if (
                isinstance(self.coverage_nm, str | bytes)
                or not isinstance(self.coverage_nm, Sequence)
                or len(self.coverage_nm) != 2
            ):
                raise InvalidSelectionError(
                    f"coverage_nm must be (start_nm, stop_nm), got {self.coverage_nm!r}"
                )
            start = _number(self.coverage_nm[0], "coverage_nm[0]")
            stop = _number(self.coverage_nm[1], "coverage_nm[1]")
            if not 0.0 < start < stop:
                raise InvalidSelectionError(
                    f"coverage_nm must satisfy 0 < start_nm < stop_nm, got {self.coverage_nm!r}"
                )
            object.__setattr__(self, "coverage_nm", (start, stop))
        if self.categories is not None:
            object.__setattr__(
                self,
                "categories",
                _vocabulary_set(self.categories, "categories", _spec.MATERIAL_CATEGORIES),
            )
        if self.name_patterns is not None:
            object.__setattr__(
                self, "name_patterns", _patterns(self.name_patterns, "name_patterns")
            )

    def name_selected(self, material_name: str) -> bool:
        """True if ``material_name`` passes ``name_patterns``."""
        return self.name_patterns is None or _matches(self.name_patterns, material_name)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, sorted, as recorded in a pack."""
        return {
            "quantity": self.quantity,
            "geometries": sorted(self.geometries),
            "coverage_nm": list(self.coverage_nm) if self.coverage_nm else None,
            "categories": sorted(self.categories) if self.categories is not None else None,
            "name_patterns": list(self.name_patterns) if self.name_patterns else None,
            "include_simulated": self.include_simulated,
            "assume_laboratory_geometry": self.assume_laboratory_geometry,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Selection:
        """Inverse of :meth:`to_dict`.

        Raises:
            InvalidSelectionError: ``data`` is not a mapping, lacks one of the keys of
                :meth:`to_dict` (``include_simulated`` and ``assume_laboratory_geometry`` may
                be left out: a selection recorded before them kept simulated spectra and
                excluded unknown geometry), has another key, or a value is
                invalid; the message names the field and what would be valid.
        """
        fields = _fields(
            data,
            "selection",
            ("quantity", "geometries", "coverage_nm", "categories", "name_patterns"),
            ("include_simulated", "assume_laboratory_geometry"),
        )
        coverage = fields["coverage_nm"]
        if coverage is not None:
            coverage = tuple(_members(coverage, "coverage_nm", "[start_nm, stop_nm] or null"))
        categories = fields["categories"]
        patterns = fields["name_patterns"]
        return cls(
            quantity=fields["quantity"],
            geometries=frozenset(
                _vocabulary_set(fields["geometries"], "geometries", _spec.GEOMETRIES)
            ),
            coverage_nm=coverage,
            categories=None
            if categories is None
            else _vocabulary_set(categories, "categories", _spec.MATERIAL_CATEGORIES),
            name_patterns=None
            if patterns is None
            else tuple(_members(patterns, "name_patterns", "a list of glob patterns or null")),
            # A selection recorded before the option existed kept simulated spectra.
            include_simulated=fields.get("include_simulated", True),
            # A selection recorded before the option existed excluded unknown geometry.
            assume_laboratory_geometry=fields.get("assume_laboratory_geometry", False),
        )


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidSelectionError(f"{name} must be an integer, got {value!r}")
    return value


def _ranges(value: object, name: str = "required_ranges_nm") -> tuple[tuple[float, float], ...]:
    example = f"{name}=((1400.0, 1500.0),)"
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise InvalidSelectionError(
            f"{name} must be a sequence of (low_nm, high_nm) pairs such as {example}, got {value!r}"
        )
    result: list[tuple[float, float]] = []
    for item in value:
        if isinstance(item, str | bytes) or not isinstance(item, Iterable):
            raise InvalidSelectionError(
                f"{name} entries must be (low_nm, high_nm) pairs, got {item!r}"
            )
        pair = tuple(item)
        if len(pair) != 2:
            raise InvalidSelectionError(
                f"{name} entries must be (low_nm, high_nm) pairs, got {item!r}"
            )
        low = _number(pair[0], f"{name} low")
        high = _number(pair[1], f"{name} high")
        if not 0.0 < low < high:
            raise InvalidSelectionError(
                f"{name} entries must satisfy 0 < low_nm < high_nm, got {item!r}"
            )
        result.append((low, high))
    return tuple(result)


#: Core water-vapour absorption bands, nm, marked missing in spectra measured under sunlight
#: (``ProcessingOptions.sunlit_water_bands_nm``): the 1.38 um and 1.88 um bands, with the
#: limits of the AVIRIS "bad band" convention (about 1340 to 1450 nm and 1790 to 1970 nm).
#: A convention, not a measured quantity: Gao, B.-C., Montes, M. J., Davis, C. O., Goetz, A. F. H.
#: (2009), Atmospheric correction algorithms for hyperspectral remote sensing data of land and
#: ocean, Remote Sensing of Environment 113, S17-S24, doi:10.1016/j.rse.2007.12.015, discusses
#: these bands (near 940, 1140, 1380 and 1880 nm); the reviewer who confirmed the paper could not
#: verify the limits in it, and neither could the author of this module.
DEFAULT_SUNLIT_WATER_BANDS_NM: Final = ((1340.0, 1450.0), (1790.0, 1970.0))

#: Values of the options added after pack format 2.0 that say "this rule was not applied", used
#: when a pack recorded before the option existed is loaded.
_LEGACY_OPTIONS: Final[dict[str, Any]] = {
    "sunlit_water_bands_nm": [],
    "bridge_max_residual": 0.0,
    "bridge_min_width_nm": 20.0,
    "noise_relative_threshold": 0.0,
    "coarse_noise_lag_nm": 0.0,
    "spike_sigma": 0.0,
    "spike_min_amplitude": 0.03,
    "zero_pair_min_median": 0.0,
}


@dataclass(frozen=True)
class ProcessingOptions:
    """How each selected spectrum is checked, repaired and resampled.

    The rules are in ``docs/physics/materials.md`` section 4; the defaults are justified there.

    Args:
        max_gap_nm: widest run of missing samples, measured between the two valid samples that
            bracket it, that is filled by linear interpolation; also the step above which a
            source's axis may have a hole. Default 10 nm.
        max_fill_error: curvature guard: a fill is made only if ``W |s_right - s_left| / 8``
            (``W`` the bracket width, ``s`` the slopes on each flank over about 5 nm) is at most
            this, in reflectance; it is the error of a straight line across a parabola with that
            change of slope. Default 0.0025.
        clip_tolerance: samples outside ``[-tol, 1 + tol]`` are marked missing; resampled pack
            values inside ``[-tol, 0)`` and ``(1, 1 + tol]`` are clipped to 0 and 1 and
            recorded. Default 0.02, about the absolute calibration uncertainty of laboratory and
            field spectrometers.
        max_out_of_range_fraction: a spectrum with more than this fraction of its finite
            samples in the pack range outside the tolerance is excluded (wrong units, sentinel
            values) instead of having those samples marked. Default 0.05.
        noise_threshold: a 50 nm window whose noise estimate exceeds this (reflectance units,
            1 standard deviation of white noise) is marked ``noisy``. Default 0.002.
        noise_max_step_nm: the noise estimate uses only samples whose four neighbouring steps
            are all at most this, nm; coarser sampling cannot separate noise from features.
            Default 2.
        min_measured_fraction: the share of the pack range, weighted by nanometres, that must
            have a finite pack value for a spectrum to be kept. Default 0.55 (GHISA CONUS spectra
            measure 0.605 of 400 to 2500 nm; see ``docs/physics/materials.md`` section 4.6). When
            the pack range extends beyond 400 to 2500 nm the share is taken over the part of the
            pack range inside 400 to 2500 nm.
        required_ranges_nm: ``(low_nm, high_nm)`` pairs that must be fully measured. Default
            none.
        min_source_samples: fewer valid source samples than this inside the pack range exclude
            a spectrum. Default 10.
        scale_median_limit: a spectrum whose median measured value exceeds this is refused as
            percent-scaled or scaled-integer data. Default 1.5, OpenSpecLib's hard upper
            bound for reflectance (quality rule Q1).
        sunlit_water_bands_nm: ``(low_nm, high_nm)`` ranges marked missing, with reason
            ``opaque_atmosphere``, in every spectrum measured under sunlight (light source
            ``sun``; see ``processing.is_sunlit``), whatever the noise estimate says. Default
            :data:`DEFAULT_SUNLIT_WATER_BANDS_NM`; ``()`` turns the rule off.
        bridge_max_residual: a run of more than ``max_gap_nm`` and at least ``bridge_min_width_nm``
            (and at least 3 interior samples) on one straight line, with every sample within this
            of the chord between the bracketing samples (reflectance units), is a provider's
            interpolation and is marked ``interpolated_by_provider``. Default 1e-6, about 10
            float32 roundings: with 1e-4, 74 % of laboratory spectra of the release contain such a
            line, because sources store four decimals. 0 turns the rule off.
        bridge_min_width_nm: the narrowest bridge, nm (the width between the bracketing
            samples). Default 20, so the 13 nm straight stretch that ASD software leaves at the
            1000 nm detector overlap (about 8 % of the laboratory spectra of the release) is
            filled by the gap rule, not marked.
        noise_relative_threshold: a window is noisy only if its noise estimate also exceeds this
            fraction of the window's median reflectance (a fixed 0.002 is noise only against a
            small signal). Default 0.01; 0 turns the relative condition off.
        coarse_noise_lag_nm: the second differences of the coarse noise screen use neighbours
            this far on each side (data sampled more finely are compared at this lag, so data
            interpolated from a coarser native step are screened too). A 150 nm window is ``noisy``
            there when its estimate exceeds 6 times ``noise_threshold`` and 3 times
            ``noise_relative_threshold`` of the reflectance and its roughness at twice the lag is
            less than 1.5 times that at the lag (noise is as rough at every lag, a feature is 4
            times rougher). Default 10 nm; 0 turns the coarse screen off.
        spike_sigma, spike_min_amplitude: a sample that departs from the cubic through its four
            neighbours by more than ``spike_sigma`` robust standard deviations of its window and
            by more than ``spike_min_amplitude`` (and is the largest such departure within two
            samples) is marked ``spike``. Defaults 8 and 0.03; ``spike_sigma`` 0 turns the rule
            off.
        zero_pair_min_median: a run of two exact zeros is a fill value (not a measurement) when
            the median of the spectrum's non-zero finite values in the pack range exceeds this.
            Default 0.1; 0 turns the pair rule off (three zeros are always a fill value).
    """

    max_gap_nm: float = 10.0
    max_fill_error: float = 0.0025
    clip_tolerance: float = 0.02
    max_out_of_range_fraction: float = 0.05
    noise_threshold: float = 0.002
    noise_max_step_nm: float = 2.0
    min_measured_fraction: float = 0.55
    required_ranges_nm: tuple[tuple[float, float], ...] = ()
    min_source_samples: int = 10
    scale_median_limit: float = 1.5
    sunlit_water_bands_nm: tuple[tuple[float, float], ...] = DEFAULT_SUNLIT_WATER_BANDS_NM
    bridge_max_residual: float = 1e-6
    bridge_min_width_nm: float = 20.0
    noise_relative_threshold: float = 0.01
    coarse_noise_lag_nm: float = 10.0
    spike_sigma: float = 8.0
    spike_min_amplitude: float = 0.03
    zero_pair_min_median: float = 0.1

    def __post_init__(self) -> None:
        gap = _number(self.max_gap_nm, "max_gap_nm")
        if gap < 0.0:
            raise InvalidSelectionError(f"max_gap_nm must be >= 0 nm, got {gap!r}")
        fill_error = _number(self.max_fill_error, "max_fill_error")
        if fill_error < 0.0:
            raise InvalidSelectionError(f"max_fill_error must be >= 0, got {fill_error!r}")
        tol = _number(self.clip_tolerance, "clip_tolerance")
        if not 0.0 <= tol < 0.5:
            raise InvalidSelectionError(f"clip_tolerance must be in [0, 0.5), got {tol!r}")
        out_fraction = _number(self.max_out_of_range_fraction, "max_out_of_range_fraction")
        if not 0.0 <= out_fraction <= 1.0:
            raise InvalidSelectionError(
                f"max_out_of_range_fraction must be in [0, 1], got {out_fraction!r}"
            )
        noise = _number(self.noise_threshold, "noise_threshold")
        if noise <= 0.0:
            raise InvalidSelectionError(f"noise_threshold must be > 0, got {noise!r}")
        noise_step = _number(self.noise_max_step_nm, "noise_max_step_nm")
        if noise_step <= 0.0:
            raise InvalidSelectionError(f"noise_max_step_nm must be > 0 nm, got {noise_step!r}")
        bands = _ranges(self.sunlit_water_bands_nm, "sunlit_water_bands_nm")
        bridge = _number(self.bridge_max_residual, "bridge_max_residual")
        if not 0.0 <= bridge < 0.1:
            raise InvalidSelectionError(f"bridge_max_residual must be in [0, 0.1), got {bridge!r}")
        bridge_width = _number(self.bridge_min_width_nm, "bridge_min_width_nm")
        if bridge_width < 0.0:
            raise InvalidSelectionError(
                f"bridge_min_width_nm must be >= 0 nm, got {bridge_width!r}"
            )
        relative = _number(self.noise_relative_threshold, "noise_relative_threshold")
        if not 0.0 <= relative < 1.0:
            raise InvalidSelectionError(
                f"noise_relative_threshold must be in [0, 1), got {relative!r}"
            )
        lag = _number(self.coarse_noise_lag_nm, "coarse_noise_lag_nm")
        if not 0.0 <= lag <= 100.0:
            raise InvalidSelectionError(
                f"coarse_noise_lag_nm must be in [0, 100] nm (0 turns the screen off), got {lag!r}"
            )
        spike_sigma = _number(self.spike_sigma, "spike_sigma")
        if spike_sigma < 0.0:
            raise InvalidSelectionError(
                f"spike_sigma must be >= 0 (0 turns the rule off), got {spike_sigma!r}"
            )
        spike_amp = _number(self.spike_min_amplitude, "spike_min_amplitude")
        if spike_amp < 0.0:
            raise InvalidSelectionError(f"spike_min_amplitude must be >= 0, got {spike_amp!r}")
        zero_pair = _number(self.zero_pair_min_median, "zero_pair_min_median")
        if zero_pair < 0.0:
            raise InvalidSelectionError(
                f"zero_pair_min_median must be >= 0 (0 turns the rule off), got {zero_pair!r}"
            )
        floor = _number(self.min_measured_fraction, "min_measured_fraction")
        if not 0.0 < floor <= 1.0:
            raise InvalidSelectionError(f"min_measured_fraction must be in (0, 1], got {floor!r}")
        required = _ranges(self.required_ranges_nm)
        samples = _integer(self.min_source_samples, "min_source_samples")
        if samples < 2:
            raise InvalidSelectionError(f"min_source_samples must be >= 2, got {samples!r}")
        scale = _number(self.scale_median_limit, "scale_median_limit")
        if scale <= 1.0 + tol:
            raise InvalidSelectionError(
                f"scale_median_limit must exceed 1 + clip_tolerance = {1.0 + tol!r}, got {scale!r}"
            )
        object.__setattr__(self, "max_gap_nm", gap)
        object.__setattr__(self, "max_fill_error", fill_error)
        object.__setattr__(self, "clip_tolerance", tol)
        object.__setattr__(self, "max_out_of_range_fraction", out_fraction)
        object.__setattr__(self, "noise_threshold", noise)
        object.__setattr__(self, "noise_max_step_nm", noise_step)
        object.__setattr__(self, "min_measured_fraction", floor)
        object.__setattr__(self, "required_ranges_nm", required)
        object.__setattr__(self, "min_source_samples", samples)
        object.__setattr__(self, "scale_median_limit", scale)
        object.__setattr__(self, "sunlit_water_bands_nm", bands)
        object.__setattr__(self, "bridge_max_residual", bridge)
        object.__setattr__(self, "bridge_min_width_nm", bridge_width)
        object.__setattr__(self, "noise_relative_threshold", relative)
        object.__setattr__(self, "coarse_noise_lag_nm", lag)
        object.__setattr__(self, "spike_sigma", spike_sigma)
        object.__setattr__(self, "spike_min_amplitude", spike_amp)
        object.__setattr__(self, "zero_pair_min_median", zero_pair)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, as recorded in a pack."""
        return {
            "max_gap_nm": self.max_gap_nm,
            "max_fill_error": self.max_fill_error,
            "clip_tolerance": self.clip_tolerance,
            "max_out_of_range_fraction": self.max_out_of_range_fraction,
            "noise_threshold": self.noise_threshold,
            "noise_max_step_nm": self.noise_max_step_nm,
            "min_measured_fraction": self.min_measured_fraction,
            "required_ranges_nm": [list(pair) for pair in self.required_ranges_nm],
            "min_source_samples": self.min_source_samples,
            "scale_median_limit": self.scale_median_limit,
            "sunlit_water_bands_nm": [list(pair) for pair in self.sunlit_water_bands_nm],
            "bridge_max_residual": self.bridge_max_residual,
            "bridge_min_width_nm": self.bridge_min_width_nm,
            "noise_relative_threshold": self.noise_relative_threshold,
            "coarse_noise_lag_nm": self.coarse_noise_lag_nm,
            "spike_sigma": self.spike_sigma,
            "spike_min_amplitude": self.spike_min_amplitude,
            "zero_pair_min_median": self.zero_pair_min_median,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProcessingOptions:
        """Inverse of :meth:`to_dict`. An option added after a pack was recorded takes the value
        that turns its rule off, so the loaded options describe what was done.

        Raises:
            InvalidSelectionError: ``data`` is not a mapping, lacks an option that has no
                legacy value, has an unknown key, or a value is invalid; the message names
                the field and what would be valid.
        """
        names = tuple(cls().to_dict())
        fields = _fields(
            data,
            "processing options",
            tuple(name for name in names if name not in _LEGACY_OPTIONS),
            tuple(name for name in names if name in _LEGACY_OPTIONS),
        )
        return cls(**{key: fields[key] if key in fields else _LEGACY_OPTIONS[key] for key in names})


@dataclass(frozen=True)
class ClassRule:
    """Assign matching spectra to ``class_name``. Rules are tried in order; first match wins.

    A rule matches when every criterion it sets matches; at least one criterion is required.
    A spectrum that lacks the field a criterion tests (no subcategory, no description) does not
    match a rule that sets that criterion.

    Args:
        class_name: ``[A-Za-z0-9][A-Za-z0-9_.-]*``, at most 128 characters.
        categories: OpenSpecLib ``material_category`` values, or None.
        name_patterns: glob patterns on ``material_name`` (case-insensitive), or None.
        subcategories: OpenSpecLib ``material_subcategory`` values (exact, case-insensitive),
            for example ``("asphalt_new",)``; or None. The values in a release are listed in
            ``docs/physics/materials.md`` section 5.1.
        collections: collection ids (``"slum"``), or None.
        description_patterns: glob patterns (``*``, ``?``, ``[...]``), case-insensitive, matched
            against the whole ``sample_description`` (the free-text description of the sample;
            note that a pattern such as ``*moist*`` needs its stars), or None.
    """

    class_name: str
    categories: frozenset[str] | None = None
    name_patterns: tuple[str, ...] | None = None
    subcategories: frozenset[str] | None = None
    collections: frozenset[str] | None = None
    description_patterns: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.class_name, str) or _CLASS_NAME.fullmatch(self.class_name) is None:
            raise InvalidSelectionError(
                f"class_name must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}, got {self.class_name!r}"
            )
        if all(
            value is None
            for value in (
                self.categories,
                self.name_patterns,
                self.subcategories,
                self.collections,
                self.description_patterns,
            )
        ):
            raise InvalidSelectionError(
                f"class rule {self.class_name!r} needs at least one of categories, "
                "name_patterns, subcategories, collections, description_patterns"
            )
        if self.categories is not None:
            object.__setattr__(
                self,
                "categories",
                _vocabulary_set(self.categories, "categories", _spec.MATERIAL_CATEGORIES),
            )
        if self.name_patterns is not None:
            object.__setattr__(
                self, "name_patterns", _patterns(self.name_patterns, "name_patterns")
            )
        if self.subcategories is not None:
            object.__setattr__(
                self, "subcategories", _names(self.subcategories, "subcategories", _SUBCATEGORY)
            )
        if self.collections is not None:
            object.__setattr__(
                self, "collections", _names(self.collections, "collections", _COLLECTION_ID)
            )
        if self.description_patterns is not None:
            object.__setattr__(
                self,
                "description_patterns",
                _patterns(self.description_patterns, "description_patterns"),
            )

    def matches(
        self,
        material_category: str,
        material_name: str,
        material_subcategory: str | None = None,
        collection_id: str | None = None,
        sample_description: str | None = None,
    ) -> bool:
        """True if the spectrum falls under this rule (every criterion the rule sets matches)."""
        if self.categories is not None and material_category not in self.categories:
            return False
        if self.name_patterns is not None and not _matches(self.name_patterns, material_name):
            return False
        if self.subcategories is not None and (
            material_subcategory is None
            or material_subcategory.casefold() not in {v.casefold() for v in self.subcategories}
        ):
            return False
        if self.collections is not None and collection_id not in self.collections:
            return False
        return self.description_patterns is None or (
            sample_description is not None
            and _matches(self.description_patterns, sample_description)
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, as recorded in a pack."""
        return {
            "class_name": self.class_name,
            "categories": sorted(self.categories) if self.categories is not None else None,
            "name_patterns": list(self.name_patterns) if self.name_patterns else None,
            "subcategories": sorted(self.subcategories) if self.subcategories else None,
            "collections": sorted(self.collections) if self.collections else None,
            "description_patterns": (
                list(self.description_patterns) if self.description_patterns else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClassRule:
        """Inverse of :meth:`to_dict`.

        Raises:
            InvalidSelectionError: ``data`` is not a mapping, lacks ``class_name``,
                ``categories`` or ``name_patterns``, has another key, or a value is invalid; the
                message names the field and what would be valid. ``subcategories``,
                ``collections`` and ``description_patterns`` may be left out (a rule recorded
                before them set none).
        """
        fields = _fields(
            data,
            "class rule",
            ("class_name", "categories", "name_patterns"),
            ("subcategories", "collections", "description_patterns"),
        )
        categories = fields["categories"]
        patterns = fields["name_patterns"]
        subcategories = fields.get("subcategories")
        collections = fields.get("collections")
        descriptions = fields.get("description_patterns")
        return cls(
            class_name=fields["class_name"],
            categories=None
            if categories is None
            else _vocabulary_set(categories, "categories", _spec.MATERIAL_CATEGORIES),
            name_patterns=None
            if patterns is None
            else tuple(_members(patterns, "name_patterns", "a list of glob patterns or null")),
            subcategories=None
            if subcategories is None
            else frozenset(_members(subcategories, "subcategories", "a list of names or null")),
            collections=None
            if collections is None
            else frozenset(_members(collections, "collections", "a list of collection ids or null")),
            description_patterns=None
            if descriptions is None
            else tuple(
                _members(descriptions, "description_patterns", "a list of glob patterns or null")
            ),
        )


def assign_class(
    rules: tuple[ClassRule, ...],
    material_category: str,
    material_name: str,
    material_subcategory: str | None = None,
    collection_id: str | None = None,
    sample_description: str | None = None,
) -> str:
    """The class of a spectrum: the first matching rule's, else its ``material_category``."""
    for rule in rules:
        if rule.matches(
            material_category,
            material_name,
            material_subcategory,
            collection_id,
            sample_description,
        ):
            return rule.class_name
    return material_category
