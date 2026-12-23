"""Drawing spectra of a class from a per-run view.

A pack class is a pile of measured spectra that is far from balanced: in OpenSpecLib v0.3.0
one EcoSIS dataset holds 85% of the vegetation spectra and one marine-litter dataset 86% of
the man-made ones. Drawing uniformly over spectra therefore returns that one dataset almost
always. The default here is **hierarchical**: uniform over datasets, then over material names
within the dataset, then over spectra, so a large dataset does not drown a small one and one
material name with thousands of repeated measurements does not drown the others of its
dataset. The rules are in ``docs/science/physics/materials.md`` section 5.4.

Sampling works on a :class:`~orss.materials.RunView`, so a draw is never a spectrum that
is unusable for the run.
"""

from __future__ import annotations

import hashlib
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from orss.errors import MixedScaleError, SamplingError
from orss.materials._composition import dataset_label

if TYPE_CHECKING:
    from orss.materials._pack_records import SpectrumRecord
    from orss.materials.runview import RunView, ViewSpectrum

__all__ = [
    "MAX_DRAW",
    "ClassSampler",
    "SamplingMode",
    "SamplingOptions",
    "class_generator",
    "selection_probabilities",
]


class SamplingMode(StrEnum):
    """How the probability of each spectrum of a class is set.

    * ``HIERARCHICAL`` (default): uniform over datasets, then over material names within the
      dataset, then over spectra. ``p = 1 / (D · M_d · N_dm)`` for ``D`` datasets, ``M_d``
      material names in dataset ``d`` and ``N_dm`` spectra of name ``m`` in it.
    * ``UNIFORM``: every spectrum equally likely (``p = 1 / N``): large datasets dominate.
    * ``WEIGHTED``: ``p`` proportional to the caller's weight of each spectrum.
    """

    HIERARCHICAL = "hierarchical"
    UNIFORM = "uniform"
    WEIGHTED = "weighted"


_SCALES = ("sample", "canopy", "unknown")
#: The most spectra one ``draw`` returns: a request for more is almost certainly a mistake (a
#: draw of 10^9 would try to allocate 8 GB of random numbers before returning a single spectrum).
MAX_DRAW: Final = 1 << 24


@dataclass(frozen=True, eq=False)
class SamplingOptions:
    """Options of class sampling. Immutable and hashable; the ``weights`` mapping is copied
    into a read-only one when the options are made, so changing the dict you passed afterwards
    changes nothing.

    Args:
        mode: a :class:`SamplingMode` or its value. Default hierarchical.
        weights: for ``WEIGHTED``, ``{spectrum_id: weight}`` covering every spectrum the draw
            can return (after the scale choice); each weight a finite real number >= 0 (Python
            or NumPy), the weights together summing to a finite number > 0 (1e308 + 1e308
            overflows and is refused). Refused in any other mode.
        scale: draw only spectra of this measurement scale (``"sample"``, ``"canopy"`` or
            ``"unknown"``). ``None`` (default): the class must hold one scale, see
            ``mixed_scales``.
        mixed_scales: allow a class that holds more than one scale (the probabilities are then
            set over all of them, as if they were one pile). Default False: such a class
            raises :class:`~orss.errors.MixedScaleError` unless ``scale`` is given, because a
            leaf spectrum and a canopy spectrum are not interchangeable.

    Raises:
        SamplingError: a field that is not valid, naming it and what would be.
    """

    mode: SamplingMode = SamplingMode.HIERARCHICAL
    weights: Mapping[str, float] | None = None
    scale: str | None = None
    mixed_scales: bool = False

    def __post_init__(self) -> None:
        try:
            mode = SamplingMode(self.mode)
        except ValueError:
            raise SamplingError(
                f"mode must be one of {[m.value for m in SamplingMode]}, got {self.mode!r}"
            ) from None
        object.__setattr__(self, "mode", mode)
        frozen: Mapping[str, float] | None = None
        if mode is SamplingMode.WEIGHTED:
            if self.weights is None:
                raise SamplingError(
                    "mode 'weighted' needs weights={spectrum_id: weight}; build it from "
                    "view.members(class_name)"
                )
            frozen = _freeze_weights(self.weights)
        elif self.weights is not None:
            raise SamplingError(f"weights are used only with mode 'weighted', not {mode.value!r}")
        object.__setattr__(self, "weights", frozen)
        if self.scale is not None and self.scale not in _SCALES:
            raise SamplingError(f"scale must be one of {list(_SCALES)} or None, got {self.scale!r}")
        if not isinstance(self.mixed_scales, bool):
            raise SamplingError(f"mixed_scales must be True or False, got {self.mixed_scales!r}")

    def _key(self) -> tuple[Any, ...]:
        items = None if self.weights is None else tuple(self.weights.items())
        return (self.mode, items, self.scale, self.mixed_scales)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SamplingOptions):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form (inverse of :meth:`from_dict`)."""
        return {
            "mode": self.mode.value,
            "weights": None if self.weights is None else dict(self.weights),
            "scale": self.scale,
            "mixed_scales": self.mixed_scales,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SamplingOptions:
        """Options from a JSON-like mapping with the keys ``mode``, ``weights``, ``scale`` and
        ``mixed_scales`` (all optional).

        Raises:
            SamplingError: ``data`` is not a mapping, has another key, or a value is invalid.
        """
        if not isinstance(data, Mapping):
            raise SamplingError(f"sampling options must be an object, got {type(data).__name__}")
        unknown = sorted(set(data) - {"mode", "weights", "scale", "mixed_scales"}, key=str)
        if unknown:
            raise SamplingError(
                f"unknown sampling option {unknown}; valid: mode, weights, scale, mixed_scales"
            )
        return cls(**dict(data))


def _freeze_weights(weights: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(weights, Mapping):
        raise SamplingError(
            f"weights must be a mapping {{spectrum_id: weight}}, got {type(weights).__name__}"
        )
    frozen: dict[str, float] = {}
    for key in weights:
        value: Any = weights[key]
        if (
            isinstance(value, bool | np.bool_)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
            or value < 0
        ):
            raise SamplingError(f"weight of {key!r} must be a finite number >= 0, got {value!r}")
        frozen[str(key)] = float(value)
    try:
        total = math.fsum(frozen.values())
    except OverflowError:
        total = math.inf
    if frozen and not (math.isfinite(total) and total > 0.0):
        raise SamplingError(
            f"weights must sum to a finite number greater than 0, got {total!r} (the weights "
            "overflow when added, or are all 0)"
        )
    return MappingProxyType(dict(sorted(frozen.items())))


def resolve_options(options: object) -> SamplingOptions:
    """``options`` or the default; anything else is refused with a message that says what to
    pass."""
    if options is None:
        return SamplingOptions()
    if not isinstance(options, SamplingOptions):
        raise SamplingError(
            f"options must be a SamplingOptions (for JSON, SamplingOptions.from_dict(...)), got "
            f"{type(options).__name__}"
        )
    return options


def selection_probabilities(
    records: Sequence[SpectrumRecord], options: SamplingOptions
) -> NDArray[np.float64]:
    """The probability of each of ``records`` (one class, already restricted to one scale)
    under ``options``; they sum to 1.

    Hierarchical: group by dataset (:func:`~orss.materials._composition.dataset_label`), then by
    ``material_name``; ``p = 1 / (D · M_d · N_dm)``. Uniform: ``1 / N``. Weighted: weight over
    the sum of weights.

    Raises:
        SamplingError: no records, a weight missing for a record, or weights summing to 0 or to
            something that is not finite.
    """
    n = len(records)
    if n == 0:
        raise SamplingError("no spectrum to draw from")
    mode = SamplingMode(options.mode)
    if mode is SamplingMode.UNIFORM:
        return np.full(n, 1.0 / n)
    if mode is SamplingMode.WEIGHTED:
        weights = options.weights or {}
        missing = [r.spectrum_id for r in records if r.spectrum_id not in weights]
        if missing:
            raise SamplingError(
                f"weights lack {len(missing)} spectra the draw can return, for example "
                f"{missing[0]!r}; give a weight (0 to exclude) for every member"
            )
        w = np.array([float(weights[r.spectrum_id]) for r in records])
        total = float(w.sum())
        if not (math.isfinite(total) and total > 0.0):
            raise SamplingError(
                f"the weights of the spectra in the class sum to {total!r}; they must sum to a "
                "finite number greater than 0"
            )
        weighted: NDArray[np.float64] = w / total
        return weighted
    tree: dict[str, dict[str, list[int]]] = {}
    for position, record in enumerate(records):
        label = dataset_label(record.collection_id, record.dataset_id)
        tree.setdefault(label, {}).setdefault(record.material_name, []).append(position)
    probability = np.empty(n)
    for names in tree.values():
        for members in names.values():
            probability[members] = 1.0 / (len(tree) * len(names) * len(members))
    return probability


def class_probabilities(
    view: RunView, class_name: str, options: SamplingOptions
) -> tuple[tuple[int, ...], NDArray[np.float64]]:
    """``(rows, probabilities)`` of the spectra a draw of ``class_name`` can return: the rows
    of the class, restricted to ``options.scale`` if set; a class of more than one scale is
    refused unless ``options.mixed_scales``."""
    rows = view.rows(class_name)
    if options.scale is not None:
        chosen = tuple(row for row in rows if view.records[row].scale == options.scale)
        if not chosen:
            raise SamplingError(
                f"class {class_name!r} has no usable spectrum of scale {options.scale!r}; "
                f"scales present: {view.scales(class_name)}"
            )
        rows = chosen
    elif not options.mixed_scales:
        scales = view.scales(class_name)
        if len(scales) > 1:
            raise MixedScaleError(
                f"class {class_name!r} holds spectra of more than one measurement scale "
                f"{scales}; choose one with SamplingOptions(scale=...) or allow the mix with "
                "SamplingOptions(mixed_scales=True) (per class: sampler(seed, options_by_class="
                "{...}); per draw: draw(class_name, n, options=...))",
                class_name=class_name,
                scales=scales,
            )
    probability = selection_probabilities([view.records[row] for row in rows], options)
    return rows, probability


def _distribution(
    view: RunView, class_name: str, options: SamplingOptions
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """``(rows, cumulative probability)`` of a draw: the cumulative sum, normalised to end at 1."""
    rows, probability = class_probabilities(view, class_name, options)
    cumulative = np.cumsum(probability)
    cumulative /= cumulative[-1]
    return np.asarray(rows, dtype=np.int64), cumulative


def _draw(
    rows: NDArray[np.int64],
    cumulative: NDArray[np.float64],
    rng: np.random.Generator,
    n: int,
) -> NDArray[np.int64]:
    position = np.searchsorted(cumulative, rng.random(n), side="right")
    position = np.minimum(position, len(rows) - 1)
    return rows[position]


def draw_rows(
    view: RunView,
    class_name: str,
    rng: np.random.Generator,
    n: int,
    options: SamplingOptions,
) -> NDArray[np.int64]:
    """``n`` rows of ``view`` drawn with replacement, one uniform number each from ``rng``:
    the row whose cumulative probability first exceeds it."""
    rows, cumulative = _distribution(view, class_name, options)
    return _draw(rows, cumulative, rng, n)


def class_generator(seed: np.random.SeedSequence | int, class_name: str) -> np.random.Generator:
    """The generator of one class: independent of every other class and of the order of draws.

    It is ``numpy.random.default_rng`` of a ``SeedSequence`` with the caller's entropy and a
    spawn key extended by four 32-bit words of the SHA-256 of the class name. The same
    ``seed`` and class name give the same stream everywhere; distinct class names give
    streams that are independent in the sense of ``SeedSequence`` (distinct spawn keys).

    Args:
        seed: a ``SeedSequence`` or an integer (``SeedSequence(seed)``).
        class_name: the class.
    """
    sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    digest = hashlib.sha256(class_name.encode("utf-8")).digest()
    words = tuple(int.from_bytes(digest[4 * i : 4 * i + 4], "little") for i in range(4))
    child: Any = np.random.SeedSequence(
        entropy=sequence.entropy,
        spawn_key=(*sequence.spawn_key, *words),
        pool_size=sequence.pool_size,
    )
    return np.random.default_rng(child)


def _seed_sequence(seed: object) -> np.random.SeedSequence:
    if isinstance(seed, np.random.SeedSequence):
        return seed
    candidate: Any = seed
    if (
        isinstance(candidate, bool | np.bool_)
        or not isinstance(candidate, numbers.Integral)
        or candidate < 0
    ):
        raise SamplingError(
            "seed must be a non-negative integer or a numpy.random.SeedSequence, got "
            f"{seed!r} ({type(seed).__name__})"
        )
    return np.random.SeedSequence(int(candidate))


class ClassSampler:
    """Draws spectra from a :class:`RunView`, each class from its own generator.

    The generator of a class is :func:`class_generator` of the seed and the class name, so
    the draws of a class depend only on the seed, the class and how many draws of that class
    came before: drawing class A never changes the draws of class B. Create one sampler per
    run and keep it: a new sampler with the same seed repeats the same draws.

    Options apply per draw, per class or to the whole sampler, the most specific winning:
    ``draw(class_name, n, options=...)``, then ``options_by_class[class_name]``, then
    ``options``, then the defaults. The probabilities of a class under one set of options are
    computed once and kept (the options are immutable and hashable), so repeated draws cost
    one random number per spectrum.

    Args:
        view: the per-run view.
        seed: a non-negative integer or a ``SeedSequence``.
        options: the options of every class not named in ``options_by_class``; default
            hierarchical.
        options_by_class: ``{class_name: SamplingOptions}``; each class must have a usable
            spectrum in the view.

    Raises:
        SamplingError: bad ``seed`` or options.
        UnknownMaterialClassError: ``options_by_class`` names a class the view does not have.
    """

    def __init__(
        self,
        view: RunView,
        seed: np.random.SeedSequence | int,
        options: SamplingOptions | None = None,
        *,
        options_by_class: Mapping[str, SamplingOptions] | None = None,
    ) -> None:
        self._view = view
        self._seed = _seed_sequence(seed)
        self._options = resolve_options(options)
        by_class: dict[str, SamplingOptions] = {}
        if options_by_class is not None:
            if not isinstance(options_by_class, Mapping):
                raise SamplingError(
                    "options_by_class must be a mapping {class_name: SamplingOptions}, got "
                    f"{type(options_by_class).__name__}"
                )
            for name, chosen in options_by_class.items():
                view.rows(name)  # refuses a class the view does not have, listing those it has
                by_class[name] = resolve_options(chosen)
        self._by_class = by_class
        self._generators: dict[str, np.random.Generator] = {}
        self._cache: dict[tuple[str, SamplingOptions], tuple[Any, Any]] = {}

    @property
    def options(self) -> SamplingOptions:
        """The sampler's default options."""
        return self._options

    @property
    def options_by_class(self) -> Mapping[str, SamplingOptions]:
        """The per-class options (a read-only copy)."""
        return MappingProxyType(dict(self._by_class))

    def options_for(self, class_name: str) -> SamplingOptions:
        """The options a draw of ``class_name`` uses unless the draw gives its own."""
        return self._by_class.get(class_name, self._options)

    def draw(
        self, class_name: str, n: int = 1, options: SamplingOptions | None = None
    ) -> tuple[ViewSpectrum, ...]:
        """``n`` spectra of the class, drawn with replacement.

        Args:
            class_name: a class of the view.
            n: how many, from 1 to :data:`MAX_DRAW`.
            options: options for this draw only; default: the class's (``options_by_class``),
                else the sampler's.

        Raises:
            SamplingError: ``n`` is not an integer from 1 to :data:`MAX_DRAW`, or the options
                or weights are invalid.
            UnknownMaterialClassError: no usable spectrum of the class.
            MixedScaleError: the class holds more than one scale and the options choose none.
        """
        count: Any = n
        if isinstance(count, bool | np.bool_) or not isinstance(count, numbers.Integral):
            raise SamplingError(f"n must be an integer from 1 to {MAX_DRAW}, got {n!r}")
        amount = int(count)
        if not 1 <= amount <= MAX_DRAW:
            raise SamplingError(f"n must be an integer from 1 to {MAX_DRAW}, got {n!r}")
        view = self._view
        view.rows(class_name)  # refuse an unknown class before a generator exists for it
        chosen = self.options_for(class_name) if options is None else resolve_options(options)
        key = (class_name, chosen)
        distribution = self._cache.get(key)
        if distribution is None:
            distribution = self._cache[key] = _distribution(view, class_name, chosen)
        generator = self._generators.get(class_name)
        if generator is None:
            generator = self._generators[class_name] = class_generator(self._seed, class_name)
        rows = _draw(distribution[0], distribution[1], generator, amount)
        return tuple(view.spectrum(int(r)) for r in rows)
