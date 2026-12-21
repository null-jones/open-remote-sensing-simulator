"""Drawing spectra of a class from a per-run view.

A pack class is a pile of measured spectra that is far from balanced: in OpenSpecLib v0.3.0
one EcoSIS dataset holds 85% of the vegetation spectra and one marine-litter dataset 86% of
the man-made ones. Drawing uniformly over spectra therefore returns that one dataset almost
always. The default here is **hierarchical**: uniform over datasets, then over material names
within the dataset, then over spectra, so a large dataset does not drown a small one and one
material name with thousands of repeated measurements does not drown the others of its
dataset. The rules are in ``docs/physics/materials.md`` section 6.10.

Sampling works on a :class:`~orss.materials.RunView`, so a draw is never a spectrum that
is unusable for the run.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import MixedScaleError, SamplingError
from orss.materials._composition import dataset_label

if TYPE_CHECKING:
    from orss.materials.pack import PackSpectrum, SpectrumRecord
    from orss.materials.runview import RunView

__all__ = [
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


@dataclass(frozen=True)
class SamplingOptions:
    """Options of class sampling.

    Args:
        mode: a :class:`SamplingMode` or its value. Default hierarchical.
        weights: for ``WEIGHTED``, ``{spectrum_id: weight}`` covering every spectrum the draw
            can return (after the scale choice); weights are finite and >= 0 with a positive
            sum. Refused in any other mode.
        scale: draw only spectra of this measurement scale (``"sample"``, ``"canopy"`` or
            ``"unknown"``). ``None`` (default): the class must hold one scale, see
            ``mixed_scales``.
        mixed_scales: allow a class that holds more than one scale (the probabilities are then
            set over all of them, as if they were one pile). Default False: such a class
            raises :class:`~orss.errors.MixedScaleError` unless ``scale`` is given, because a
            leaf spectrum and a canopy spectrum are not interchangeable.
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
        if mode is SamplingMode.WEIGHTED:
            if self.weights is None:
                raise SamplingError(
                    "mode 'weighted' needs weights={spectrum_id: weight}; build it from "
                    "view.members(class_name)"
                )
            for key, value in self.weights.items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise SamplingError(
                        f"weight of {key!r} must be a finite number >= 0, got {value!r}"
                    )
        elif self.weights is not None:
            raise SamplingError(f"weights are used only with mode 'weighted', not {mode.value!r}")
        if self.scale is not None and self.scale not in ("sample", "canopy", "unknown"):
            raise SamplingError(
                f"scale must be 'sample', 'canopy', 'unknown' or None, got {self.scale!r}"
            )
        if not isinstance(self.mixed_scales, bool):
            raise SamplingError(f"mixed_scales must be True or False, got {self.mixed_scales!r}")


def selection_probabilities(
    records: Sequence[SpectrumRecord], options: SamplingOptions
) -> NDArray[np.float64]:
    """The probability of each of ``records`` (one class, already restricted to one scale)
    under ``options``; they sum to 1.

    Hierarchical: group by dataset (:func:`~orss.materials._composition.dataset_label`), then by
    ``material_name``; ``p = 1 / (D · M_d · N_dm)``. Uniform: ``1 / N``. Weighted: weight over
    the sum of weights.

    Raises:
        SamplingError: no records, a weight missing for a record, or weights summing to 0.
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
        if not total > 0.0:
            raise SamplingError("the weights of the spectra in the class sum to 0")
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
                "SamplingOptions(mixed_scales=True)",
                class_name=class_name,
                scales=scales,
            )
    probability = selection_probabilities([view.records[row] for row in rows], options)
    return rows, probability


def draw_rows(
    view: RunView,
    class_name: str,
    rng: np.random.Generator,
    n: int,
    options: SamplingOptions,
) -> NDArray[np.int64]:
    """``n`` rows of ``view`` drawn with replacement, one uniform number each from ``rng``:
    the row whose cumulative probability first exceeds it."""
    rows, probability = class_probabilities(view, class_name, options)
    cumulative = np.cumsum(probability)
    cumulative /= cumulative[-1]
    position = np.searchsorted(cumulative, rng.random(n), side="right")
    position = np.minimum(position, len(rows) - 1)
    return np.asarray(rows, dtype=np.int64)[position]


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


class ClassSampler:
    """Draws spectra from a :class:`RunView`, each class from its own generator.

    The generator of a class is :func:`class_generator` of the seed and the class name, so
    the draws of a class depend only on the seed, the class and how many draws of that class
    came before: drawing class A never changes the draws of class B. Create one sampler per
    run and keep it: a new sampler with the same seed repeats the same draws.

    Args:
        view: the per-run view.
        seed: a ``SeedSequence`` or an integer.
        options: the sampling options; default hierarchical.
    """

    def __init__(
        self,
        view: RunView,
        seed: np.random.SeedSequence | int,
        options: SamplingOptions | None = None,
    ) -> None:
        self._view = view
        self._seed = (
            seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        )
        self._options = SamplingOptions() if options is None else options
        self._generators: dict[str, np.random.Generator] = {}

    @property
    def options(self) -> SamplingOptions:
        """The sampling options."""
        return self._options

    def draw(self, class_name: str, n: int = 1) -> tuple[PackSpectrum, ...]:
        """``n`` spectra of the class, drawn with replacement.

        Raises:
            ValueError: ``n`` is not a positive integer.
            UnknownMaterialClassError, MixedScaleError, SamplingError: see
                :meth:`RunView.probabilities`.
        """
        from orss.materials.pack import PackSpectrum

        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        view = self._view
        view.rows(class_name)  # refuse an unknown class before a generator exists for it
        generator = self._generators.get(class_name)
        if generator is None:
            generator = self._generators[class_name] = class_generator(self._seed, class_name)
        rows = draw_rows(view, class_name, generator, n, self._options)
        return tuple(PackSpectrum(view.records[int(r)], view.values[int(r)]) for r in rows)
