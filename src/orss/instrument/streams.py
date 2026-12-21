"""Random streams of the instrument model: one independent stream per detector row.

The noise of a frame and the value of a fixed-pattern map in a pixel must not depend on how the
image was split into blocks, in what order the blocks were computed, or on which thread. A
single sequential ``Generator`` cannot give that, so every random quantity is drawn from a
stream **derived from the caller's seed and the row alone**.

Derivation (stable; nothing depends on a global counter or on the order of calls)::

    root = SeedSequence(seed)  # the seed the caller passes; a SeedSequence is used as is
    child = SeedSequence(
        entropy=root.entropy, spawn_key=root.spawn_key + key, pool_size=root.pool_size
    )
    stream = numpy.random.Generator(numpy.random.PCG64(child))

with ``key`` one of

========================  ==========================================  =====================
what                      key                                         drawn
========================  ==========================================  =====================
frame noise, shot         ``(STREAM_FRAME, frame, row, COMPONENT_SHOT)``   Poisson of the signal
frame noise, dark         ``(STREAM_FRAME, frame, row, COMPONENT_DARK)``   Poisson of the dark
frame noise, read         ``(STREAM_FRAME, frame, row, COMPONENT_READ)``   standard normal
PRNU map                  ``(STREAM_PRNU, row)``                           standard normal
dark-current map          ``(STREAM_DARK_CURRENT, row)``                   standard normal
offset map                ``(STREAM_OFFSET, row)``                         standard normal
========================  ==========================================  =====================

``row`` is the **absolute** detector row (axis 0 of the cube) and ``frame`` the exposure number
(default 0). Each stream draws its row's values in C order. Because the stream tag is part of
the key, the same seed may safely be used for several maps and the frames: they are
independent, not copies of each other (NumPy's ``SeedSequence`` mixes the whole key). Two
different seeds give independent streams as usual.

``SeedSequence.spawn`` is deliberately not used: it hands out children in call order, which
would make the result depend on the order in which blocks are processed.

All functions here are pure: they hold no state, so they are safe to call from any thread.

Reference: NumPy documentation, "Parallel random number generation" (``SeedSequence`` with an
explicit ``spawn_key``); M. E. O'Neill, PCG: a family of simple fast space-efficient
statistically good algorithms for random number generation (2014).
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence

import numpy as np
from numpy.random import Generator, SeedSequence

from orss.errors import InvalidInstrumentParameterError
from orss.instrument._validate import integer

__all__ = [
    "COMPONENT_DARK",
    "COMPONENT_READ",
    "COMPONENT_SHOT",
    "STREAM_DARK_CURRENT",
    "STREAM_FRAME",
    "STREAM_OFFSET",
    "STREAM_PRNU",
    "SeedLike",
    "as_seed_sequence",
    "row_generator",
]

SeedLike = int | Sequence[int] | SeedSequence

STREAM_PRNU = 1
STREAM_DARK_CURRENT = 2
STREAM_OFFSET = 3
STREAM_FRAME = 4

COMPONENT_SHOT = 0
COMPONENT_DARK = 1
COMPONENT_READ = 2


def as_seed_sequence(name: str, seed: object) -> SeedSequence:
    """The root :class:`~numpy.random.SeedSequence` for ``seed``.

    Accepts a ``SeedSequence`` (used as is), a non-negative integer (Python or NumPy) or a
    sequence of them. Refuses ``None`` (non-reproducible), a ``Generator`` or ``BitGenerator``
    (their state is sequential, so results would depend on call order), floats and strings.
    """
    if isinstance(seed, SeedSequence):
        return seed
    if isinstance(seed, Generator | np.random.BitGenerator | np.random.RandomState):
        raise InvalidInstrumentParameterError(
            f"{name} must be a seed (an int, a sequence of ints or a numpy.random.SeedSequence), "
            f"not a {type(seed).__name__}: a stateful generator makes the result depend on the "
            "order of calls and on the block size. Pass numpy.random.SeedSequence(entropy)"
        )
    if seed is None:
        raise InvalidInstrumentParameterError(
            f"{name} is None; pass a seed (an int, a sequence of ints or a "
            "numpy.random.SeedSequence) so that the result is reproducible"
        )
    if isinstance(seed, bool | str | bytes | float):
        raise InvalidInstrumentParameterError(
            f"{name} must be an int, a sequence of ints or a numpy.random.SeedSequence, "
            f"got {type(seed).__name__} {seed!r}"
        )
    if isinstance(seed, numbers.Integral):
        entropy: int | list[int] = integer(name, seed, minimum=0)
    elif isinstance(seed, Sequence | np.ndarray):
        entropy = [integer(f"{name}[{i}]", v, minimum=0) for i, v in enumerate(seed)]
        if not entropy:
            raise InvalidInstrumentParameterError(f"{name} must not be an empty sequence")
    else:
        raise InvalidInstrumentParameterError(
            f"{name} must be an int, a sequence of ints or a numpy.random.SeedSequence, "
            f"got {type(seed).__name__}"
        )
    return SeedSequence(entropy)


def row_generator(root: SeedSequence, *key: int) -> Generator:
    """The stream for ``key`` under ``root``; see the module docstring for the derivation."""
    child = SeedSequence(
        entropy=root.entropy,
        spawn_key=(*root.spawn_key, *key),
        pool_size=root.pool_size,
    )
    return Generator(np.random.PCG64(child))
