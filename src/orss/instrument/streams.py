"""Random streams of the instrument model: one independent stream per row and column group.

The noise of a frame and the value of a fixed-pattern map in a pixel must not depend on how the
image was split into blocks or tiles, in what order they were computed, or on which thread. A
single sequential ``Generator`` cannot give that, so every random quantity is drawn from a
stream **derived from the caller's seed, the frame, the absolute row and the column group
alone**.

Derivation (stable; nothing depends on a global counter or on the order of calls)::

    root = SeedSequence(seed)        # the seed the caller passes; a SeedSequence is used as is
    words = entropy words of root + [number of entropy words]       # length is encoded
    child = SeedSequence(entropy=words,
                         spawn_key=root.spawn_key + (DOMAIN_INSTRUMENT, *key),
                         pool_size=root.pool_size)
    stream = numpy.random.Generator(numpy.random.PCG64(child))

``DOMAIN_INSTRUMENT = 0x4F525353_494E5354`` (the ASCII bytes of ``ORSS`` and ``INST``) is the
**first element of every key**. ``SeedSequence.spawn`` builds the keys of its children from
counters 0, 1, 2, ... only, so ordinary code that spawns from the same seed (``SeedSequence(42)
.spawn(2)[1].spawn(3)[2]``) can never produce a key of this package unless it spawns about
1.2 billion children at one level; and another stage that follows the same convention takes its
own domain constant (the table in ``docs/science/physics/instrument.md`` lists them). The run seed
recorded in the provenance is one integer, so this separation is what keeps the sensor's noise
independent of every other stage seeded from it.

Length encoding: NumPy pads the entropy of a seed with zeros, so ``5``, ``[5, 0]`` and
``[5, 0, 0, 0]`` would be the same seed. Appending the number of entropy words (always at least
1, so the last word is never 0) makes the padded words of different lengths different, and
leaves ``5``, ``[5]`` and ``SeedSequence(5)`` equal.

``key`` is one of

===================  ===========================================  ====================
what                 key (after the domain)                       drawn
===================  ===========================================  ====================
frame noise, shot    ``(STREAM_FRAME, frame, row, group, SHOT)``  Poisson of the signal
frame noise, dark    ``(STREAM_FRAME, frame, row, group, DARK)``  Poisson of the dark
frame noise, read    ``(STREAM_FRAME, frame, row, group, READ)``  standard normal
PRNU map             ``(STREAM_PRNU, row, group)``                standard normal
dark-current map     ``(STREAM_DARK_CURRENT, row, group)``        standard normal
offset map           ``(STREAM_OFFSET, row, group)``              standard normal
noise by ratio       ``(STREAM_RATIO, frame, row, group, SHOT)``  Poisson of the signal
noise by ratio       ``(STREAM_RATIO, frame, row, group, READ)``  standard normal
===================  ===========================================  ====================

``row`` is the **absolute** detector row (axis 0 of the cube), ``frame`` the exposure number
(default 0) and ``group`` the **absolute** column group: columns ``256 * group`` to
``256 * group + 255`` (:data:`COLUMN_GROUP_WIDTH`). Each stream draws the values of its row and
group in C order over ``(columns in the group, bands)``; a group is therefore drawn whole, bands
included, in a fixed order. A tile whose first column is a multiple of 256 and whose last column
is a multiple of 256 minus one, or the end of the image, gives bit-identical results to the whole
image. Why 256: creating the three streams of a row and group costs about 50 microseconds
(measured: a stream takes 17 microseconds), which is a fixed cost per group. A row of 256
pixels with 10 bands takes 0.30 ms, so the set-up is 17 % of it, and with 200 bands the row takes
5.5 ms and the set-up 1 %; with groups of 16 pixels the set-up would be about three quarters of
the time at 10 bands. Wider groups would cost nothing more but would force every tile to be a
multiple of that width; 256 columns is a common tile width. Because the
stream tag is part of the key, the same seed may safely be used for several maps and the frames:
they are independent, not copies of each other.

``SeedSequence.spawn`` is deliberately not used: it hands out children in call order, which
would make the result depend on the order in which blocks are processed.

All functions here are pure: they hold no state, so they are safe to call from any thread.

Reference: NumPy documentation, "Parallel random number generation" (``SeedSequence`` with an
explicit ``spawn_key``); M. E. O'Neill, PCG: a family of simple fast space-efficient
statistically good algorithms for random number generation (2014).
"""

from __future__ import annotations

import numbers
from collections.abc import Iterator, Sequence

import numpy as np
from numpy.random import Generator, SeedSequence

from orss.errors import InvalidInstrumentParameterError
from orss.instrument._validate import integer

__all__ = [
    "COLUMN_GROUP_WIDTH",
    "COMPONENT_DARK",
    "COMPONENT_READ",
    "COMPONENT_SHOT",
    "DOMAIN_INSTRUMENT",
    "STREAM_DARK_CURRENT",
    "STREAM_FRAME",
    "STREAM_OFFSET",
    "STREAM_PRNU",
    "STREAM_RATIO",
    "SeedLike",
    "as_seed_sequence",
    "check_column_start",
    "column_groups",
    "row_generator",
]

SeedLike = int | Sequence[int] | SeedSequence

#: First element of every key of this package: the ASCII bytes of "ORSS" and "INST". Spawn
#: counters are small integers, so ``SeedSequence.spawn`` chains cannot reach it. Other packages
#: reserve their own constants in the table of ``docs/science/physics/instrument.md``.
DOMAIN_INSTRUMENT = 0x4F525353_494E5354

#: Width of a column group, pixels. See the module docstring for the reason.
COLUMN_GROUP_WIDTH = 256

STREAM_PRNU = 1
STREAM_DARK_CURRENT = 2
STREAM_OFFSET = 3
STREAM_FRAME = 4
STREAM_RATIO = 5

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


def _entropy_words(root: SeedSequence) -> list[int]:
    entropy: object = root.entropy
    if isinstance(entropy, numbers.Integral):
        return [int(entropy)]
    if isinstance(entropy, Sequence | np.ndarray):
        return [int(word) for word in entropy]
    raise InvalidInstrumentParameterError(  # pragma: no cover - SeedSequence always has entropy
        f"the seed sequence has unusable entropy {entropy!r}"
    )


def row_generator(root: SeedSequence, *key: int) -> Generator:
    """The stream for ``key`` under ``root``; see the module docstring for the derivation.

    ``key`` is what follows :data:`DOMAIN_INSTRUMENT` in the table of the module docstring, for
    example ``(STREAM_FRAME, frame, row, group, COMPONENT_SHOT)``.
    """
    words = _entropy_words(root)
    child = SeedSequence(
        entropy=[*words, len(words)],
        spawn_key=(*root.spawn_key, DOMAIN_INSTRUMENT, *key),
        pool_size=root.pool_size,
    )
    return Generator(np.random.PCG64(child))


def check_column_start(column_start: object) -> int:
    """``column_start`` as an int: non-negative and a multiple of :data:`COLUMN_GROUP_WIDTH`.

    A tile that starts inside a column group cannot be drawn from the group's stream, so it is
    refused with the nearest valid start in the message.
    """
    start = integer("column_start", column_start, minimum=0)
    if start % COLUMN_GROUP_WIDTH:
        below = start - start % COLUMN_GROUP_WIDTH
        raise InvalidInstrumentParameterError(
            f"column_start must be a multiple of {COLUMN_GROUP_WIDTH} (the width of a column "
            f"group; the noise of a group is drawn from one stream), got {start}; start the "
            f"tile at column {below} or {below + COLUMN_GROUP_WIDTH}"
        )
    return start


def column_groups(n_columns: int, column_start: int = 0) -> Iterator[tuple[int, slice]]:
    """The column groups of a tile of ``n_columns`` columns starting at absolute ``column_start``.

    Yields ``(group, local slice)``: the absolute group index and the slice of the tile's
    columns that belong to it (up to :data:`COLUMN_GROUP_WIDTH` columns; fewer at the tile's
    end). ``column_start`` must be a multiple of the width (:func:`check_column_start`).
    """
    first = column_start // COLUMN_GROUP_WIDTH
    for k in range(-(-n_columns // COLUMN_GROUP_WIDTH)):
        lo = k * COLUMN_GROUP_WIDTH
        yield first + k, slice(lo, min(lo + COLUMN_GROUP_WIDTH, n_columns))
