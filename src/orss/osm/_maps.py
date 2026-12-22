"""Read-only, picklable mappings for an extract.

Element ids come from the file, and Python hashes an ``int`` to itself, so a file can choose
ids that all fall on one another in a ``dict`` and make lookups quadratic. The ids are
therefore stored as bytes, whose hashes differ from process to process.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable, Iterator, Mapping, ValuesView
from typing import Protocol

__all__ = ["NO_TAGS", "IdMap", "Tags", "id_key"]


class _HasId(Protocol):
    @property
    def id(self) -> int: ...


def id_key(element_id: int) -> bytes:
    """The stored form of a signed 64-bit id."""
    return operator.index(element_id).to_bytes(8, "little", signed=True)


class IdMap[T: _HasId](Mapping[int, T]):
    """Elements by id, in the order first read."""

    __slots__ = ("_held",)

    def __init__(self, held: dict[bytes, T]) -> None:
        self._held = held

    def __getitem__(self, element_id: int) -> T:
        try:
            return self._held[id_key(element_id)]
        except (KeyError, OverflowError, TypeError):
            raise KeyError(element_id) from None

    def __iter__(self) -> Iterator[int]:
        return (element.id for element in self._held.values())

    def __len__(self) -> int:
        return len(self._held)

    def values(self) -> ValuesView[T]:
        return self._held.values()

    def __eq__(self, other: object) -> bool:
        if isinstance(other, IdMap):
            return bool(self._held == other._held)
        return super().__eq__(other)

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[object, ...]:
        return _restore, (tuple(self._held.values()),)


def _restore[T: _HasId](elements: Iterable[T]) -> IdMap[T]:
    return IdMap({id_key(e.id): e for e in elements})


class Tags(Mapping[str, str]):
    """The tags of one element."""

    __slots__ = ("_held",)

    def __init__(self, held: dict[str, str]) -> None:
        self._held = held

    def __getitem__(self, key: str) -> str:
        return self._held[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Tags):
            return self._held == other._held
        return super().__eq__(other)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"Tags({self._held!r})"

    def __reduce__(self) -> tuple[object, ...]:
        return Tags, (self._held,)


NO_TAGS = Tags({})
