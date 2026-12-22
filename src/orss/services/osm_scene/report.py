"""What the builder did, assumed and left out, in words and numbers."""

from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class Tally:
    """Counts how many of how many had a property assumed."""

    assumed: int = 0
    total: int = 0

    def add(self, assumed: bool) -> None:
        self.total += 1
        self.assumed += assumed


@dataclass
class BuildReport:
    """``lines()`` is the text people read."""

    tallies: dict[str, Tally] = field(default_factory=dict)
    lines_left_out: list[str] = field(default_factory=list)
    assumed_of: dict[tuple[str, int], set[str]] = field(default_factory=dict)
    """The properties assumed for each element, by (kind, id)."""

    def tally(self, what: str, assumed: bool, element: tuple[str, int] | None = None) -> None:
        self.tallies.setdefault(what, Tally()).add(assumed)
        if assumed and element is not None:
            self.assumed_of.setdefault(element, set()).add(what.split(": ")[1])

    def note(self, line: str) -> None:
        self.lines_left_out.append(line)

    def lines(self) -> tuple[str, ...]:
        found = [
            f"{t.assumed} of {t.total} {what}: {name} assumed"
            for (what, name), t in sorted(
                (tuple(k.split(": ")), v) for k, v in self.tallies.items()
            )
        ]
        return tuple(found + self.lines_left_out)

    def _split(self) -> Iterable[tuple[list[str], Tally]]:
        return ((key.split(": "), tally) for key, tally in self.tallies.items())

    def extend(self, lines: Iterable[str]) -> None:
        self.lines_left_out.extend(lines)
