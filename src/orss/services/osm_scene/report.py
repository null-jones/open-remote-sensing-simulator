"""What the builder did, assumed and left out, in words and numbers."""

from collections.abc import Iterable
from dataclasses import dataclass, field

_EXAMPLES = 3
_MOST_NAMED = 4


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
    groups: dict[str, list[str]] = field(default_factory=dict)
    unknown_values: dict[str, dict[str, int]] = field(default_factory=dict)
    not_drawn: dict[str, int] = field(default_factory=dict)
    """How many mapped things of each kind are not in the scene."""
    wide_assumptions: list[str] = field(default_factory=list)
    """Lines about something assumed that no tally counts."""

    def tally(self, what: str, assumed: bool, element: tuple[str, int] | None = None) -> None:
        self.tallies.setdefault(what, Tally()).add(assumed)
        if assumed and element is not None:
            self.assumed_of.setdefault(element, set()).add(what.split(": ")[1])

    def note(self, line: str) -> None:
        self.lines_left_out.append(line)

    def group(self, what: str, element: str) -> None:
        """One line for all elements something happened to."""
        self.groups.setdefault(what, []).append(element)

    def lost(self, kind: str, count: int = 1) -> None:
        """``count`` mapped things of ``kind`` are not in the scene."""
        if count:
            self.not_drawn[kind] = self.not_drawn.get(kind, 0) + count

    def assume(self, line: str) -> None:
        """A note of an assumption: it stays in the short report."""
        self.note(line)
        self.wide_assumptions.append(line)

    def unknown(self, key: str, value: str) -> None:
        """A stated value the builder does not know, and replaced."""
        counts = self.unknown_values.setdefault(key, {})
        counts[value[:40]] = counts.get(value[:40], 0) + 1

    def lines(self) -> tuple[str, ...]:
        found = [
            f"{t.assumed} of {t.total} {what}: {name} assumed"
            for (what, name), t in sorted(
                (tuple(k.split(": ")), v) for k, v in self.tallies.items()
            )
            if t.assumed
        ]
        found += [
            f"{len(e)} {what} (first: {', '.join(sorted(e)[:_EXAMPLES])})"
            for what, e in sorted(self.groups.items())
        ]
        for key, counts in sorted(self.unknown_values.items()):
            listed = ", ".join(f"{v!r} ({n})" for v, n in sorted(counts.items())[:10])
            found.append(f"{key} values not known, replaced by an assumed one: {listed}")
        return tuple(found + self.lines_left_out)

    def summary(self) -> tuple[str, ...]:
        """The report in a few lines: what was assumed, then how much is not drawn."""
        buildings: list[str] = []
        others: list[str] = []
        for key, tally in sorted(self.tallies.items()):
            what, name = key.split(": ")
            if not tally.assumed:
                continue
            count = f"({tally.assumed} of {tally.total})"
            if what == "buildings":
                buildings.append(f"{name} {count}")
            else:
                others.append(f"{what} {name} {count}")
        found = []
        if buildings:
            found.append(f"assumed for buildings: {_listed(buildings)}")
        if others:
            found.append(f"assumed elsewhere: {_listed(others)}")
        found += self.wide_assumptions
        if self.not_drawn:
            kinds = sorted(self.not_drawn.items(), key=lambda item: (-item[1], item[0]))
            named = _listed([f"{n} {kind}" for kind, n in kinds])
            found.append(f"not drawn: {sum(self.not_drawn.values())} mapped things ({named})")
        return tuple(found)

    def extend(self, lines: Iterable[str]) -> None:
        self.lines_left_out.extend(lines)


def _listed(items: list[str]) -> str:
    more = len(items) - _MOST_NAMED
    return ", ".join(items[:_MOST_NAMED]) + (f" and {more} more" if more > 0 else "")
