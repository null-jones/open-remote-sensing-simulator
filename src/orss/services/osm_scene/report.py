"""What the builder did, assumed and left out, in words and numbers."""

from collections.abc import Iterable
from dataclasses import dataclass, field

_EXAMPLES = 3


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

    def tally(self, what: str, assumed: bool, element: tuple[str, int] | None = None) -> None:
        self.tallies.setdefault(what, Tally()).add(assumed)
        if assumed and element is not None:
            self.assumed_of.setdefault(element, set()).add(what.split(": ")[1])

    def note(self, line: str) -> None:
        self.lines_left_out.append(line)

    def group(self, what: str, element: str) -> None:
        """One line for all elements something happened to."""
        self.groups.setdefault(what, []).append(element)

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

    def extend(self, lines: Iterable[str]) -> None:
        self.lines_left_out.extend(lines)
