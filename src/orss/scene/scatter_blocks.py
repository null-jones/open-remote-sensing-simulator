"""Random placement for entries with ``on`` or ``not_on``, looking at the ground for many places
at once.

Each copy's choice, heading and scale, and each of its places, come from streams of their own,
so that results do not depend on how many are looked at together. Places are looked at before
their turn comes. That is charged like any other looking, comparisons and ground both, so the
budgets of :mod:`orss.scene.scatter` bound the work really done.
"""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orss.scene import scatter
from orss.scene.scatter_ground import BudgetSpentError

if TYPE_CHECKING:
    from orss.scene.scatter import _Job, _Placed, _Placer
    from orss.scene.scatter_ground import GroundRule
    from orss.scene.spec.models import ScatterChoice, SceneObject

type _Place = tuple[float, float, bool] | None
"""A place drawn for a copy: ``x``, ``y`` and whether the ground allows the copy there (not
looked at where its spacing already rules it out), or ``None`` outside a polygon region."""
_VIABLE = 2
"""Places found for each copy of a block before any copy of the block is placed."""
_ROUNDS = 32
"""Most places drawn for each copy of a block at once, and for one copy afterwards."""


class _Proposals:
    """The places drawn for the copies of one entry, looked at on the ground many at once.

    Place ``r`` of copy ``k`` is made from numbers ``2k`` and ``2k + 1`` of part ``r`` of one
    stream, so it does not depend on which other places are drawn or looked at, or when. A
    place that keeps no distance from the copies placed so far never will, so it is not looked
    at: speculation changes neither results nor what is charged.
    """

    def __init__(self, job: "_Job", ground: "GroundRule", placer: "_Placer", thin: bool) -> None:
        self.job, self.ground, self.placer, self.thin = job, ground, placer, thin
        key = [job.entry.seed, *job.name.encode("ascii"), 256]
        self.attributes = np.random.default_rng(np.random.SeedSequence([*key, 0]))
        self.bits = np.random.PCG64(np.random.SeedSequence([*key, 1]))
        self.origin = self.bits.state
        self.rng = np.random.Generator(self.bits)
        self.allowed = False  # any place looked at was

    def uniform(self, round_: int, first: int, count: int) -> NDArray[np.float64]:
        self.bits.state = self.origin
        self.bits.advance((round_ << 40) + 2 * first)
        return self.rng.random((count, 2))

    def block(self, start: int, size: int) -> None:
        """Draw the attributes of copies ``start`` to ``start + size`` and their first places."""
        entry = self.job.entry
        weights = [c.weight for c in entry.choices]
        headings = entry.rotation_deg or (0.0, 360.0)
        self.start = start
        self.drawn: list[tuple[ScatterChoice, float, float]] = []
        for u in self.attributes.random((size, 3)).tolist():
            choice = scatter._choose(entry.choices, weights, u[0])
            self.drawn.append(
                (choice, scatter._between(headings, u[1]), scatter._between(entry.scale, u[2]))
            )
        self.feet = np.array([self.job.foot(c.geometry, h, s) for c, h, s in self.drawn])
        self.clearances = [self.job.clearance(c, s) for c, _, s in self.drawn]
        self.places: list[list[_Place]] = [[] for _ in range(size)]
        self.seen = [False] * size  # a place inside the region has been drawn
        self.gone = [False] * size  # thinned away: its first place is off the ground
        viable = [0] * size
        need = list(range(size))
        for round_ in range(_ROUNDS):
            if not need or (round_ and len(need) <= 16):
                break
            points, inside = self.job.area.points(self.uniform(round_, start, size))
            found = self.look([(k, points[k], bool(inside[k])) for k in need])
            for k, ok in zip(need, found, strict=True):
                viable[k] += ok
            need = [k for k in need if viable[k] < _VIABLE and not self.gone[k]]

    def more(self, k: int) -> None:
        """Draw further places for one copy of the block."""
        done = len(self.places[k])
        # more at a time the longer a copy has looked
        rounds = range(done, done + min(max(done, _ROUNDS), 16 * _ROUNDS))
        drawn = np.concatenate([self.uniform(round_, self.start + k, 1) for round_ in rounds])
        points, inside = self.job.area.points(drawn)
        self.look([(k, p, i) for p, i in zip(points, inside.tolist(), strict=True)])

    def look(self, rows: list[tuple[int, NDArray[np.float64], bool]]) -> list[bool]:
        """Add a place to the copy of each row, and return which of them would do now."""
        looked: list[tuple[int, int, int, float, float, bool]] = []
        firsts: list[bool] = []
        for row, (k, point, inside) in enumerate(rows):
            if not inside:
                self.places[k].append(None)
                continue
            x, y = float(point[0]), float(point[1])
            # a thinned copy's first place decides by its ground, wherever the others are
            first, self.seen[k] = self.thin and not self.seen[k], True
            free = self.free(x, y, self.clearances[k])
            if free or first:
                looked.append((row, k, len(self.places[k]), x, y, free))
                firsts.append(first)
            self.places[k].append((x, y, False))
        would = [False] * len(rows)
        if looked:
            feet = self.feet[[one[1] for one in looked]].copy()
            feet[:, :2] += np.array([one[3:5] for one in looked])
            ok = self.ground.allows(feet, self.placer)
            for (row, k, at, x, y, free), allowed, first in zip(
                looked, ok.tolist(), firsts, strict=True
            ):
                self.gone[k] |= first and not allowed
                self.allowed |= allowed
                self.places[k][at] = (x, y, allowed)
                would[row] = free and allowed
        return would

    def free(self, x: float, y: float, clearance: float) -> bool:
        """Spacing and objects, as the look ahead asks."""
        if self.placer.checks <= 0:
            raise BudgetSpentError
        return self.placer.apart(x, y, self.job.spacing) and self.placer.outside(x, y, clearance)


def random_on_ground(
    job: "_Job",
    ground: "GroundRule",
    placer: "_Placer",
    count: int,
    attempts: int,
    room: int,
) -> "_Placed":
    """:func:`orss.scene.scatter._random` for an entry with ``on`` or ``not_on``."""
    thin = job.entry.density_per_ha is not None
    proposals = _Proposals(job, ground, placer, thin)
    copies: list[SceneObject] = []
    dropped = 0

    def done() -> "_Placed":
        return scatter._Placed(copies, dropped, attempts, proposals.allowed)

    for start in range(0, count, scatter.GROUND_BLOCK):
        if attempts <= 0 or placer.spent():
            break
        size = min(scatter.GROUND_BLOCK, count - start)
        try:
            proposals.block(start, size)
        except BudgetSpentError:
            break
        for k, (choice, heading, scale) in enumerate(proposals.drawn):
            places, clearance = proposals.places[k], proposals.clearances[k]
            # When thinning, the first place in the region decides by its ground alone whether
            # the copy exists; spacing and obstacles only move it about the allowed ground.
            first, drop, point, tried = thin, False, None, 0
            while point is None and not drop:
                if attempts <= 0 or placer.spent():
                    return done()
                if tried == len(places):
                    try:
                        proposals.more(k)
                    except BudgetSpentError:
                        return done()
                attempts -= 1
                place = places[tried]
                tried += 1
                if place is None:
                    continue
                x, y, allowed = place
                decides, first = first, False
                if decides:
                    drop = not allowed
                    if drop:
                        continue
                if placer.apart(x, y, job.spacing) and placer.outside(x, y, clearance) and allowed:
                    point = (x, y)
            if drop:
                dropped += 1
                continue
            assert point is not None  # noqa: S101 - the loop ends with a place or a drop
            placer.add(*point, job.spacing)
            copy = scatter._copy(choice, *point, heading, scale, 1)
            copies.append(scatter._numbered(job, choice, len(copies) + 1, copy))
            if len(copies) > room:
                return done()
    return done()
