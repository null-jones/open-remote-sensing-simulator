"""The copies of a scene's scatter entries as arrays (WP-2.11f).

Placement (:mod:`orss.scene.scatter`) gives one :class:`EntryCopies` per scatter entry: what
differs between copies, as arrays; what they share, from the entry's choices. An
:class:`Expansion` is the scene as written with those arrays. The checks of a scene work on it
without an object per copy.

Consumers that still want ordinary objects ask for :meth:`Expansion.spec`, the one adapter:
the scene with every entry replaced by its objects, exactly as
:func:`~orss.scene.scatter.expand_scatter` returns it.

Copies are named ``<entry>-0001``, ... (``<entry>-<row id>`` from a table) and numbered with
instance ids that follow one another within an entry. Objects are in the order of their names.
"""

import array
import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from orss.scene.spec.models import (
    Box,
    Cylinder,
    FlatGround,
    GeodeticOrigin,
    Geometry,
    Mesh,
    ScatterChoice,
    SceneObject,
    SceneSpec,
    Sphere,
    TerrainGround,
    Transform,
)
from orss.scene.spec.surfaces import Dirt

if TYPE_CHECKING:  # numpy is imported when something is placed: the document checks stay light
    import numpy as np
    from numpy.typing import NDArray

__all__ = ["CopyList", "EntryCopies", "Expansion", "Pose", "Posed", "copy_object"]


def _rest_height_m(geometry: Geometry) -> float:
    if isinstance(geometry, Box):
        return geometry.size_m[2] / 2
    if isinstance(geometry, Cylinder):
        return geometry.height_m / 2
    if isinstance(geometry, Sphere):
        return geometry.radius_m
    return 0.0


def _height_m(choice: ScatterChoice, scale: float) -> float:
    z = choice.z_m if choice.z_m is not None else _rest_height_m(choice.geometry) * scale
    return round(z, 6)


def copy_object(
    choice: ScatterChoice, x: float, y: float, heading: float, scale: float, instance_id: int
) -> SceneObject:
    """One copy of ``choice`` as an ordinary object, without its own material and dirt."""
    return SceneObject(
        geometry=choice.geometry,
        transform=Transform(
            translation_m=(x, y, _height_m(choice, scale)),
            rotation_deg=(0.0, 0.0, heading),
            scale=(scale, scale, scale),
        ),
        # With 'materials' each copy's own is drawn and set afterwards.
        material=choice.materials[0].material if choice.materials else choice.material,
        slots=choice.slots,
        detail=choice.detail,
        semantic_class=choice.semantic_class,
        instance_id=instance_id,
        seat=choice.seat,
        floating=choice.floating,
    )


def _unit(*parts: object) -> float:
    """A number in [0, 1) from a hash of ``parts``; it does not use the placement's generator."""
    text = "\x00".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:6], "little") / 2**48


class CopyList:
    """The copies of one entry as they are placed. Each gets its own material and dirt, drawn
    from the scene seed, the entry's seed and the copy's name, so that no other copy affects
    them."""

    def __init__(
        self,
        entry: str,
        choices: tuple[ScatterChoice, ...],
        scene_seed: int,
        entry_seed: int,
        *,
        from_table: bool = False,
    ) -> None:
        self.entry, self.choices = entry, choices
        self.scene_seed, self.entry_seed = scene_seed, entry_seed
        self.row_ids: list[str] | None = [] if from_table else None
        self.choice = array.array("i")
        self.material = array.array("i")
        self.x_m, self.y_m, self.z_m = array.array("d"), array.array("d"), array.array("d")
        self.heading_deg, self.scale = array.array("d"), array.array("d")
        self.dirt = array.array("d")

    def __len__(self) -> int:
        return len(self.choice)

    def add(
        self,
        choice: int,
        x: float,
        y: float,
        heading_deg: float,
        scale: float,
        row_id: str | None = None,
    ) -> None:
        """Add a copy of ``choices[choice]``; a copy of a table brings its row id."""
        chosen = self.choices[choice]
        material, dirt = -1, math.nan
        if chosen.materials is not None or chosen.dirt is not None:
            name = f"{self.entry}-{len(self) + 1:04d}" if row_id is None else None
            key = (self.scene_seed, self.entry_seed, name or f"{self.entry}-{row_id}")
            if chosen.materials is not None:
                target = _unit(*key, "material") * sum(m.weight for m in chosen.materials)
                for material, entry in enumerate(chosen.materials):  # noqa: B007
                    target -= entry.weight
                    if target < 0:
                        break
            if chosen.dirt is not None:
                low, high = chosen.dirt.amount
                dirt = low + (high - low) * _unit(*key, "dirt")
        if self.row_ids is not None:
            assert row_id is not None  # noqa: S101 - a table's copies have row ids
            self.row_ids.append(row_id)
        self.choice.append(choice)
        self.material.append(material)
        self.dirt.append(dirt)
        self.x_m.append(x)
        self.y_m.append(y)
        self.z_m.append(_height_m(chosen, scale))
        self.heading_deg.append(heading_deg)
        self.scale.append(scale)

    def arrays(self, first_instance_id: int) -> "EntryCopies":
        import numpy as np

        def whole(values: "array.array[int]") -> "NDArray[np.int32]":
            return np.array(values, dtype=np.int32)

        def real(values: "array.array[float]") -> "NDArray[np.float64]":
            return np.array(values, dtype=np.float64)

        return EntryCopies(
            self.entry,
            self.choices,
            whole(self.choice),
            real(self.x_m),
            real(self.y_m),
            real(self.z_m),
            real(self.heading_deg),
            real(self.scale),
            whole(self.material),
            real(self.dirt),
            None if self.row_ids is None else tuple(self.row_ids),
            first_instance_id,
        )


@dataclass(frozen=True, eq=False)
class EntryCopies:
    """The ``n`` copies of one scatter entry, in the order they are numbered. All arrays are
    ``(n,)``; positions are scene metres (z above the ground), the turn is about the vertical."""

    entry: str
    choices: tuple[ScatterChoice, ...]
    choice: "NDArray[np.int32]"
    """Index into ``choices``: the model, class, seat and size of each copy."""
    x_m: "NDArray[np.float64]"
    y_m: "NDArray[np.float64]"
    z_m: "NDArray[np.float64]"
    heading_deg: "NDArray[np.float64]"
    scale: "NDArray[np.float64]"
    material: "NDArray[np.int32]"
    """Index into the choice's ``materials``; -1 where the choice has one material."""
    dirt_amount: "NDArray[np.float64]"
    """NaN where the choice has no dirt."""
    row_ids: tuple[str, ...] | None
    """The row ids of a table's copies; ``None`` for a rule, whose copies are numbered."""
    first_instance_id: int
    """Copy ``k`` has instance id ``first_instance_id + k``."""

    def __len__(self) -> int:
        return len(self.choice)

    def name(self, k: int) -> str:
        if self.row_ids is not None:
            return f"{self.entry}-{self.row_ids[k]}"
        return f"{self.entry}-{k + 1:04d}"

    def names(self) -> list[str]:
        return [self.name(k) for k in range(len(self))]

    def object(self, k: int) -> SceneObject:
        """Copy ``k`` as an ordinary object."""
        choice = self.choices[self.choice[k]]
        copy = copy_object(
            choice,
            float(self.x_m[k]),
            float(self.y_m[k]),
            float(self.heading_deg[k]),
            float(self.scale[k]),
            self.first_instance_id + k,
        )
        update: dict[str, object] = {}
        if choice.materials is not None:
            update["material"] = choice.materials[self.material[k]].material
        if choice.dirt is not None:
            update["dirt"] = Dirt.model_validate(
                {
                    **choice.dirt.model_dump(by_alias=True, exclude={"amount"}, exclude_none=True),
                    "amount": float(self.dirt_amount[k]),
                }
            )
        return copy.model_copy(update=update) if update else copy

    def pose(self, k: int) -> "Posed":
        """Where copy ``k`` is and what it is shaped like: an object without its surface, far
        cheaper to make than :meth:`object`."""
        choice = self.choices[self.choice[k]]
        scale = float(self.scale[k])
        return Posed(
            choice.geometry,
            Pose(
                (float(self.x_m[k]), float(self.y_m[k]), float(self.z_m[k])),
                (0.0, 0.0, float(self.heading_deg[k])),
                (scale, scale, scale),
            ),
            choice.semantic_class,
            choice.seat,
        )


class Pose(NamedTuple):
    """As :class:`~orss.scene.spec.models.Transform`."""

    translation_m: tuple[float, float, float]
    rotation_deg: tuple[float, float, float]
    scale: tuple[float, float, float]


class Posed(NamedTuple):
    """What the checks of places and shapes read of a copy, named as on
    :class:`~orss.scene.spec.models.SceneObject`. A copy is in no group and level with
    nothing."""

    geometry: Geometry
    transform: Pose
    semantic_class: str
    seat: str | None
    group: None = None
    level_with: None = None


class _Objects(Mapping[str, "SceneObject | Posed"]):
    """``{name: object}`` of an expansion in order, the copies made when asked for."""

    def __init__(self, expansion: "Expansion") -> None:
        self._expansion = expansion

    def __len__(self) -> int:
        return len(self._expansion)

    def __iter__(self) -> Iterator[str]:
        return iter(self._expansion.names)

    def __getitem__(self, name: str) -> "SceneObject | Posed":
        return self._expansion.posed(self._expansion.index_of[name])


class Expansion:
    """A scene with the copies of its scatter entries.

    An object is referred to by its *index*: first those of ``written.objects`` in their
    order, then the copies entry by entry. :attr:`order` puts the indices in the order of
    :attr:`names`.
    """

    def __init__(
        self, written: SceneSpec, entries: Sequence[EntryCopies] = (), *, sort: bool = False
    ) -> None:
        self.written = written
        self.entries = tuple(entries)
        self._sort = sort

    @classmethod
    def of(cls, scene: SceneSpec) -> "Expansion":
        """A scene that is expanded already (or has nothing to expand), as it stands."""
        return cls(scene)

    def __len__(self) -> int:
        return len(self.written.objects) + sum(map(len, self.entries))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Expansion):
            return NotImplemented
        return self.spec() == other.spec()

    __hash__ = None  # type: ignore[assignment]

    @cached_property
    def index_names(self) -> list[str]:
        """The name of every index."""
        names = list(self.written.objects)
        for entry in self.entries:
            names += entry.names()
        return names

    @cached_property
    def order(self) -> list[int]:
        """The indices in the order of the objects."""
        if not self._sort:
            return list(range(len(self)))
        return sorted(range(len(self)), key=self.index_names.__getitem__)

    @cached_property
    def names(self) -> tuple[str, ...]:
        """The name of every object, in order."""
        return tuple(map(self.index_names.__getitem__, self.order))

    @cached_property
    def index_of(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.index_names)}

    @cached_property
    def _explicit(self) -> list[SceneObject]:
        return list(self.written.objects.values())

    def _copy_at(self, index: int) -> tuple[EntryCopies, int]:
        k = index - len(self.written.objects)
        for entry in self.entries:
            if k < len(entry):
                return entry, k
            k -= len(entry)
        raise IndexError(index)

    def posed(self, index: int) -> "SceneObject | Posed":
        """An explicit object, or what the checks read of a copy (:meth:`EntryCopies.pose`)."""
        if index < len(self._explicit):
            return self._explicit[index]
        entry, k = self._copy_at(index)
        return entry.pose(k)

    @property
    def objects(self) -> Mapping[str, "SceneObject | Posed"]:
        return _Objects(self)

    @property
    def ground(self) -> FlatGround | TerrainGround:
        return self.written.ground

    @property
    def origin(self) -> GeodeticOrigin | None:
        return self.written.origin

    @property
    def materials(self) -> Mapping[str, object]:
        return self.written.materials

    @property
    def seed(self) -> int:
        return self.written.seed

    def used_choices(self) -> Iterator[tuple[str, ScatterChoice]]:
        """``(name of its first copy, choice)`` for each choice that some copy is of."""
        import numpy as np

        for entry in self.entries:
            values, first = np.unique(entry.choice, return_index=True)
            for value, k in zip(values.tolist(), first.tolist(), strict=True):
                yield entry.name(k), entry.choices[value]

    def mesh_uses(self) -> list[tuple[str, str]]:
        """``(object name, mesh path)`` in the order of the objects, leaving out copies that
        repeat the model of an earlier copy of their choice."""
        found = [
            (name, o.geometry.path)
            for name, o in self.written.objects.items()
            if isinstance(o.geometry, Mesh)
        ]
        if not self._sort:
            return found
        import numpy as np

        for entry in self.entries:
            for value in np.unique(entry.choice).tolist():
                geometry = entry.choices[value].geometry
                if isinstance(geometry, Mesh):
                    first = min(map(entry.name, np.flatnonzero(entry.choice == value).tolist()))
                    found.append((first, geometry.path))
        return sorted(found)

    def spec(self) -> SceneSpec:
        """The adapter: the scene with every scatter entry replaced by its objects. Made on
        first use and kept."""
        return self._spec

    @cached_property
    def _spec(self) -> SceneSpec:
        if not self._sort:
            return self.written
        made: list[SceneObject] = list(self.written.objects.values())
        for entry in self.entries:
            made += [entry.object(k) for k in range(len(entry))]
        objects = {self.index_names[i]: made[i] for i in self.order}
        # Every part is already validated; building without validation keeps expansion cheap.
        return self.written.model_copy(update={"objects": objects, "scatter": {}})
