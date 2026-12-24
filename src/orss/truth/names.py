"""The names behind the instance ids of a run product, without a name for every scattered copy.

A product records, in ``extra["labels"]``:

* ``instance_mask``: ``{id: name}`` of the objects listed in the scene (and 0, the ground), and of
  the copies of table entries that the image shows (their row ids are free text, so they make no
  ranges; a copy no pixel shows has no id in any layer). A scene without scatter lists all objects
  and has nothing else.
* ``instance_ranges``: ``[[entry, first id, first number, count], ...]`` for copies placed by a
  rule: ids ``first id + k`` are ``<entry>-<first number + k>``, four digits at least.

Products written before have only ``instance_mask``, with every name.
"""

from collections.abc import Collection, Mapping
from typing import Any

__all__ = ["compact_instance_labels", "instance_id_of", "instance_name"]


def _copy_number(name: str, entry: str) -> int | None:
    digits = name[len(entry) + 1 :]
    if not (name.startswith(f"{entry}-") and digits.isascii() and digits.isdigit()):
        return None
    number = int(digits)
    return number if f"{number:04d}" == digits else None


def compact_instance_labels(
    names: Mapping[int, str],
    listed: Collection[int],
    rules: Collection[str],
    tables: Collection[str],
    seen: Collection[int],
) -> dict[str, Any]:
    """The labels of a scene with scatter entries.

    Args:
        names: every instance id of the run and its name.
        listed: the ids of objects the scene lists itself (and 0): kept by name.
        rules: ids of the scatter entries that place by a rule.
        tables: ids of the entries that place from a table.
        seen: ids the image shows; table copies among them are listed by name.

    A copy whose name fits neither kind of entry is listed by name.
    """
    explicit: dict[int, str] = {}
    ranges: list[list[Any]] = []
    for number, name in sorted(names.items()):
        if number in listed:
            explicit[number] = name
            continue
        entry = name.rpartition("-")[0]
        if entry in rules and (copy := _copy_number(name, entry)) is not None:
            last = ranges[-1] if ranges else None
            follows = last and (last[0], last[1] + last[3], last[2] + last[3])
            if last and follows == (entry, number, copy):
                last[3] += 1
            else:
                ranges.append([entry, number, copy, 1])
        elif number in seen or not any(name.startswith(f"{t}-") for t in tables):
            explicit[number] = name
    out: dict[str, Any] = {"instance_mask": {str(i): n for i, n in sorted(explicit.items())}}
    if ranges:
        out["instance_ranges"] = ranges
    return out


def _ranges(labels: Mapping[str, Any]) -> list[tuple[str, int, int, int]]:
    """The well-formed rows of ``instance_ranges``; a product may come from anywhere."""
    found = []
    rows = labels.get("instance_ranges")
    for row in rows if isinstance(rows, list | tuple) else ():
        if (
            isinstance(row, list | tuple)
            and len(row) == 4
            and isinstance(row[0], str)
            and all(type(v) is int for v in row[1:])
        ):
            found.append((row[0], row[1], row[2], row[3]))
    return found


def instance_name(labels: Mapping[str, Any], instance_id: int) -> str | None:
    """The name of ``instance_id``, from the labels of a product (old or new); None if the
    product names no such instance."""
    listed = labels.get("instance_mask")
    if isinstance(listed, Mapping) and isinstance(name := listed.get(str(instance_id)), str):
        return name
    for entry, first, number, count in _ranges(labels):
        if first <= instance_id < first + count:
            return f"{entry}-{number + instance_id - first:04d}"
    return None


def instance_id_of(labels: Mapping[str, Any], name: str) -> int | None:
    """The instance id of the object called ``name``; None if the product has no such name."""
    listed = labels.get("instance_mask")
    if isinstance(listed, Mapping):
        for key, found in listed.items():
            if found == name:
                return int(key)
    for entry, first, number, count in _ranges(labels):
        copy = _copy_number(name, entry)
        if copy is not None and number <= copy < number + count:
            return first + copy - number
    return None
