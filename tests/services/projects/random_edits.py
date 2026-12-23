"""Made-up scene texts with comments in odd places, and patches of them, from a seed."""

from typing import Any

import numpy as np

SEED = 20261223
_COMMENTS = ("# note", "#", "# a: b", "# - item", "# 'quoted", "#\u00e9 \u4e2d")
_CLASSES = ("vehicle", "building", "tree_oak", "a-b_c", "yes", "no", "null", "on")


def _pick(rng: np.random.Generator, values: tuple[str, ...]) -> str:
    return values[int(rng.integers(len(values)))]


def _number(rng: np.random.Generator) -> str:
    return _pick(rng, ("1", "1.0", "2.5", "0.125", "1e1", "+3", "12.000"))


def _entry(rng: np.random.Generator, name: str, number: int) -> list[str]:
    box = f"[{_number(rng)}, {_number(rng)}, {_number(rng)}]"
    lines = [f"  {name}:"]
    if rng.random() < 0.5:
        lines += [f"    geometry: {{type: box, size_m: {box}}}"]
    elif rng.random() < 0.5:
        lines += ["    geometry:", "      type: box", f"      size_m: {box}"]
    else:
        lines += ["    geometry:", "      size_m:"]
        lines += [f"      - {_number(rng)}" for _ in range(3)]
        lines += ["      type: box"]
    if rng.random() < 0.7:
        lines += ["    transform:", f"      translation_m: [{number * 30}, {_number(rng)}, 1]"]
        if rng.random() < 0.3:
            lines += [f"      rotation_deg: [0, 0, {_number(rng)}]"]
    lines += [f"    material: {_pick(rng, ('m0', 'm1', 'm2'))}"]
    chosen = _pick(rng, _CLASSES)
    quoted = repr(chosen)
    plain = quoted if chosen == "null" else chosen
    lines += [f"    semantic_class: {_pick(rng, (plain, plain, quoted))}"]
    lines += [f"    instance_id: {number}"]
    return lines


def _commented(rng: np.random.Generator, lines: list[str]) -> list[str]:
    result: list[str] = []
    for line in lines:
        indent = len(line) - len(line.lstrip(" "))
        if rng.random() < 0.08:
            at = max(0, indent + int(rng.integers(-4, 5)))
            result.append(" " * at + _pick(rng, _COMMENTS))
        if rng.random() < 0.05:
            result.append("")
        if rng.random() < 0.06:
            line += " " * int(rng.integers(1, 4)) + _pick(rng, _COMMENTS)
        result.append(line)
    return result


def scene_text(rng: np.random.Generator) -> str:
    """A valid scene of a few objects."""
    lines = [
        "kind: scene",
        "schema_version: 0",
        "metadata: {name: made up}",
        "sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 160}",
        "ground: {material: m0}",
        "materials:",
        "  m0: {reflectance: 0.1}",
        "  m1:",
        "    reflectance: 0.4",
        "  m2: {reflectance: 0.7}",
        "objects:",
    ]
    for number in range(1, int(rng.integers(2, 6))):
        lines += _entry(rng, f"o{number}", number)
    return "\n".join(_commented(rng, lines)) + "\n"


def _operation(rng: np.random.Generator, name: str, entry: dict[str, Any]) -> dict[str, Any]:
    at = f"/objects/{name}"
    values = [float(np.round(v, 3)) for v in rng.uniform(0.5, 9, 3)]
    choices: list[dict[str, Any]] = [
        {"op": "replace", "path": f"{at}/material", "value": _pick(rng, ("m0", "m1", "m2"))},
        {"op": "replace", "path": f"{at}/material", "value": "no_such_material"},
        {"op": "replace", "path": f"{at}/geometry/size_m", "value": values},
        {"op": "replace", "path": f"{at}/geometry/size_m/1", "value": values[0]},
        {"op": "replace", "path": f"{at}/geometry/size_m/0", "value": -1},
        {"op": "replace", "path": f"{at}/transform/translation_m", "value": [values[0], 0, 1]},
        {"op": "add", "path": f"{at}/transform/rotation_deg", "value": [0, 0, values[1]]},
        {"op": "replace", "path": f"{at}/semantic_class", "value": _pick(rng, _CLASSES)},
        {"op": "add", "path": f"{at}/semantic_class", "value": _pick(rng, _CLASSES)},
        {"op": "remove", "path": f"{at}/semantic_class"},
        {"op": "replace", "path": f"{at}/instance_id", "value": int(rng.integers(1, 9))},
        {"op": "replace", "path": f"{at}/geometry", "value": {"type": "box", "size_m": values}},
        {"op": "test", "path": f"{at}/material", "value": entry["material"]},
    ]
    return choices[int(rng.integers(len(choices)))]


def patch(rng: np.random.Generator, filled: dict[str, Any]) -> list[dict[str, Any]]:
    """A JSON Patch of one object (now and then of a material, or of two objects)."""
    if rng.random() < 0.08:
        value = float(np.round(rng.uniform(0, 1), 3))
        return [{"op": "replace", "path": "/materials/m2/reflectance", "value": value}]
    names = list(filled["objects"])
    name = names[int(rng.integers(len(names)))]
    count = 1 if rng.random() < 0.7 else int(rng.integers(2, 4))
    return [_operation(rng, name, filled["objects"][name]) for _ in range(count)]
