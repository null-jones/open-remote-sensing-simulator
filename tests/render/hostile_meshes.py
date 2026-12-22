"""Hostile and damaged mesh files, run as a child process so that a crash is a test failure.



``python -m tests.render.hostile_meshes [number of fuzz cases]`` prints one line per problem
and exits 0 if every file was either read or refused with a RenderError.
"""

# ruff: noqa: T201 - its output is how it reports

import json
import sys

import numpy as np
from tests.render.test_meshio import OBJ, glb

from orss.errors import RenderError
from orss.render.meshio import load_mesh


def patched(where: str, index: int, key: str, value: object) -> bytes:
    """The quad GLB with ``document[where][index][key] = value``."""
    data = glb()
    length = int.from_bytes(data[12:16], "little")
    document = json.loads(data[20 : 20 + length])
    document[where][index][key] = value
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + length :]
    total = 20 + len(text) + len(rest)
    head = data[:8] + total.to_bytes(4, "little") + len(text).to_bytes(4, "little")
    return head + b"JSON" + text + rest


NUMBERS = [-1, -12, -4_000_000, -(2**26), -(2**63), 2**31, 2**62, 1.5, "4", None, True, [1]]
HOSTILE = [
    *[
        (where, index, key, value)
        for where, index, key in (
            ("accessors", 0, "byteOffset"),
            ("accessors", 0, "count"),
            ("accessors", 3, "byteOffset"),
            ("bufferViews", 0, "byteOffset"),
            ("bufferViews", 0, "byteLength"),
            ("bufferViews", 0, "byteStride"),
        )
        for value in NUMBERS
        if not (key == "byteStride" and value is None)  # absent and null mean tightly packed
    ],
    ("accessors", 0, "count", 300_000),
    ("bufferViews", 0, "byteStride", 0),
    ("bufferViews", 0, "byteStride", 3),
    ("bufferViews", 0, "byteStride", 8),  # smaller than the element
    ("bufferViews", 0, "byteStride", 256),
    ("accessors", 0, "bufferView", -1_000_000),
    # in Python a negative index counts from the end of the list
    ("accessors", 0, "bufferView", -1),
    ("bufferViews", 0, "buffer", -1),
    ("nodes", 0, "children", [-1]),
    ("nodes", 1, "mesh", -1),
    ("accessors", 0, "bufferView", 99),
]

PLY = (
    b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
    b"property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
    b"0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
)
MALFORMED = [
    ("a.ply", PLY[:-12]),  # truncated
    ("a.ply", PLY.replace(b"format ascii 1.0\n", b"")),
    ("a.ply", PLY.replace(b"element vertex 3", b"element vertex -3")),
    ("a.ply", PLY.replace(b"3 0 1 2", b"3 0 1 -2")),
    ("a.gltf", b"[1, 2]"),
    ("a.gltf", b"3"),
    ("a.gltf", b"[" * 100_000 + b"]" * 100_000),
    ("a.gltf", b'{"nodes": 5}'),
]


def fuzzed(count: int, seed: int = 0):
    """Damaged copies of the three formats: bytes changed, removed, repeated, truncated."""
    rng = np.random.default_rng(seed)
    originals = [("a.obj", OBJ), ("a.ply", PLY), ("a.glb", glb())]
    for case in range(count):
        name, data = originals[case % len(originals)]
        changed = bytearray(data)
        for _ in range(int(rng.integers(1, 6))):
            at = int(rng.integers(len(changed)))
            kind = int(rng.integers(5))
            if kind == 0:
                changed[at] = int(rng.integers(256))
            elif kind == 1:
                del changed[at : at + int(rng.integers(1, 40))]
            elif kind == 2:
                changed[at:at] = changed[at : at + int(rng.integers(1, 40))]
            elif kind == 3:
                changed[at : at + 1] = str(rng.choice([-1, -(2**40), 2**62, 7])).encode()
            else:
                del changed[at + 1 :]
            if not changed:
                changed = bytearray(b"x")
        yield name, bytes(changed)


def main(fuzz_cases: int) -> int:
    problems = 0

    def read(name: str, data: bytes, label: str, must_fail: bool) -> None:
        nonlocal problems
        try:
            load_mesh(data, name)
        except RenderError:
            return
        except BaseException as exc:
            problems += 1
            print(f"{label}: raised {type(exc).__name__}: {exc}"[:300])
            return
        if must_fail:
            problems += 1
            print(f"{label}: was accepted")

    for case in HOSTILE:
        print(f"case {case}", file=sys.stderr, flush=True)  # the last one named if it crashes
        read("a.glb", patched(*case), str(case), must_fail=True)
    for name, data in MALFORMED:
        read(name, data, f"{name} {data[:60]!r}", must_fail=True)
    for number, (name, data) in enumerate(fuzzed(fuzz_cases)):
        print(f"fuzz {number}", file=sys.stderr, flush=True)
        read(name, data, f"fuzz {number} {name}", must_fail=False)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 300))
