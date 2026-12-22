"""Instancing and ray packets of Embree 4, which `embreex` does not wrap.

The `embreex` wheels bundle the Embree 4 library (Apache-2.0) with its whole C API, but their
Python module builds triangle meshes and returns no instance id. This module calls the few
functions that are missing through :mod:`ctypes`. The library is taken only from the installed
`embreex` package's own folders, never by search path or environment, and before first use in a
process its version is checked and a self-test traces one known ray in every packet lane
(:func:`problem`). If either fails, nothing else here is called and the renderer writes every
copy out instead. Nothing new is installed or linked.

A :class:`Scene` holds triangle meshes and *instances* (another committed scene placed by a
3 by 4 matrix). Embree builds one tree over the geometries of a scene and, through an instance,
another tree of the instanced scene, so a mesh placed a thousand times is stored once.

Every buffer is allocated by Embree (``rtcSetNewGeometryBuffer``, which aligns and pads it) and
filled by copying, so Embree never reads memory that Python owns after the call that passes it.
Each build call is followed by a look at the device's error state, and so is each batch of rays
(Embree keeps the first error until it is read).

Rays go to Embree in packets of 16 (``rtcIntersect16``). NumPy fills all packets at once and
:func:`map` passes them on, so no Python code runs for a ray or a packet; the global
interpreter lock is released while Embree traces, and threads run side by side.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import itertools
import platform
import threading
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError

__all__ = ["INVALID", "Scene", "problem"]

Float32 = NDArray[np.float32]

INVALID = 0xFFFFFFFF
"""Embree's "no geometry" id."""

#: versions of Embree this binding has been tested with (major, minor); any patch
_TESTED = ((4, 4),)

# values of embree4/rtcore*.h
_VERSION_PROPERTY = 0
_NATIVE_RAY16_PROPERTY = 34
_TRIANGLE, _INSTANCE = 0, 121
_INDEX_BUFFER, _VERTEX_BUFFER = 0, 1
_UINT3, _FLOAT3, _FLOAT3X4_COLUMN_MAJOR = 0x5003, 0x9003, 0x9234
_ROBUST = 4
_ERRORS = {1: "unknown", 2: "invalid argument", 3: "invalid operation", 4: "out of memory"}
_ERRORS |= {5: "unsupported CPU", 6: "cancelled"}

_WIDTH = 16


class _Ray16(ctypes.Structure):
    """``RTCRay16``."""

    _fields_ = [
        (name, ctypes.c_float * _WIDTH if kind == "f" else ctypes.c_uint * _WIDTH)
        for name, kind in zip(
            (
                "org_x",
                "org_y",
                "org_z",
                "tnear",
                "dir_x",
                "dir_y",
                "dir_z",
                "time",
                "tfar",
                "mask",
                "id",
                "flags",
            ),
            "fffffffffuuu",
            strict=True,
        )
    ]


class _Hit16(ctypes.Structure):
    """``RTCHit16`` of Embree 4.4 with one level of instancing (``instPrimID`` is last and
    exists only in builds with instance arrays)."""

    _fields_ = [
        (name, ctypes.c_float * _WIDTH if kind == "f" else ctypes.c_uint * _WIDTH)
        for name, kind in zip(
            ("Ng_x", "Ng_y", "Ng_z", "u", "v", "primID", "geomID", "instID", "instPrimID"),
            "fffffuuuu",
            strict=True,
        )
    ]


class _RayHit16(ctypes.Structure):
    _fields_ = [("ray", _Ray16), ("hit", _Hit16)]


def _word(structure: type[ctypes.Structure], name: str) -> int:
    """The first 32-bit word of a field within its packet."""
    return int(getattr(structure, name).offset) // 4


assert ctypes.sizeof(_Ray16) == 12 * 4 * _WIDTH  # noqa: S101
assert ctypes.sizeof(_RayHit16) == 21 * 4 * _WIDTH  # noqa: S101
assert ctypes.sizeof(ctypes.c_uint) == 4  # noqa: S101
assert ctypes.sizeof(ctypes.c_float) == 4  # noqa: S101

_TFAR = _word(_Ray16, "tfar")
_HIT = ctypes.sizeof(_Ray16) // 4
_U, _V = (_HIT + _word(_Hit16, name) for name in ("u", "v"))
_PRIMITIVE, _GEOMETRY, _INSTANCE_ID = (
    _HIT + _word(_Hit16, name) for name in ("primID", "geomID", "instID")
)
#: words between packets: the structure and 64 spare bytes, so that a library with a larger
#: hit (more levels of instancing) writes into the spare, which the self-test sees. Packets for
#: ``rtcOccluded16`` have the room of a ray *and* a hit too: where Embree has no 16-wide kernel
#: (all here, see :func:`_open`), its ray-by-ray fallback reads the hit fields behind the ray
#: and writes them back.
#: In a packet of rays only, that rewrote 512 bytes of whatever followed the last packet, which
#: undoes another thread's write to those bytes made in between (Embree issue 648, fixed 4.5.0).
_SPARE = 16
_HIT_STRIDE = ctypes.sizeof(_RayHit16) // 4 + _SPARE
_GUARD = 0x5AFEC0DE
#: rays packed at once, to bound the memory of the packets (88 bytes a ray)
_CHUNK = 1 << 16

_POINTER, _NUMBER, _ENUM, _SIZE = ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_size_t
#: restype and argtypes of every function used
_SIGNATURES: dict[str, tuple[Any, list[Any]]] = {
    "rtcNewDevice": (_POINTER, [ctypes.c_char_p]),
    "rtcGetDeviceError": (_ENUM, [_POINTER]),
    "rtcGetDeviceProperty": (ctypes.c_ssize_t, [_POINTER, _ENUM]),
    "rtcNewScene": (_POINTER, [_POINTER]),
    "rtcSetSceneFlags": (None, [_POINTER, _ENUM]),
    "rtcCommitScene": (None, [_POINTER]),
    "rtcReleaseScene": (None, [_POINTER]),
    "rtcNewGeometry": (_POINTER, [_POINTER, _ENUM]),
    "rtcSetNewGeometryBuffer": (_POINTER, [_POINTER, _ENUM, _NUMBER, _ENUM, _SIZE, _SIZE]),
    "rtcSetGeometryInstancedScene": (None, [_POINTER, _POINTER]),
    "rtcSetGeometryTransform": (None, [_POINTER, _NUMBER, _ENUM, _POINTER]),
    "rtcCommitGeometry": (None, [_POINTER]),
    "rtcAttachGeometryByID": (None, [_POINTER, _POINTER, _NUMBER]),
    "rtcReleaseGeometry": (None, [_POINTER]),
    "rtcIntersect16": (None, [_POINTER, _POINTER, _POINTER, _POINTER]),
    "rtcOccluded16": (None, [_POINTER, _POINTER, _POINTER, _POINTER]),
}

_lock = threading.Lock()
_library: Any = None
_device: Any = None
_problem: list[str | None] = []  # empty until checked once


def _find_library() -> Path:
    """The Embree library of the installed `embreex` wheel: in the package's ``.dylibs``
    (macOS) or in the ``embreex.libs`` folder that its wheel puts beside it (Linux, Windows)."""
    spec = importlib.util.find_spec("embreex")
    if spec is None or spec.origin is None:
        raise RenderError("embreex is not installed")
    package = Path(spec.origin).parent
    for folder in (package / ".dylibs", package.parent / "embreex.libs", package):
        for path in sorted(folder.glob("*embree4*")):
            if path.suffix in (".dylib", ".dll") or ".so" in path.name:
                return path
    raise RenderError(f"the Embree library is not in the folders of {package}")


def _open() -> None:
    global _library, _device
    import embreex.rtcore_scene  # noqa: F401  (loads Embree and what it needs)

    library = ctypes.CDLL(str(_find_library()))
    for name, (result, arguments) in _SIGNATURES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    # Embree's 16-wide kernels (AVX-512) leave packet traversal for single rays according to
    # how many lanes are still active, so that a ray's last bits depend on its neighbours.
    # Without them every lane is traced alone, as on arm64 and on x86 with AVX2.
    x86 = platform.machine().lower() in ("x86_64", "amd64")
    device = library.rtcNewDevice(b"max_isa=avx2" if x86 else None)
    if not device:
        raise RenderError(f"Embree could not start (error {library.rtcGetDeviceError(None)})")
    number = int(library.rtcGetDeviceProperty(device, _VERSION_PROPERTY))
    version = (number // 10000, number // 100 % 100)
    if library.rtcGetDeviceError(device) or version not in _TESTED:
        tested = ", ".join(f"{a}.{b}" for a, b in _TESTED)
        raise RenderError(
            f"the bundled Embree is {version[0]}.{version[1]}; instancing was tested with "
            f"{tested}: install the embreex version in uv.lock"
        )
    if library.rtcGetDeviceProperty(device, _NATIVE_RAY16_PROPERTY):
        raise RenderError("Embree would trace packets of 16 together, not ray by ray")
    _library, _device = library, device


def _self_test() -> None:
    """One triangle, placed by an instance and written out, and a known ray in every lane."""
    triangle = np.array([(0.0, 0, 0), (1, 0, 0), (0, 1, 0)], np.float32)
    child = Scene(_checked=True)
    child.add_triangles(0, triangle, np.array([(0, 1, 2)]))
    child.commit()
    top = Scene(_checked=True)
    # x and y doubled, moved 10 along x: the instance's triangle spans (10..12, 0..2) at z 0
    top.add_instance(7, child, np.array([(2.0, 0, 0, 10), (0, 2, 0, 0), (0, 0, 1, 0)]))
    top.add_triangles(3, triangle + np.array((0, 0, -5), np.float32), np.array([(0, 1, 2)]))
    top.commit()
    lane = np.arange(_WIDTH)
    u, v = 0.02 + 0.03 * lane, 0.9 - 0.055 * lane
    kind = lane % 3  # through the instance, through the plain mesh, past both
    x = np.where(kind == 0, 10 + 2 * u, np.where(kind == 1, u, -3 - u))
    y = np.where(kind == 0, 2 * v, v)
    z = 1.0 + 0.25 * lane
    origin = np.stack([x, y, z], axis=1).astype(np.float32)
    direction = np.tile(np.array((0, 0, -1), np.float32), (_WIDTH, 1))
    # 17 rays: a full packet and one lane of the next
    origin = np.concatenate([origin, origin[:1]])
    direction = np.concatenate([direction, direction[:1]])
    found = top.intersect(origin, direction)
    hit, plain = kind < 2, kind == 1
    expected_t = np.where(plain, z + 5, z)
    t, bu, bv, primitive, geometry, instance = (part[:_WIDTH] for part in found)
    good = (
        np.array_equal(geometry, np.where(kind == 0, 0, np.where(plain, 3, INVALID)))
        and np.array_equal(instance, np.where(kind == 0, 7, INVALID))
        and np.all(primitive[hit] == 0)
        and np.allclose(t[hit], expected_t[hit], rtol=0, atol=1e-4)
        and np.allclose(bu[hit], u[hit], rtol=0, atol=1e-4)
        and np.allclose(bv[hit], v[hit], rtol=0, atol=1e-4)
        and all(part[_WIDTH] == part[0] for part in found)
        and np.array_equal(top.occluded(origin, direction), np.append(hit, hit[0]))
    )
    if not good:
        raise RenderError("Embree's answers to the self-test are wrong")


def problem() -> str | None:
    """Why instancing cannot be used here, or ``None``. Checked once in a process."""
    with _lock:
        if not _problem:
            try:
                _open()
                _self_test()
                _problem.append(None)
            except Exception as exc:  # any failure means: write every copy out
                _problem.append(f"{type(exc).__name__}: {exc}")
        return _problem[0]


def _check() -> None:
    error = _library.rtcGetDeviceError(_device)
    if error:
        raise RenderError(
            f"Embree failed: {_ERRORS.get(error, error)}; place fewer objects or use meshes "
            "with fewer triangles"
        )


def _aligned(shape: tuple[int, int]) -> NDArray[np.uint32]:
    """An uninitialised array of 32-bit words that starts on a 64-byte boundary."""
    raw = np.empty(shape[0] * shape[1] + 16, np.uint32)
    start = (-raw.ctypes.data % 64) // 4
    out = raw[start : start + shape[0] * shape[1]].reshape(shape)
    assert out.ctypes.data % 64 == 0  # noqa: S101
    return out


class Scene:
    """An Embree scene in robust mode. Add geometries, :meth:`commit`, then ask."""

    def __init__(self, _checked: bool = False) -> None:
        if not _checked:
            reason = problem()
            if reason is not None:
                raise RenderError(f"instancing is not available here: {reason}")
        #: instanced scenes, which must live as long as this one
        self._children: list[Scene] = []
        self._handle = _library.rtcNewScene(_device)
        _check()
        _library.rtcSetSceneFlags(self._handle, _ROBUST)
        _check()

    def __del__(self) -> None:
        # this scene first; the instanced ones follow when the list is dropped
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            _library.rtcReleaseScene(handle)

    @contextlib.contextmanager
    def _geometry(self, kind: int, geometry_id: int) -> Iterator[Any]:
        """A new geometry: attached when the block ends well, released in any case."""
        geometry = _library.rtcNewGeometry(_device, kind)
        _check()
        try:
            yield geometry
            _library.rtcCommitGeometry(geometry)
            _check()
            _library.rtcAttachGeometryByID(self._handle, geometry, geometry_id)
            _check()
        finally:
            _library.rtcReleaseGeometry(geometry)
            _check()

    def add_triangles(self, geometry_id: int, vertices: Float32, faces: NDArray[Any]) -> None:
        """A mesh, ``(nv, 3)`` positions and ``(nf, 3)`` indices; Embree keeps copies."""
        buffers = (
            (_VERTEX_BUFFER, _FLOAT3, np.ascontiguousarray(vertices, np.float32)),
            (_INDEX_BUFFER, _UINT3, np.ascontiguousarray(faces, np.uint32)),
        )
        for _, _, values in buffers:
            if values.ndim != 2 or values.shape[1] != 3:
                raise RenderError(f"a mesh needs (n, 3) arrays, got {values.shape}")
        if len(buffers[1][2]) and int(buffers[1][2].max()) >= len(buffers[0][2]):
            raise RenderError("a face names a vertex that the mesh does not have")
        with self._geometry(_TRIANGLE, geometry_id) as geometry:
            for kind, layout, values in buffers:
                memory = _library.rtcSetNewGeometryBuffer(
                    geometry, kind, 0, layout, 12, len(values)
                )
                _check()
                if not memory:
                    raise RenderError("Embree gave no memory for a mesh")
                ctypes.memmove(memory, values.ctypes.data, values.nbytes)

    def add_instance(self, geometry_id: int, child: Scene, matrix: NDArray[np.float64]) -> None:
        """``child``, committed, placed by the ``(3, 4)`` ``matrix`` (child to this scene)."""
        columns = np.ascontiguousarray(np.asarray(matrix, np.float32).reshape(3, 4).T)
        with self._geometry(_INSTANCE, geometry_id) as geometry:
            _library.rtcSetGeometryInstancedScene(geometry, child._handle)
            _check()
            _library.rtcSetGeometryTransform(
                geometry, 0, _FLOAT3X4_COLUMN_MAJOR, columns.ctypes.data
            )
            _check()
        if not self._children or self._children[-1] is not child:
            self._children.append(child)

    def commit(self) -> None:
        """Build the tree. Call once, after the last geometry."""
        _library.rtcCommitScene(self._handle)
        _check()

    def _trace(self, function: Any, packets: NDArray[np.uint32], count: int) -> None:
        """Pass every packet of ``packets`` (one a row) to ``function``; ``count`` rays."""
        valid = _aligned((len(packets), _WIDTH))
        valid[:] = np.where(np.arange(valid.size) < count, INVALID, 0).reshape(valid.shape)
        stride = packets.shape[1] * 4
        start = packets.ctypes.data
        deque(
            map(
                function,
                range(valid.ctypes.data, valid.ctypes.data + len(valid) * 64, 64),
                itertools.repeat(self._handle),
                range(start, start + len(packets) * stride, stride),
                itertools.repeat(None),
            ),
            maxlen=0,
        )
        _check()
        if not np.all(packets[:, -_SPARE:] == _GUARD):
            raise RenderError("Embree wrote past the end of a ray packet")

    def _packets(self, origin: Float32, direction: Float32) -> NDArray[np.uint32]:
        """Rays from 0 to infinity, 16 a row, with cleared hit fields."""
        rows = (len(origin) + _WIDTH - 1) // _WIDTH
        packets = _aligned((rows, _HIT_STRIDE))
        packets[:] = 0
        packets[:, -_SPARE:] = _GUARD
        values = packets.view(np.float32)
        spare = rows * _WIDTH - len(origin)
        for name, column in (("org_x", origin), ("dir_x", direction)):
            for axis in range(3):
                lanes = column[:, axis]
                if spare:
                    lanes = np.concatenate([lanes, np.zeros(spare, np.float32)])
                first = _word(_Ray16, name) + axis * _WIDTH
                values[:, first : first + _WIDTH] = lanes.reshape(rows, _WIDTH)
        values[:, _TFAR : _TFAR + _WIDTH] = np.inf
        mask = _word(_Ray16, "mask")
        packets[:, mask : mask + _WIDTH] = INVALID  # every geometry
        packets[:, _HIT:-_SPARE] = INVALID
        return packets

    def intersect(
        self, origin: Float32, direction: Float32
    ) -> tuple[Float32, Float32, Float32, NDArray[np.uint32], NDArray[np.uint32], Any]:
        """``(t, u, v, primitive, geometry, instance)`` of the nearest hit of each ray.

        ``geometry`` is :data:`INVALID` where nothing was hit; ``instance`` is the id of the
        instance the hit geometry was reached through, or :data:`INVALID`.
        """
        n = len(origin)
        floats = [np.empty(n, np.float32) for _ in range(3)]
        ids = [np.empty(n, np.uint32) for _ in range(3)]
        for start in range(0, n, _CHUNK):
            o, d = origin[start : start + _CHUNK], direction[start : start + _CHUNK]
            packets = self._packets(o, d)
            self._trace(_library.rtcIntersect16, packets, len(o))
            for out, source, fields in (
                (floats, packets.view(np.float32), (_TFAR, _U, _V)),
                (ids, packets, (_PRIMITIVE, _GEOMETRY, _INSTANCE_ID)),
            ):
                for column, field in zip(out, fields, strict=True):
                    lanes = source[:, field : field + _WIDTH]
                    column[start : start + len(o)] = lanes.reshape(-1)[: len(o)]
        return floats[0], floats[1], floats[2], ids[0], ids[1], ids[2]

    def occluded(self, origin: Float32, direction: Float32) -> NDArray[np.bool_]:
        """``(n,)``: does the ray hit anything?"""
        out = np.empty(len(origin), bool)
        for start in range(0, len(origin), _CHUNK):
            o, d = origin[start : start + _CHUNK], direction[start : start + _CHUNK]
            packets = self._packets(o, d)
            self._trace(_library.rtcOccluded16, packets, len(o))
            tfar = packets.view(np.float32)[:, _TFAR : _TFAR + _WIDTH].reshape(-1)[: len(o)]
            out[start : start + len(o)] = tfar < 0  # Embree sets -inf on a hit
        return out
