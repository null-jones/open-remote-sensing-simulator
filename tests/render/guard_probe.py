"""Run by ``test_instancing.py`` in a process of its own: every array that the Embree binding
hands to Embree ends where an unreadable page begins, so that a read or write past it ends the
process."""

from __future__ import annotations

import ctypes
import mmap
import sys

import numpy as np
from numpy.typing import NDArray

from orss.render import embree_c

_libc = ctypes.CDLL(None, use_errno=True)
_kept: list[mmap.mmap] = []


def guarded(shape: tuple[int, int]) -> NDArray[np.uint32]:
    """Like ``embree_c._aligned``, with the page after the array unreadable."""
    size = shape[0] * shape[1] * 4
    pages = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
    memory = mmap.mmap(-1, pages + mmap.PAGESIZE)
    _kept.append(memory)
    base = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    if _libc.mprotect(ctypes.c_void_p(base + pages), mmap.PAGESIZE, 0) != 0:  # 0: PROT_NONE
        sys.exit(f"mprotect failed: {ctypes.get_errno()}")
    address = base + pages - size
    assert address % 64 == 0
    words = (ctypes.c_uint32 * (size // 4)).from_address(address)
    return np.ctypeslib.as_array(words).reshape(shape)


def main() -> None:
    assert embree_c.problem() is None
    embree_c._aligned = guarded
    triangle = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], np.float32)
    faces = np.array([(0, 1, 2)])
    child = embree_c.Scene()
    child.add_triangles(0, triangle, faces)
    child.commit()
    top = embree_c.Scene()
    top.add_instance(0, child, np.eye(3, 4))
    top.add_triangles(1, triangle - np.float32((0, 0, 1)), faces)
    top.commit()
    for scene in (top, child):
        for count in (1, 16, 17, 1000):
            origin = np.tile(np.float32((0.2, 0.2, 1)), (count, 1))
            direction = np.tile(np.float32((0, 0, -1)), (count, 1))
            distance = scene.intersect(origin, direction)[0]
            # 1 up to the rounding of the traversal, which differs between processors
            assert np.allclose(distance, 1, rtol=0, atol=1e-6), np.unique(distance)
            assert scene.occluded(origin, direction).all()
    sys.stdout.write("ok\n")


if __name__ == "__main__":
    main()
