"""The adapter of the tracing loop in Rust (ADR-0006, WP-1.16d1): what Python works out and
copies in, the ray batches it answers with the intersector, and what it takes back.

The Python tracer (:mod:`orss.render.tracer`) is the reference; every piece of the Rust loop is
tested against it (tests/render/test_rust_loop.py).
"""

from __future__ import annotations

import numpy as np

from orss.render.camera import Camera

__all__ = ["camera_row"]


def camera_row(camera: Camera, origin_m: np.ndarray, top_m: float) -> tuple[object, ...]:
    """The camera for the core: axes and position relative to ``origin_m`` (m), and the height
    ``max(top_m, 0) + 1`` above which downward rays are started."""
    right, up, forward = camera.axes
    position = camera.position_m - origin_m
    return (
        right.tolist(),
        up.tolist(),
        forward.tolist(),
        position.tolist(),
        float(camera.rows),
        float(camera.cols),
        float(camera.gsd_m),
        float(camera.altitude_m),
        camera.projection == "orthographic",
        max(float(top_m), 0.0) + 1.0,
    )
