"""Whether a run's frame takes one view of the atmosphere or one for each pixel (ADR-0005)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.analytic import MAX_ZENITH_DEG
from orss.atmosphere.discrete_ordinates import MAX_VIEW_ASYMMETRY, DiscreteOrdinatesBackend
from orss.atmosphere.views import ViewNode, view_stencil
from orss.errors import OutsideAnalyticValidityError
from orss.render.view_geometry import control_directions, frame_span_deg, one_view_suffices
from orss.services.run.renderer import render_camera

if TYPE_CHECKING:
    from orss.services.run.plan import RunPlan

__all__ = ["FrameViews", "frame_views"]


@dataclass(frozen=True)
class FrameViews:
    """The control grid of a wide frame: image coordinates of its lines, the view from each of
    its points (degrees) and the lattice nodes needed, over the traced image (margin included).
    ``centre`` is the view at the frame's centre."""

    u: NDArray[np.float64]
    v: NDArray[np.float64]
    zenith_deg: NDArray[np.float64]
    azimuth_deg: NDArray[np.float64]
    nodes: tuple[ViewNode, ...]
    centre: tuple[float, float]


def frame_views(plan: RunPlan) -> tuple[FrameViews | None, str | None]:
    """The views of the run's frame. ``(None, None)`` where one view is right (a narrow frame or
    no atmosphere), and ``(None, reason)`` where a wide frame has to do with one view."""
    if plan.bundle.atmosphere.model.type == "none":
        return None, None
    span, zenith = frame_span_deg(render_camera(plan.camera))
    if math.isfinite(span) and one_view_suffices(span, zenith):
        return None, None
    setup = plan.atmosphere
    if not isinstance(setup.backend, DiscreteOrdinatesBackend):
        return None, "this atmosphere backend computes one view at a time"
    if abs(setup.state.aerosol_asymmetry) > MAX_VIEW_ASYMMETRY:
        return None, f"views are not computed for aerosol asymmetry above {MAX_VIEW_ASYMMETRY}"
    try:
        u, v, seen_zenith, seen_azimuth = control_directions(render_camera(plan.traced_camera))
    except OutsideAnalyticValidityError:
        return None, "part of the frame misses the Earth"
    if not np.all(seen_zenith <= MAX_ZENITH_DEG):
        frame = control_directions(render_camera(plan.camera))[2]
        if not np.all(frame <= MAX_ZENITH_DEG):
            return None, f"part of the frame is seen at more than {MAX_ZENITH_DEG:g} degrees"
        # only the margin traced for the blur is: its light counts for little in the frame
        seen_zenith = np.minimum(seen_zenith, MAX_ZENITH_DEG)
    camera = render_camera(plan.camera)
    centre = (camera.view_zenith_deg, camera.view_azimuth_deg % 360.0)
    sun = setup.geometry.solar_azimuth_deg
    nodes: set[ViewNode] = set()
    for z, a in [centre, *zip(seen_zenith.ravel(), seen_azimuth.ravel(), strict=True)]:
        nodes.update(node for node, _ in view_stencil(float(z), float(a) - sun))
    return FrameViews(u, v, seen_zenith, seen_azimuth, tuple(sorted(nodes)), centre), None
