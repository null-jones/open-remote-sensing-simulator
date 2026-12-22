"""A 3D view of a scene, for checking it by eye: one GLB and a description of what is in it.

* :func:`build_view` for a saved scene or run of a project, :func:`view_revision` to cache it.
* :func:`view_of` for an expanded scene in hand.

The material library that colours measured materials is built in the background by
:mod:`orss.services.material_library`.
"""

from orss.services.scene3d.models import SceneViewInfo
from orss.services.scene3d.service import build_view, view_revision
from orss.services.scene3d.view import SceneView, view_of

__all__ = ["SceneView", "SceneViewInfo", "build_view", "view_of", "view_revision"]
