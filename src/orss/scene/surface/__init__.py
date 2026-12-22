"""Surface variation, wear and markings (ADR-0002).

Pure functions from world position to coverage: a surface is a base material and an ordered
list of layers, each with a coverage field. :func:`layer_weights` turns coverages into the
mixing weights of the materials.
"""

from orss.scene.surface._common import CoverageField
from orss.scene.surface.fields import (
    BlockCracks,
    Cracks,
    NoiseCover,
    Patches,
    Paths,
    PolylineDistance,
    Spots,
    Stripes,
    Uniform,
)
from orss.scene.surface.markings import (
    Arc,
    Arrow,
    Crossing,
    Markings,
    Polyline,
    RectangleOutline,
    Segment,
    paint_left,
    wear_for_paint_left,
)
from orss.scene.surface.masks import (
    Footprint,
    InsidePolygon,
    Inverse,
    NearEdge,
    NearFootprints,
    NearPolyline,
    Product,
    Scale,
    Union,
)
from orss.scene.surface.noise import (
    Cells,
    Warp,
    cellular_noise,
    derive_seed,
    fractal_noise,
    seed_from,
    uniform_noise,
    warp_points,
)
from orss.scene.surface.weights import blend_weights, layer_weights

__all__ = [
    "Arc",
    "Arrow",
    "BlockCracks",
    "Cells",
    "CoverageField",
    "Cracks",
    "Crossing",
    "Footprint",
    "InsidePolygon",
    "Inverse",
    "Markings",
    "NearEdge",
    "NearFootprints",
    "NearPolyline",
    "NoiseCover",
    "Patches",
    "Paths",
    "Polyline",
    "PolylineDistance",
    "Product",
    "RectangleOutline",
    "Scale",
    "Segment",
    "Spots",
    "Stripes",
    "Uniform",
    "Union",
    "Warp",
    "blend_weights",
    "cellular_noise",
    "derive_seed",
    "fractal_noise",
    "layer_weights",
    "paint_left",
    "seed_from",
    "uniform_noise",
    "warp_points",
    "wear_for_paint_left",
]
