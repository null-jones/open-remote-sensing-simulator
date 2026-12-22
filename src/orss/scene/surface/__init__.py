"""Surface variation, wear and markings (ADR-0002).

Pure functions from world position to coverage: a surface is a base material and an ordered
list of layers, each with a coverage field. :func:`layer_weights` turns coverages into the
mixing weights of the materials.

Speed
-----
A renderer evaluates a surface at every ray hit. Measured after WP-1.13f (128 x 128 pixels, 32
samples, one thread, CPU time, second render of a process, on an 8-core Mac at a load average of
about 90, so rough): the example worn car park renders at 2.6 times the time of the same scene
with a plain material (2.56 s against 0.98 s; 7.5 times before), the worn lawn at 3.0 times
(1.69 s against 0.56 s). A process also pays about 3 s once on the car park, for building the
shapes near each tile and calibrating the noise. What is left is mostly gradient noise itself
(single precision did not help). Two ways to go further, neither taken: a cached raster of the
slowly varying noise fields, which is approximate and needs its error stated, and compiled code
such as numba, which is a new dependency.
"""

from orss.scene.surface._common import CoverageField
from orss.scene.surface._scatter import CACHE_BYTES
from orss.scene.surface.fields import (
    BlockCracks,
    Cluster,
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
    "CACHE_BYTES",
    "Arc",
    "Arrow",
    "BlockCracks",
    "Cells",
    "Cluster",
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
