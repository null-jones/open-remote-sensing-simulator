"""Surface variation, wear and markings (ADR-0002).

Pure functions from world position to coverage: a surface is a base material and an ordered
list of layers, each with a coverage field. :func:`layer_weights` turns coverages into the
mixing weights of the materials.

Speed
-----
A renderer evaluates a surface at every ray hit. Measured after WP-1.13f (128 x 128 pixels, 32
samples, one thread, CPU time, best of three warm renders, on a shared 8-core Mac at a load
average of about 90, so rough): both example surfaces, the worn car park (26 layers) and the
worn lawn (12), render at about 4.8 times the time of the same scene with plain materials
(4.7 s against 1.0 s; 3.7 s against 0.8 s). The limit is 6 times (ADR-0002; first set at 3.5,
before measuring). The first render of a process costs 2 to 3 s more,
for building the shapes near each tile and calibrating the noise. About half of the evaluation
is the layers' fields, mostly gradient noise; the rest shares each layer's weight among its
spectra and brightness copies. Two ways to go further, neither taken: a cached raster of the
slowly varying noise fields, which is approximate and needs its error stated, and compiled code
such as numba, which is a new dependency.
"""

from orss.scene.surface._common import CoverageField
from orss.scene.surface._scatter import CACHE_BYTES
from orss.scene.surface.areas import InsideAreas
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
from orss.scene.surface.follow import (
    Follow,
    TerrainBand,
    TerrainFields,
    TerrainQuantity,
    mix_uniform,
    mixing_weight,
    quantity_grid,
    specific_area_m,
    tan_slope_grid,
    wetness_grid,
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
from orss.scene.surface.ramp import Ramp, ramp_mean_weights, ramp_weights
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
    "Follow",
    "Footprint",
    "InsideAreas",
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
    "Ramp",
    "RectangleOutline",
    "Scale",
    "Segment",
    "Spots",
    "Stripes",
    "TerrainBand",
    "TerrainFields",
    "TerrainQuantity",
    "Uniform",
    "Union",
    "Warp",
    "blend_weights",
    "cellular_noise",
    "derive_seed",
    "fractal_noise",
    "layer_weights",
    "mix_uniform",
    "mixing_weight",
    "paint_left",
    "quantity_grid",
    "ramp_mean_weights",
    "ramp_weights",
    "seed_from",
    "specific_area_m",
    "tan_slope_grid",
    "uniform_noise",
    "warp_points",
    "wear_for_paint_left",
    "wetness_grid",
]
