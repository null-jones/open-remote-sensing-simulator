"""The ground round a paved site: quiet grass with broad, soft patches.

On aerial photographs at 8 cm the grass beside a car park has little contrast at a metre and
much at 5 to 30 m: broad patches of greener and drier growth (the blend and ``verge_drier``), a
greener band where water runs off the paving or a wall gives shade, and worn strips where people
walk (chosen by eye against the photographs of docs/guides/recipes.md). It uses the turf of the lawn
recipe with a third of its mottle and only broad mixing.
"""

from orss.scene.recipes import _grass
from orss.scene.recipes._common import Document, Materials, curve

_MOTTLE = {"cv": 0.07, "scales_m": [0.6, 0.25]}
_BROAD_M = [24.0, 9.0]


def surroundings(
    outside: list[Document],
    edges_m: list[list[list[float]]],
    condition: float,
    use: Materials,
) -> list[Document]:
    """The layers of the grass where the masks ``outside`` hold.

    ``edges_m`` are the closed or open polylines of kerbs and walls, in metres. Worn strips
    where people walk are the caller's, who knows where they walk. Layer names: ``verge``,
    ``verge_drier``, ``verge_edge`` and ``verge_soil``.
    """
    c = condition
    turf = _grass.turf(
        use,
        curve(c, 0.4, 0.6, new=0.25),
        dry=curve(c, 0.1, 0.25),
        mottle=_MOTTLE,
        scales_m=_BROAD_M,
    )
    layers: list[Document] = [{"type": "blend", "name": "verge", "masks": outside, **turf}]

    def patch(name: str, role: str, cover: float, scales: list[float], strength: float,
              masks: list[Document], spread: float = 1.0) -> None:  # fmt: skip
        layer = _grass.noise(name, use(role), cover, scales, softness=1.0, masks=masks)
        layers.append({**layer, "strength": strength, "spread": spread})

    near = {"type": "near_polyline", "polylines_m": edges_m}
    patch("verge_drier", "grass_dry", round(curve(c, 0.25, 0.4, new=0.12), 4), [9.0, 2.5],
          0.4, outside, spread=2.0)  # fmt: skip
    patch("verge_edge", "grass_lush", 0.8, [4.0], 0.8,
          [*outside, {**near, "distance_m": 1.5, "fade_m": 1.2}])  # fmt: skip
    soil = curve(c, 0.05, 0.2)
    if soil > 0:
        # thinnest beside the paving, where feet and wheels stray
        patch("verge_soil", "soil", min(3 * soil, 1.0), [2.5, 0.7], 0.7,
              [*outside, {**near, "distance_m": 1.5, "fade_m": 1.5}])  # fmt: skip
    return layers
