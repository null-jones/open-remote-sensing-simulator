"""The ground round a paved site: quiet grass with broad, soft patches.

It is the lawn's turf (``_grass.turf``): grain at 10 to 60 cm and patches up to several metres,
fitted scale by scale to lawns on aerial photographs (docs/guides/recipes.md), with a drier
patch here and there, a greener band where water runs off the paving or a wall gives shade, and
thinner soil beside the paving.
"""

from orss.scene.recipes import _grass
from orss.scene.recipes._common import Document, Materials, curve

# The mottle is a little less than the lawn's: no mower's passes of one tone lie over it.
_DRIER = (0.4, 0.55, 0.7)  # strength of the drier patches: new, worn, neglected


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
        curve(c, 0.5, 0.7, new=0.3),
        dry=curve(c, 0.1, 0.3),
        thatch=curve(c, 0.03, 0.08),
        # neglected grass is rougher
        mottle={**_grass._MOTTLE, "cv": round(curve(c, 0.265, 0.3, new=0.25), 4)},
    )
    layers: list[Document] = [{"type": "blend", "name": "verge", "masks": outside, **turf}]

    def patch(name: str, role: str, cover: float, scales: list[float], strength: float,
              masks: list[Document], spread: float = 1.0) -> None:  # fmt: skip
        layer = _grass.noise(name, use(role), cover, scales, softness=1.0, masks=masks)
        layers.append({**layer, "strength": strength, "spread": spread})

    near = {"type": "near_polyline", "polylines_m": edges_m}
    patch("verge_drier", "grass_dry", round(curve(c, 0.25, 0.4, new=0.12), 4), [9.0],
          round(curve(c, _DRIER[1], _DRIER[2], new=_DRIER[0]), 4), outside, spread=1.6)  # fmt: skip
    patch("verge_edge", "grass_lush", 0.8, [4.0], 0.8,
          [*outside, {**near, "distance_m": 1.5, "fade_m": 1.2}])  # fmt: skip
    soil = curve(c, 0.05, 0.2)
    if soil > 0:
        # thinnest beside the paving, where feet and wheels stray
        patch("verge_soil", "soil", min(3 * soil, 1.0), [2.5, 0.7], 0.7,
              [*outside, {**near, "distance_m": 1.5, "fade_m": 1.5}])  # fmt: skip
    return layers
