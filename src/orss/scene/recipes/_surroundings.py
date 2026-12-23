"""The ground round a paved site: a verge of :func:`~orss.scene.recipes.ground.open_ground`.

A greener band where water runs off the paving or a wall gives shade, and thinner soil beside
the paving, lie over it. The kerbed islands of a car park take the same verge.
"""

from orss.scene.recipes import _grass
from orss.scene.recipes._common import Document, Materials, curve
from orss.scene.recipes.ground import OpenGround, open_ground


def verge_ground(
    condition: float, use: Materials, seed: int, size_m: float | None = None
) -> OpenGround:
    """The grass of a car park: thinner, drier and barer the worse the condition."""
    c = condition
    return open_ground(
        use,
        "verge",
        c,
        seed=seed,
        size_m=size_m,
        thin_share=curve(c, 0.5, 0.7, new=0.3),
        dry=curve(c, 0.1, 0.3),
        thatch=curve(c, 0.03, 0.08),
        soil=curve(c, 0.02, 0.08),
    )


def surroundings(
    outside: list[Document],
    edges_m: list[list[list[float]]],
    condition: float,
    use: Materials,
    seed: int,
    size_m: float | None = None,
) -> list[Document]:
    """The layers of the grass where the masks ``outside`` hold.

    ``edges_m`` are the closed or open polylines of kerbs and walls, in metres. Worn strips
    where people walk are the caller's, who knows where they walk. Layer names: ``verge``,
    ``verge_leaves``, ``verge_edge`` and ``verge_soil``.
    """
    c = condition
    ground = verge_ground(c, use, seed, size_m)
    layers: list[Document] = [
        ground.layer("verge", outside),
        ground.grain("verge_leaves", outside),
    ]

    def patch(name: str, role: str, cover: float, scales: list[float], strength: float,
              masks: list[Document]) -> None:  # fmt: skip
        layer = _grass.noise(name, use(role), cover, scales, softness=1.0, masks=masks)
        layers.append({**layer, "strength": strength, "spread": 1.0})

    near = {"type": "near_polyline", "polylines_m": edges_m}
    patch("verge_edge", "grass_lush", 0.8, [4.0], 0.8,
          [*outside, {**near, "distance_m": 1.5, "fade_m": 1.2}])  # fmt: skip
    soil = curve(c, 0.05, 0.2)
    if soil > 0:
        # thinnest beside the paving, where feet and wheels stray
        patch("verge_soil", "soil", min(3 * soil, 1.0), [2.5, 0.7], 0.7,
              [*outside, {**near, "distance_m": 1.5, "fade_m": 1.5}])  # fmt: skip
    return layers
