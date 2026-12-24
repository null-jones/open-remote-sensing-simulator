"""The ground round a paved site: a verge of :func:`~orss.scene.recipes.ground.open_ground`.

A greener band where water runs off the paving or a wall gives shade, and thinner soil beside
the paving, lie over it. The kerbed islands of a car park take the same verge.
"""

from dataclasses import replace

from orss.scene.recipes import _grass
from orss.scene.recipes._common import Document, Materials, curve
from orss.scene.recipes.ground import OpenGround, open_ground


def verge_ground(
    condition: float, use: Materials, seed: int, size_m: float | None = None
) -> OpenGround:
    """The grass of a car park: thinner, drier and barer the worse the condition."""
    return open_ground(use, "verge", condition, seed=seed, size_m=size_m)


def surroundings(
    outside: list[Document],
    edges_m: list[list[list[float]]],
    condition: float,
    use: Materials,
    seed: int,
    size_m: float | None = None,
    structure: bool = True,
) -> list[Document]:
    """The layers of the grass where the masks ``outside`` hold.

    ``edges_m`` are the closed or open polylines of kerbs and walls, in metres. Worn strips
    where people walk are the caller's, who knows where they walk. Layer names: ``verge``,
    ``verge_leaves``, ``verge_edge`` and ``verge_soil``, and with ``structure`` the broad
    drifts of rough grass, ``verge_drifts``. A site that is itself dear to
    evaluate goes without them: they are reckoned at every point, on the paving too.
    """
    c = condition
    ground = verge_ground(c, use, seed, size_m)
    # patches here are all but round: a drift of their direction would only shear them into waves
    ramp = {key: value for key, value in ground.ramp.items() if key != "warp"}
    ground = replace(ground, ramp=ramp)
    layers: list[Document] = [
        ground.layer("verge", outside),
        # no streaks: seen from far off, one direction over the whole surroundings reads as a
        # repeating pattern
        # their stretch is less than a verge's: one direction all round reads as a pattern too
        *(
            [{**d, "stretch": 1.6} for d in ground.details("verge_", outside, only=("drifts",))]
            if structure
            else []
        ),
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
