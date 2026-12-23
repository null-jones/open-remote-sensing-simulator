"""The noise layer the recipes write."""

from orss.scene.recipes._common import Document


def noise(
    name: str,
    material: str,
    coverage: float,
    scales: list[float],
    *,
    softness: float = 0.8,
    masks: list[Document] | None = None,
    brightness: float = 0.0,
    warp: tuple[float, float] | None = None,
) -> Document:
    """A noise layer of the scene format."""
    layer: Document = {
        "type": "noise",
        "name": name,
        "material": material,
        "coverage": round(coverage, 4),
        "scales_m": scales,
        "softness": softness,
    }
    if warp:
        layer["warp"] = {"amplitude_m": warp[0], "scale_m": warp[1]}
    if masks:
        layer["masks"] = masks
    if brightness:
        layer["brightness"] = {"cv": round(brightness, 4), "scales_m": [1.5, 0.25, 0.06]}
    return layer
