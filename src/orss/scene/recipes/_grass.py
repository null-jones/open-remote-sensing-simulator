"""Turf, shared by the lawn and the car park's verge and islands.

Turf is one blend of thick grass, thin grass, dry grass and thatch that mixes everywhere in
the given shares, so that dry ground is a change of mixture and not a solid blotch of another
material. The airborne images in docs/guides/recipes.md show turf this way: little contrast at
metres, more at decimetres.
"""

from orss.scene.recipes._common import Document, Materials

# Grain at 10 to 60 cm, fitted scale by scale to the green band of three lawns on aerial
# photographs (docs/guides/recipes.md, validation/turf_contrast.py).
_MOTTLE = {"cv": 0.34, "scales_m": [0.6, 0.25, 0.1]}
_DRY_CV = 0.2
"""The most contrast dead thatch takes: its brightest measured spectrum is 0.68 near 1300 nm,
and the brightest point of the mottle, 1 + sqrt(3) cv times the mean, may not take it past
reflectance 1 (0.68 x 1.35 = 0.92; tests/scene/recipes/test_brightness.py)."""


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


def turf(
    use: Materials,
    thin_share: float,
    dry: float = 0.0,
    thatch: float = 0.0,
    *,
    mottle: Document = _MOTTLE,
    scales_m: list[float] | None = None,
) -> Document:
    """A blend in which ``dry`` and ``thatch`` are the shares of the whole and ``thin_share``
    is the share of thin grass in the rest, which is green. Returns the fields of a blend."""
    green = max(1.0 - dry - thatch, 0.0)
    thin_share = min(max(thin_share, 0.0), 1.0)
    parts = [
        ("grass_lush", green * (1.0 - thin_share)),
        ("grass_thin", green * thin_share),
        ("grass_dry", dry),
        ("thatch", thatch),
    ]
    used = [(role, share) for role, share in parts if share > 1e-4]
    if len(used) < 2:  # a blend needs two parts
        used = [("grass_lush", 0.5), ("grass_thin", 0.5)]
    total = sum(share for _, share in used)
    shares = [round(share / total, 4) for _, share in used]
    # Rounded shares can add to 1.0001, which a scene refuses: the largest takes what is left.
    largest = shares.index(max(shares))
    shares[largest] = round(1.0 - (sum(shares) - shares[largest]), 4)
    dry_mottle = {**mottle, "cv": min(mottle["cv"], _DRY_CV)}
    blend = [
        {
            "material": use(role),
            "share": share,
            "brightness": dry_mottle if role == "thatch" else mottle,
        }
        for (role, _), share in zip(used, shares, strict=True)
    ]
    # by default patches from 20 cm to several metres, mixing softly into one another
    return {"scales_m": scales_m or [8.0, 2.7, 0.9, 0.2], "sharpness": 0.2, "blend": blend}
