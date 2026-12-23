"""A :class:`~.site.Site` as a scene document: surfaces, markings, cars, kerbs and planting.

The wear, the cars and the planting follow the ``rows`` layout of
:mod:`~orss.scene.recipes.car_park`, along the site's own aisles and bays. Amounts not taken
from there are chosen.
"""

from orss.scene.recipes import _grass
from orss.scene.recipes._common import (
    Document,
    Materials,
    curve,
    description,
    xy,
)
from orss.scene.recipes._parking import (
    CarParkParams,
    asphalt_surface,
    oil_drips,
    wear_ageing,
)
from orss.scene.recipes._place import metadata, shapes_note, stretch_note
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking.boxes import within_budget
from orss.scene.recipes.parking.build import choose, make_site
from orss.scene.recipes.parking.buildings import flat_buildings, library_houses
from orss.scene.recipes.parking.cars import place_cars
from orss.scene.recipes.parking.ground import (
    dirt_layers,
    footways,
    tree_litter,
    verge_layers,
    wear_layers,
)
from orss.scene.recipes.parking.limits import within_triangles
from orss.scene.recipes.parking.markings import paint_layers
from orss.scene.recipes.parking.planting import kerb_solids, site_planting

# --------------------------------------------------------------------------- the ground


# --------------------------------------------------------------------------- kerbs and planting


# --------------------------------------------------------------------------- the document


def build_layout(params: CarParkParams, library: AssetLibrary | None) -> Document:
    """The scene document of a car park whose ``layout`` is not ``rows``."""
    kind = params.layout if params.layout != "any" else choose(params.bays, params.seed)
    site = make_site(kind, params.bays, params.standard, params.seed, params.heading_deg)
    use = Materials(params)
    ageing = wear_ageing(params)
    base_role = asphalt_surface(use, ageing)
    parked = place_cars(
        site,
        use,
        library,
        seed=params.seed,
        occupancy=params.occupancy,
        condition=params.condition,
        pixel_m=params.pixel_m,
        glazing=params.glazing,
        car_dirt=params.car_dirt,
        oil_bay_share=params.oil_bay_share,
    )
    cars, stains = parked.objects, list(parked.stains)

    layers = wear_layers(params, site, use)
    layers += oil_drips(params, use, stains)
    layers += footways(params, site, use)
    layers += paint_layers(params, site, use)
    layers += dirt_layers(params, site, use)
    layers += verge_layers(params, site, use)

    # a site with drives has houses (from the library, or none), else flat-roofed buildings
    if site.drives:
        built, roofs = library_houses(params, site, use, library)
    else:
        built, roofs = flat_buildings(params, site, use)
    planting, crowns = site_planting(params, site, use, library)
    layers += tree_litter(params, site, use, crowns)
    others = [*(("kerb", e) for e in kerb_solids(site, use)), *planting, *built]
    objects: dict[str, Document] = {}
    for number, (name, entry) in enumerate(cars, start=1):
        entry["instance_id"] = number
        objects[name] = entry
    kerbs = len(cars) + 1  # one thing: its pieces meet at corners
    wholes: dict[str, int] = {}
    for number, (name, entry) in enumerate(others, start=kerbs + 1):
        if name == "kerb":
            entry["instance_id"], entry["group"] = kerbs, "kerbs"
        elif name.startswith("building_"):
            entry["instance_id"] = wholes.setdefault(name, number)
        else:
            entry["instance_id"] = number
        key = name
        if name in ("kerb", "house") or name.startswith("building_"):
            key = f"{name}_{number}"
        objects[key] = entry

    within_triangles(objects, library)
    x0, y0, x1, y1 = site.extent
    layers = within_budget(layers, (x1 - x0) * (y1 - y0))
    pavement: Document = {
        "type": "layered",
        "base": {
            "material": base_role,
            "brightness": {
                "cv": round(curve(params.condition, 0.06, 0.08, new=0.03), 4),
                "scales_m": [24.0, 6.0, 1.5, 0.3],
            },
        },
        "layers": layers,
        "area": {
            "type": "rectangle",
            "center_m": xy((x0 + x1) / 2, (y0 + y1) / 2),
            "size_m": xy(x1 - x0, y1 - y0),
        },
    }
    surface: Document = {
        "type": "layered",
        "base": _grass.turf(
            use, 0.7, dry=curve(params.condition, 0.25, 0.45, new=0.05),
            thatch=curve(params.condition, 0.05, 0.1),
        ),
        "layers": [
            _grass.noise("soil", use("soil"), curve(params.condition, 0.15, 0.4, new=0.05),
                         [1.5, 0.4, 0.1], softness=0.4),
        ],
    }  # fmt: skip
    extra = {}
    if any(o.get("material") == "island_surface" for o in objects.values()):
        extra["island_surface"] = surface
    materials = {**use.table, "pavement": pavement, **extra, **roofs, **parked.surfaces}
    accessible = sum(bay.kind == "accessible" for bay in site.bays)
    text = description(
        [
            f"A {params.standard.upper()} car park of {len(site.bays)} bays ({accessible} "
            f"accessible), layout '{kind}', {len(cars)} occupied, condition "
            f"{params.condition:g}, seed {params.seed}.",
            f"Scene about {x1 - x0:.1f} m by {y1 - y0:.1f} m. "
            "Written by the car_park recipe; edit freely.",
            shapes_note(library, plants=params.ball_trees),
            *stretch_note(objects, library, params.pixel_m),
        ],
        use,
    )
    return {
        "kind": "scene",
        "schema_version": 0,
        "metadata": metadata("Car park", text, objects, library),
        "seed": params.seed,
        "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "pavement", "semantic_class": "ground"},
        **({"details": use.details} if use.details else {}),
        "materials": materials,
        "objects": objects,
    }
