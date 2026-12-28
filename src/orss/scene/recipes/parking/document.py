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
from orss.scene.recipes._surroundings import verge_ground
from orss.scene.recipes.aisle import tone_brightness
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.parking.boxes import within_budget
from orss.scene.recipes.parking.build import choose, make_site
from orss.scene.recipes.parking.buildings import flat_buildings, library_houses
from orss.scene.recipes.parking.cars import driving_cars, place_cars
from orss.scene.recipes.parking.ground import (
    footways,
    site_dirt,
    tree_litter,
    verge_layers,
    walkway_layers,
    wear_layers,
    zone_surfaces,
)
from orss.scene.recipes.parking.large import make_large
from orss.scene.recipes.parking.limits import within_triangles
from orss.scene.recipes.parking.markings import paint_layers
from orss.scene.recipes.parking.planting import kerb_solids, site_planting
from orss.scene.recipes.parking.things import large_things
from orss.scene.spec.surface_checks import (
    MAX_SECONDS_PER_MILLION,
    estimate_seconds_per_million,
)
from orss.scene.spec.surfaces import LayeredMaterial

# --------------------------------------------------------------------------- the document


_MOST_GLAZED = 700
_TIME_MARGIN_S = 0.5
"""Left under the checker's limit on the estimated seconds per million points."""
_LEAST_MISSED = {
    "paving_strips": "every second paving strip",
    "footway_weeds": "weeds on the footways",
    "verge_edge": "the greener band beside paving",
    "footway_grime": "grime on the footways",
    "bands_dark": "the dark bands in the asphalt",
}
"""What a large layout gives up for time, in this order. The first four cost the asphalt no
contrast; without the dark bands its contrast at 96 cm falls from 0.037 to 0.024 (60 bays,
condition 0.5, three seeds of 'blocks' and 'ring'), so they go last."""


_LEAST_MISSED_LARGE = {
    "footway_cracks": "cracks in the footways",
    "slab_dirtier": "dirtier footway slabs",
    "slab_darker": "darker footway slabs",
    "drip_line": "the line of drips in the lanes",
    "tree_leaves": "dead leaves under the trees",
    "paving_strips": "the paving strips",
}
"""What a large lot gives up beyond those, in this order."""


def _within_time(pavement: Document, large: bool = False) -> list[str]:
    """Leave out what is least missed while the checker's estimate of the pavement is close to
    its limit; return what was left out, in words.

    Sizes, conditions and overrides all move the estimate, so changing one of them can bring a
    layer back that another setting left out.
    """
    left: list[str] = []
    for name, words in _LEAST_MISSED.items():
        estimate = estimate_seconds_per_million(LayeredMaterial.model_validate(pavement))
        if estimate <= MAX_SECONDS_PER_MILLION - _TIME_MARGIN_S:
            break
        if not any(layer["name"] == name for layer in pavement["layers"]):
            continue
        if name == "paving_strips":
            for layer in pavement["layers"]:
                if layer["name"] == name:
                    layer["polylines_m"] = layer["polylines_m"][::2]
        else:
            pavement["layers"] = [x for x in pavement["layers"] if x["name"] != name]
        left.append(words)
    for name, words in _LEAST_MISSED_LARGE.items() if large else ():
        estimate = estimate_seconds_per_million(LayeredMaterial.model_validate(pavement))
        if estimate <= MAX_SECONDS_PER_MILLION - _TIME_MARGIN_S:
            break
        if any(layer["name"] == name for layer in pavement["layers"]):
            pavement["layers"] = [x for x in pavement["layers"] if x["name"] != name]
            left.append(words)
    return left


def build_layout(params: CarParkParams, library: AssetLibrary | None) -> Document:
    """The scene document of a car park whose ``layout`` is not ``rows``."""
    if params.layout == "large":
        assert params.lot_width_m is not None  # noqa: S101
        assert params.lot_depth_m is not None  # noqa: S101
        kind = "large"
        site = make_large(
            params.lot_width_m,
            params.lot_depth_m,
            params.standard,
            params.seed,
            params.heading_deg,
        )
    else:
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
        # without models each glazed box car has a material of its own, of which a scene
        # holds 1000
        glazing=params.glazing and len(site.bays) * params.occupancy <= _MOST_GLAZED,
        car_dirt=params.car_dirt,
        oil_bay_share=params.oil_bay_share,
        weights=[site.zones[z].occupancy if z >= 0 else 1.0 for z in site.bay_zones] or None,
    )
    cars, stains = parked.objects, list(parked.stains)
    driving_surfaces: dict[str, Document] = {}
    if params.layout == "large":
        driving, driving_surfaces = driving_cars(
            site,
            use,
            library,
            seed=params.seed,
            parked=parked.shapes,
            condition=params.condition,
            pixel_m=params.pixel_m,
            car_dirt=params.car_dirt,
        )
        cars = (*cars, *driving)

    layers = wear_layers(params, site, use)
    layers += oil_drips(params, use, stains)
    layers += zone_surfaces(params, site, use)
    layers += footways(params, site, use)
    layers += walkway_layers(params, site, use)
    layers += paint_layers(params, site, use)
    layers += site_dirt(params, site, use)
    layers += verge_layers(params, site, use)

    # a site with drives has houses (from the library, or none), else flat-roofed buildings
    if site.drives:
        built, roofs = library_houses(params, site, use, library)
    else:
        built, roofs = flat_buildings(params, site, use)
    planting, crowns = site_planting(params, site, use, library)
    layers += tree_litter(params, site, use, crowns)
    others = [
        *(("kerb", e) for e in kerb_solids(site, use)),
        *planting,
        *built,
        *large_things(params, site, use),
    ]
    objects: dict[str, Document] = {}
    for number, (name, entry) in enumerate(cars, start=1):
        entry["instance_id"] = number
        objects[name] = entry
    kerbs = len(cars) + 1  # one thing: its pieces meet at corners
    wholes: dict[str, int] = {}
    for number, (name, entry) in enumerate(others, start=kerbs + 1):
        if name == "kerb":
            entry["instance_id"], entry["group"] = kerbs, "kerbs"
        elif name.startswith(("building_", "shelter_")):
            entry["instance_id"] = wholes.setdefault(name, number)
        else:
            entry["instance_id"] = number
        key = name
        if name in ("kerb", "house", "charger") or name.startswith(("building_", "shelter_")):
            key = f"{name}_{number}"
        objects[key] = entry

    within_triangles(objects, library)
    x0, y0, x1, y1 = site.extent
    layers = within_budget(layers, (x1 - x0) * (y1 - y0))
    pavement: Document = {
        "type": "layered",
        "base": {
            "material": base_role,
            "brightness": tone_brightness(params.condition),
        },
        "layers": layers,
        "area": {
            "type": "rectangle",
            "center_m": xy((x0 + x1) / 2, (y0 + y1) / 2),
            "size_m": xy(x1 - x0, y1 - y0),
        },
    }
    left_out = _within_time(pavement, large=kind == "large")
    island = verge_ground(params.condition, use, params.seed)
    surface: Document = {
        "type": "layered",
        "base": island.ramp,
        "layers": [
            island.grain("leaves"),
            _grass.noise("soil", use("soil"), curve(params.condition, 0.15, 0.4, new=0.05),
                         [1.5, 0.4, 0.1], softness=0.4),
        ],
    }  # fmt: skip
    extra = {}
    if any(o.get("material") == "island_surface" for o in objects.values()):
        extra["island_surface"] = surface
    materials = {
        **use.table,
        "pavement": pavement,
        **extra,
        **roofs,
        **parked.surfaces,
        **driving_surfaces,
    }
    accessible = sum(bay.kind == "accessible" for bay in site.bays)
    text = description(
        [
            f"A {params.standard.upper()} car park of {len(site.bays)} bays ({accessible} "
            f"accessible), layout '{kind}', {len(parked.objects)} occupied, condition "
            f"{params.condition:g}, seed {params.seed}.",
            f"Scene about {x1 - x0:.1f} m by {y1 - y0:.1f} m. "
            "Written by the car_park recipe; edit freely.",
            shapes_note(library, plants=params.ball_trees),
            *stretch_note(objects, library, params.pixel_m),
            *(
                [
                    f"Left out to keep the pavement quick to draw, the site being large: "
                    f"{', '.join(left_out)}."
                ]
                if left_out
                else []
            ),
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
