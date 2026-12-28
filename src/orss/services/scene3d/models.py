"""What the 3D view of a scene contains, beside its GLB: the list of objects, the camera, the
sun, and what was approximated. Positions are ``[east, north, up]`` metres in the scene's
frame; the GLB's are relative to :attr:`SceneViewInfo.origin_m`."""

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "SceneViewInfo",
    "ViewCamera",
    "ViewGround",
    "ViewObject",
    "ViewSun",
    "ViewTerrain",
    "ViewTexture",
    "ViewWater",
    "ViewWaterZone",
]

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ViewObject(_Model):
    id: str
    scatter: str | None = Field(description="The scatter entry that placed it, if one did.")
    group: str | None
    floating: bool = Field(description="It floats: the water stays out of its hull.")
    instance_id: int
    semantic_class: str
    material: str = Field(description="Material id, or 'slot: id, ...' for a mesh with slots.")
    shape: str
    size_m: Vec3 | None = Field(
        description="Its own size after scaling, along its own x, y, z; null if unknown."
    )
    height_m: float | None = Field(description="Vertical extent as placed; null if unknown.")
    base_m: float = Field(
        description="Height of its lowest point above the ground plane; on terrain, z in the "
        "scene's frame."
    )
    center_m: Vec3 = Field(description="Centre of its bounding box.")
    heading_deg: float = Field(description="Rotation about the vertical, counter-clockwise.")
    colour: str | None = Field(description="Natural colour as #rrggbb (sRGB), if it has one.")
    no_colour: str | None = Field(
        description="Why there is no colour, or why the colour is a placeholder grey."
    )
    textured: bool = Field(description="Its surface is layered and baked to a texture.")
    note: str | None = Field(description="Why it is drawn differently, or not at all.")
    drawn: bool = Field(description="False: its size is unknown, only its place.")
    placeholder: bool = Field(description="Drawn as a box in place of its mesh.")
    simplified: bool = Field(description="A box in place of its shape, to keep the view quick.")
    problems: tuple[str, ...] = Field(description="Geometry checks that name it.")


class ViewTexture(_Model):
    target: str = Field(description="'ground', 'ground (surroundings)' or an object id.")
    width: int
    height: int
    texel_cm: float = Field(description="Ground size of one texel.")


class ViewGround(_Model):
    material: str
    semantic_class: str
    colour: str | None
    no_colour: str | None
    extent_m: tuple[float, float, float, float] = Field(
        description="[west, south, east, north] of the ground drawn (it has no end in the "
        "simulation)."
    )


class ViewTerrain(_Model):
    """The drawn ground of a scene on an elevation model."""

    edge_m: tuple[Vec3, ...] = Field(
        description="The outline of the ground drawn, anticlockwise seen from above."
    )
    lowest_m: float = Field(description="Lowest and highest drawn ground, z in the scene's frame.")
    highest_m: float
    step: int = Field(description="Every how many vertices of the simulation's mesh is drawn.")
    height_error_m: float = Field(
        description="Largest vertical distance between the drawn ground and the simulation's."
    )
    triangles: int


class ViewWaterZone(_Model):
    depth_m: float
    material: str = Field(description="The bottom's material.")
    colour: str | None = Field(
        description="The colour of the water as seen over this bottom, #rrggbb (sRGB): an "
        "estimate for looking at, not the simulation."
    )
    no_colour: str | None = Field(description="Why there is no colour, or a placeholder grey.")


class ViewWater(_Model):
    preset: str = Field(description="Which water the scene document names.")
    kd_490_per_m: float = Field(
        description="Diffuse attenuation coefficient of the light going down, at 490 nm, 1/m."
    )
    secchi_m: float = Field(
        description="Secchi depth, m (Lee et al., 2015; constants illustrative); 50 stands for "
        "50 m or more."
    )
    level_m: float
    outline: bool = Field(description="False: the water covers everything.")
    zones: tuple[ViewWaterZone, ...] = Field(
        description="The bottom everywhere no zone says otherwise first, then each zone."
    )


class ViewCamera(_Model):
    position_m: Vec3
    right: Vec3
    up: Vec3
    forward: Vec3
    rows: int
    columns: int
    nadir_gsd_m: float
    altitude_m: float
    view_zenith_deg: float
    view_azimuth_deg: float
    footprint_m: tuple[Vec2, ...] | None = Field(
        description="Ground points of the image corners: top left, top right, bottom right, "
        "bottom left; null if the horizon is in view."
    )


class ViewSun(_Model):
    zenith_deg: float
    azimuth_deg: float = Field(description="Clockwise from north.")
    source: str = Field(description="Which document's sun this is, in words.")


class ViewCheck(_Model):
    """One geometry check finding, short enough for a list."""

    text: str = Field(description="One short line, such as `a overlaps b`.")
    objects: tuple[str, ...] = Field(description="The objects (or groups) it is about.")
    advice: str = Field(description="The check's whole message: where, and what would fix it.")
    more: int = Field(description="Findings of the same check that have no line of their own.")


class SceneViewInfo(_Model):
    scene: str
    run: str | None
    revision: str = Field(description="Changes when anything that is drawn changes.")
    origin_m: Vec3
    bounds_min_m: Vec3
    bounds_max_m: Vec3
    objects: tuple[ViewObject, ...]
    ground: ViewGround
    terrain: ViewTerrain | None = Field(
        default=None, description="Set for a scene on an elevation model."
    )
    water: ViewWater | None = Field(description="The scene's water, if it has any.")
    camera: ViewCamera | None
    sun: ViewSun | None
    textures: tuple[ViewTexture, ...]
    coarse: bool = Field(description="Layered surfaces are baked coarsely; ask for full detail.")
    triangles: int = Field(description="Triangles drawn, every copy counted.")
    stored_triangles: int = Field(description="Triangles held, a repeated model counted once.")
    glb_bytes: int
    checks: tuple[ViewCheck, ...] = Field(
        description="Geometry check findings, but for objects smaller than a pixel."
    )
    too_small: int = Field(
        description="Objects smaller than one pixel of the sensor: no mistake in the scene."
    )
    notes: tuple[str, ...] = Field(description="What is approximated or missing.")
    material_notice: str | None = Field(
        description="Set when measured materials are shown in placeholder greys: why, and how "
        "to configure the material pack."
    )
