"""WP-1.13a (g): invalid parameters raise errors that name the parameter and say what is valid."""

from collections.abc import Callable

import numpy as np
import pytest
from pydantic import ValidationError

from orss.errors import InvalidSurfaceParameterError, OrssError, SurfaceError
from orss.scene.spec.surfaces import Brightness
from orss.scene.surface import (
    Arc,
    Arrow,
    BlockCracks,
    Cracks,
    Crossing,
    Footprint,
    InsidePolygon,
    Markings,
    NearEdge,
    NearFootprints,
    NearPolyline,
    NoiseCover,
    Patches,
    Paths,
    Polyline,
    Product,
    RectangleOutline,
    Scale,
    Segment,
    Spots,
    Stripes,
    Uniform,
    Union,
    Warp,
    blend_weights,
    cellular_noise,
    fractal_noise,
    layer_weights,
    uniform_noise,
)

LINE = (((0.0, 0.0), (1.0, 0.0)),)
POINTS = [(0.0, 0.0)]

CASES: list[tuple[str, str, Callable[[], object]]] = [
    ("points shape", "points_m", lambda: Uniform(0.5).evaluate([1.0, 2.0])),
    ("points nan", "points_m", lambda: Uniform(0.5).evaluate([(np.nan, 0.0)])),
    ("points huge", "points_m", lambda: Uniform(0.5).evaluate([(1e12, 0.0)])),
    ("uniform", "coverage", lambda: Uniform(1.5)),
    ("cover", "coverage", lambda: NoiseCover(-0.1, 1)),
    ("softness", "softness", lambda: NoiseCover(0.1, 1, softness=2.0)),
    ("seed", "seed", lambda: NoiseCover(0.1, -1)),
    ("seed float", "seed", lambda: NoiseCover(0.1, 1.5)),  # type: ignore[arg-type]
    ("no scales", "scales_m", lambda: fractal_noise(POINTS, 1, ())),
    ("bad scale", "scales_m", lambda: NoiseCover(0.1, 1, scales_m=(1.0, 0.0))),
    ("weights count", "weights", lambda: fractal_noise(POINTS, 1, (1.0,), (1.0, 2.0))),
    ("weights zero", "weights", lambda: fractal_noise(POINTS, 1, (1.0,), (0.0,))),
    ("warp amplitude", "amplitude_m", lambda: Warp(-1.0, 1.0)),
    ("warp scale", "scale_m", lambda: Warp(1.0, 0.0)),
    ("jitter", "jitter", lambda: cellular_noise(POINTS, 1, 1.0, jitter=2.0)),
    ("patches both", "coverage", lambda: Patches(1)),
    ("patches full", "coverage", lambda: Patches(1, coverage=1.0)),
    ("patches density", "density_per_m2", lambda: Patches(1, density_per_m2=-1.0)),
    ("patches size", "size_m", lambda: Patches(1, coverage=0.1, size_m=(2.0, 1.0))),
    ("patches shape", "shape", lambda: Patches(1, coverage=0.1, shape="round")),  # type: ignore[arg-type]
    ("patches aspect", "aspect_min", lambda: Patches(1, coverage=0.1, aspect_min=0.0)),
    ("patches angle", "angle_deg", lambda: Patches(1, coverage=0.1, angle_deg=np.inf)),
    ("spots both", "centres", lambda: Spots(1)),
    ("spots strength", "strength", lambda: Spots(1, density_per_m2=1.0, strength=(0.5, 2.0))),
    ("spots diameter", "diameter_m", lambda: Spots(1, density_per_m2=1.0, diameter_m=(0.0, 1.0))),
    ("spots droplets", "droplets", lambda: Spots(1, density_per_m2=1.0, droplets=-1)),
    ("spots irregular", "irregularity", lambda: Spots(1, density_per_m2=1.0, irregularity=3.0)),
    ("cracks spacing", "spacing_m", lambda: Cracks(1, spacing_m=0.0)),
    ("cracks width", "width_m", lambda: Cracks(1, spacing_m=1.0, width_m=0.5)),
    ("cracks broken", "broken", lambda: Cracks(1, broken=1.0)),
    ("block area", "area", lambda: BlockCracks(1, area=2.0)),
    ("path width", "width_m", lambda: Paths(1, LINE, width_m=0.0)),
    ("path line", "polylines", lambda: Paths(1, (((0.0, 0.0),),))),
    ("path none", "polylines", lambda: Paths(1, ())),
    ("stripes", "width_m", lambda: Stripes(1, width_m=-1.0)),
    ("wear", "wear", lambda: Markings((Segment((0, 0), (1, 0)),), wear=1.5)),
    ("no strokes", "strokes", lambda: Markings(())),
    ("segment width", "width_m", lambda: Markings((Segment((0, 0), (1, 0), 0.0),))),
    ("segment ends", "end", lambda: Markings((Segment((1, 1), (1, 1)),))),
    ("segment nan", "start", lambda: Markings((Segment((np.nan, 1), (1, 1)),))),
    ("polyline", "points", lambda: Markings((Polyline(((0, 0),)),))),
    ("arc radius", "radius_m", lambda: Markings((Arc((0, 0), 0.01),))),
    ("arc sweep", "sweep_deg", lambda: Markings((Arc((0, 0), 1.0, sweep_deg=0.0),))),
    ("outline", "length_m", lambda: Markings((RectangleOutline((0, 0), 0.05, 1.0),))),
    ("arrow head", "length_m", lambda: Markings((Arrow((0, 0), length_m=0.5),))),
    ("arrow width", "head_width_m", lambda: Markings((Arrow((0, 0), head_width_m=0.1),))),
    ("arrow heading", "heading_deg", lambda: Markings((Arrow((0, 0), heading_deg=np.nan),))),
    ("crossing", "span_m", lambda: Markings((Crossing((0, 0), span_m=0.2),))),
    ("polygon", "polygon", lambda: InsidePolygon(((0, 0), (1, 0)))),
    ("near edge", "distance_m", lambda: NearEdge(((0, 0), (1, 0), (0, 1)), 0.0)),
    ("near line", "distance_m", lambda: NearPolyline(LINE, -1.0)),
    ("footprint", "length_m", lambda: Footprint((0, 0), 0.0, 1.0)),
    ("footprints", "distance_m", lambda: NearFootprints((), -1.0)),
    ("product", "fields", lambda: Product(())),
    ("union", "fields", lambda: Union(())),
    ("scale", "factor", lambda: Scale(Uniform(0.5), -1.0)),
    ("layers shape", "coverages", lambda: layer_weights([0.5])),
    ("layers range", "coverages", lambda: layer_weights([[1.5]])),
    ("blend k", "k", lambda: blend_weights(POINTS, 0, 1)),
    ("blend shares", "shares", lambda: blend_weights(POINTS, 2, 1, shares=(0.5, 0.6))),
    ("blend sharpness", "sharpness", lambda: blend_weights(POINTS, 2, 1, sharpness=-1.0)),
]


@pytest.mark.parametrize(("name", "parameter", "call"), CASES, ids=[case[0] for case in CASES])
def test_g_invalid_parameter_is_named(
    name: str, parameter: str, call: Callable[[], object]
) -> None:
    with pytest.raises(InvalidSurfaceParameterError) as caught:
        call()
    error = caught.value
    assert error.parameter == parameter
    assert error.details == {"parameter": parameter}
    assert str(error).startswith(f"{parameter}: ")
    assert "must" in str(error) or "give" in str(error) or "rectangle or irregular" in str(error)


def test_g_errors_belong_to_the_orss_family() -> None:
    assert issubclass(InvalidSurfaceParameterError, SurfaceError)
    assert issubclass(SurfaceError, OrssError)
    assert issubclass(SurfaceError, ValueError)


@pytest.mark.parametrize("function_scales", [(3.0, 1e-9), (10_000.0, 0.005), (2.000002, 2e-6)])
def test_scales_too_far_apart_are_refused(function_scales: tuple[float, ...]) -> None:
    """Scales more than 1e6 to 1 rounded to a ratio of 0 in the distribution table, which
    divided by zero. They are refused, whichever core is in use."""
    with pytest.raises(InvalidSurfaceParameterError, match=r"scales_m.*at most 1e\+06 times"):
        uniform_noise(np.zeros((1, 2)), 1, function_scales)


def test_scales_at_the_ratio_limit_work() -> None:
    """1e6 to 1 is accepted: values in [0, 1], and no warning (warnings fail the tests)."""
    values = uniform_noise(np.array([[0.3, -2.0], [40.0, 7.0]]), 1, (1000.0, 0.001))
    assert np.all((values >= 0.0) & (values <= 1.0))


def test_a_document_with_scales_too_far_apart_names_the_field() -> None:
    with pytest.raises(ValidationError) as caught:
        Brightness(cv=0.1, scales_m=(10_000.0, 0.005))
    (error,) = caught.value.errors()
    assert error["loc"] == ("scales_m",)
    assert "at most 1e+06 times" in error["msg"]
