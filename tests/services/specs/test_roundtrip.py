"""Property tests: lossless YAML and JSON round trips and canonical dumps (WP-1.2 AC7, AC8).

Hypothesis generates valid documents of every kind. Runs are derandomized and use no example
database, so the suite is deterministic.
"""

from datetime import UTC, datetime
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from orss.services.specs.documents import AnySpec, check_data, dump_text, load_text
from orss.services.specs.schema_export import render_json_schemas

SETTINGS = settings(max_examples=60, derandomize=True, database=None, deadline=None)

BIDI = "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"

ids = st.from_regex(r"\A[a-z][a-z0-9_-]{0,12}\Z")
names = st.text(
    alphabet=st.characters(exclude_categories=("Cc", "Cs"), exclude_characters=BIDI), max_size=40
)
descriptions = st.text(
    alphabet=st.characters(exclude_categories=("Cs",), exclude_characters=BIDI).filter(
        lambda c: c in "\n\t" or not (ord(c) < 32 or 0x7F <= ord(c) < 0xA0)
    ),
    max_size=80,
)
paths = st.lists(st.from_regex(r"\A[A-Za-z0-9_][A-Za-z0-9._-]{0,8}\Z"), min_size=1, max_size=3).map(
    "/".join
)


def floats(
    low: float, high: float, *, exclude_low: bool = False, exclude_high: bool = False
) -> st.SearchStrategy[float]:
    return st.floats(low, high, exclude_min=exclude_low, exclude_max=exclude_high, allow_nan=False)


def numbers(low: float, high: float, **kwargs: bool) -> st.SearchStrategy[float | int]:
    """Floats or (where they fit) integers, as people write them."""
    ints = st.integers(int(low) + 1, int(high) - 1) if high - low > 2 else st.nothing()
    return st.one_of(floats(low, high, **kwargs), ints)


metadata = st.fixed_dictionaries(
    {},
    optional={
        "name": names,
        "description": descriptions,
        "references": st.lists(descriptions, max_size=3),
    },
)


# --------------------------------------------------------------------------- scenes


@st.composite
def tabulated(draw: st.DrawFn) -> dict[str, Any]:
    wavelengths = sorted(draw(st.sets(floats(1, 100_000), min_size=2, max_size=8)))
    values = draw(st.lists(floats(0, 1), min_size=len(wavelengths), max_size=len(wavelengths)))
    return {"type": "tabulated", "wavelength_nm": wavelengths, "reflectance": values}


reflectances = st.one_of(
    st.builds(lambda r: {"type": "constant", "reflectance": r}, numbers(0, 1)),
    st.builds(
        lambda s: {"type": "library", "spectrum_id": s},
        st.from_regex(r"\A[A-Za-z0-9][!-~]{0,30}\Z"),
    ),
    tabulated(),
)
materials_st = st.fixed_dictionaries(
    {"reflectance": reflectances}, optional={"brdf": st.just({"type": "lambertian"})}
)
lengths = numbers(0, 1e6, exclude_low=True)
geometries = st.one_of(
    st.builds(lambda s: {"type": "box", "size_m": s}, st.lists(lengths, min_size=3, max_size=3)),
    st.builds(lambda s: {"type": "plane", "size_m": s}, st.lists(lengths, min_size=2, max_size=2)),
    st.builds(lambda r: {"type": "sphere", "radius_m": r}, lengths),
    st.builds(lambda r, h: {"type": "cylinder", "radius_m": r, "height_m": h}, lengths, lengths),
    st.builds(
        lambda p, e: {"type": "mesh", "path": p + e},
        paths,
        st.sampled_from([".obj", ".ply", ".glb", ".gltf", ".OBJ"]),
    ),
)
transforms = st.fixed_dictionaries(
    {},
    optional={
        "translation_m": st.lists(numbers(-1e6, 1e6), min_size=3, max_size=3),
        "rotation_deg": st.lists(numbers(-360, 360), min_size=3, max_size=3),
        "scale": st.lists(numbers(0, 1e6, exclude_low=True), min_size=3, max_size=3),
    },
)
times = st.datetimes(
    min_value=datetime(1900, 1, 1), max_value=datetime(2200, 1, 1), timezones=st.just(UTC)
).map(lambda t: t.isoformat().replace("+00:00", "Z"))


@st.composite
def scenes(draw: st.DrawFn) -> dict[str, Any]:
    material_ids = draw(st.lists(ids, min_size=1, max_size=4, unique=True))
    materials = {m: draw(materials_st) for m in material_ids}
    object_ids = draw(st.lists(ids, max_size=4, unique=True))
    instance_ids = draw(
        st.lists(
            st.integers(1, 2**31 - 1),
            min_size=len(object_ids),
            max_size=len(object_ids),
            unique=True,
        )
    )
    objects = []
    for object_id, instance in zip(object_ids, instance_ids, strict=True):
        item = {
            "id": object_id,
            "geometry": draw(geometries),
            "material": draw(st.sampled_from(material_ids)),
            "semantic_class": draw(ids),
            "instance_id": instance,
        }
        if draw(st.booleans()):
            item["transform"] = draw(transforms)
        objects.append(item)
    doc: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "metadata": draw(metadata),
        "ground": {"material": draw(st.sampled_from(material_ids))},
        "objects": objects,
        "materials": materials,
    }
    if draw(st.booleans()):
        doc["sun"] = {
            "type": "angles",
            "solar_zenith_deg": draw(numbers(0, 90)),
            "solar_azimuth_deg": draw(numbers(0, 360, exclude_high=True)),
        }
    else:
        doc["sun"] = {"type": "time", "time_utc": draw(times)}
    if doc["sun"]["type"] == "time" or draw(st.booleans()):
        doc["origin"] = {
            "latitude_deg": draw(numbers(-90, 90)),
            "longitude_deg": draw(numbers(-180, 180)),
            "height_m": draw(numbers(-1000, 10000)),
        }
    return doc


# --------------------------------------------------------------------------- sensors


@st.composite
def sensors(draw: st.DrawFn) -> dict[str, Any]:
    kind = draw(st.sampled_from(["list", "regular", "response_file"]))
    if kind == "list":
        band_ids = draw(st.lists(ids, min_size=1, max_size=6, unique=True))
        bands: dict[str, Any] = {
            "type": "list",
            "items": [
                {
                    "id": b,
                    "center_nm": draw(numbers(100, 100_000)),
                    "fwhm_nm": draw(numbers(0, 10_000, exclude_low=True)),
                }
                | ({"name": draw(names)} if draw(st.booleans()) else {})
                for b in band_ids
            ],
        }
    elif kind == "regular":
        start = draw(floats(100, 2000))
        step = draw(floats(1, 50))
        count = draw(st.integers(1, 200))
        bands = {
            "type": "regular",
            "start_nm": start,
            "stop_nm": start + step * count,
            "step_nm": step,
            "fwhm_nm": draw(floats(0.5, 100)),
        }
    else:
        bands = {"type": "response_file", "path": draw(paths)}
    if draw(st.booleans()):
        focal = draw(floats(1, 1000))
        camera: dict[str, Any] = {
            "type": "framing",
            "focal_length_mm": focal,
            "pixel_pitch_um": draw(floats(0.5, 100)),
            "columns": draw(st.integers(1, 65_536)),
            "rows": draw(st.integers(1, 65_536)),
        }
        optics = {
            "aperture_diameter_mm": draw(floats(0.1, focal * 2)),
            "transmission": draw(floats(0, 1, exclude_low=True)),
        }
    else:
        gsd = draw(floats(0.1, 100))
        camera = {"type": "gsd", "gsd_m": gsd, "swath_m": gsd * draw(st.integers(1, 5000))}
        optics = {}
    full_well = draw(floats(1000, 1e6))
    detector = draw(
        st.fixed_dictionaries(
            {},
            optional={
                "quantum_efficiency": floats(0, 1, exclude_low=True),
                "integration_time_s": floats(1e-6, 10),
                "read_noise_electrons": floats(0, 100),
                "dark_current_electrons_per_s": floats(0, 1e4),
                "bit_depth": st.integers(1, 32),
                "gain_electrons_per_dn": floats(0.01, 100),
            },
        )
    )
    return {
        "kind": "sensor",
        "schema_version": 0,
        "metadata": draw(metadata),
        "bands": bands,
        "camera": camera,
        "platform": {
            "altitude_m": draw(floats(1, 4e7)),
            "view_zenith_deg": draw(floats(0, 89)),
            "view_azimuth_deg": draw(floats(0, 360, exclude_high=True)),
        },
        "detector": {"full_well_electrons": full_well, **detector},
        "optics": optics,
    }


# --------------------------------------------------------------------------- atmospheres and runs

atmospheres = st.builds(
    lambda meta, model: {
        "kind": "atmosphere",
        "schema_version": 0,
        "metadata": meta,
        "model": model,
    },
    metadata,
    st.one_of(
        st.just({"type": "none"}),
        st.fixed_dictionaries(
            {
                "type": st.just("standard_profile"),
                "profile": st.sampled_from(
                    [
                        "tropical",
                        "midlatitude_summer",
                        "midlatitude_winter",
                        "subarctic_summer",
                        "subarctic_winter",
                        "us_standard_1976",
                    ]
                ),
            },
            optional={
                "aerosol_type": st.sampled_from(["continental", "maritime", "urban", "desert"]),
                "aod_550nm": numbers(0, 5),
                "water_vapour_cm": numbers(0, 10),
                "ozone_du": numbers(0, 1000),
                "surface_pressure_hpa": numbers(300, 1100),
            },
        ),
    ),
)

refs = st.one_of(
    st.builds(lambda p: {"path": p + ".yaml"}, paths), st.builds(lambda i: {"preset": i}, ids)
)


@st.composite
def runs(draw: st.DrawFn) -> dict[str, Any]:
    start = draw(st.integers(100, 2000))
    step = draw(st.sampled_from([0.1, 0.25, 0.5, 1, 2, 5, 10]))
    count = draw(st.integers(1, 5000))
    outputs = draw(
        st.lists(
            st.sampled_from(
                [
                    "radiance",
                    "dn",
                    "toa_reflectance",
                    "surface_reflectance",
                    "material_id",
                    "class_mask",
                    "instance_mask",
                ]
            ),
            min_size=1,
            unique=True,
        )
    )
    return {
        "kind": "run",
        "schema_version": 0,
        "metadata": draw(metadata),
        "scene": {"path": draw(paths) + ".yaml"},
        "sensor": draw(refs),
        "atmosphere": draw(refs),
        "spectral_grid": {
            "type": "regular",
            "start_nm": start,
            "stop_nm": start + step * count,
            "step_nm": step,
        },
        "samples_per_pixel": draw(st.integers(1, 65_536)),
        "seed": draw(st.integers(0, 2**63 - 1)),
        "outputs": outputs,
    }


documents = st.one_of(scenes(), sensors(), atmospheres, runs())


def validated(doc: dict[str, Any]) -> AnySpec:
    result = check_data(doc)
    assert result.spec is not None, [str(i) for i in result.issues]
    return result.spec


# --------------------------------------------------------------------------- properties


@SETTINGS
@given(documents)
def test_yaml_round_trip_is_lossless(doc: dict[str, Any]) -> None:
    """WP-1.2 AC7: load(dump_yaml(spec)) == spec for generated valid documents."""
    spec = validated(doc)
    assert load_text(dump_text(spec, "yaml")) == spec


@SETTINGS
@given(documents)
def test_json_round_trip_is_lossless(doc: dict[str, Any]) -> None:
    """WP-1.2 AC7: load(dump_json(spec)) == spec for generated valid documents."""
    spec = validated(doc)
    assert load_text(dump_text(spec, "json"), text_format="json") == spec


@SETTINGS
@given(documents, st.sampled_from(["yaml", "json"]))
def test_canonical_dump_is_idempotent(doc: dict[str, Any], fmt: str) -> None:
    """WP-1.2 AC7: dump, reload, dump again gives identical text; YAML and JSON agree."""
    spec = validated(doc)
    first = dump_text(spec, fmt)  # type: ignore[arg-type]
    second = dump_text(load_text(first, text_format=fmt), fmt)  # type: ignore[arg-type]
    assert first == second
    assert load_text(dump_text(spec, "yaml")) == load_text(
        dump_text(spec, "json"), text_format="json"
    )


@SETTINGS
@given(documents)
def test_reordered_input_dumps_identically(doc: dict[str, Any]) -> None:
    """WP-1.2 AC7: key order in the input does not change the canonical dump."""
    spec = validated(doc)

    def reverse(node: object) -> object:
        if isinstance(node, dict):
            return {k: reverse(node[k]) for k in reversed(list(node))}
        if isinstance(node, list):
            return [reverse(v) for v in node]
        return node

    assert dump_text(validated(reverse(doc))) == dump_text(spec)  # type: ignore[arg-type]


def test_schema_export_is_deterministic() -> None:
    """WP-1.2 AC8: rendering the schemas twice gives identical text."""
    assert render_json_schemas() == render_json_schemas()
