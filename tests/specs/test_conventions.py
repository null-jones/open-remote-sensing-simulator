"""Conventions every spec model follows (WP-1.2 AC1).

Walks every model reachable from the four documents, so a new model or field that breaks a
convention fails here.
"""

import subprocess
import sys
import types
import typing
from typing import Annotated, Any, get_args, get_origin

import pytest
from pydantic import BaseModel

from orss.services.specs.documents import SPEC_MODELS
from orss.specs.base import SpecModel

# Numeric fields whose quantity has no unit. Everything else numeric must end in a unit suffix.
DIMENSIONLESS = {
    "value",  # fraction 0-1
    "factor",  # ratio of reflectances
    "from_rank",  # fraction 0-1 (WP-1.13p-3)
    "to_rank",  # fraction 0-1
    "roughness",  # GGX alpha (WP-1.15d)
    "normal_reflectance",  # fraction (CR-1)
    "values",  # fractions 0-1
    "quantum_efficiency",  # fraction 0-1
    "transmission",  # fraction 0-1
    "aod_550nm",  # optical depth
    "aod",  # optical depth
    "angstrom_exponent",
    "single_scattering_albedo",  # fraction 0-1
    "asymmetry_parameter",
    "scale",  # ratio
    "max_change",  # largest relative change of a reflectance (WP-1.13h)
    "order",  # super-Gaussian exponent
    "relative_response",  # relative, peak 1 by convention
    "bit_depth",
    "minerals_backscatter_fraction",  # share of the scattering, 0-1 (WP-8.5a)
    "shadow_splits",  # a count of ways
    "max_triangles",  # count
    "nodata",  # the sentinel as written in an elevation file, in the file's own values
    "prnu_relative_std",  # relative standard deviation of a gain (WP-1.6a)
    "drnu_relative_std",  # relative standard deviation of a rate factor (WP-1.6a)
    "pattern_seed",  # which specimen of a sensor (WP-2.15d)
    "options",  # importer options by name; the name of each carries its unit (WP-2.10c2)
    "columns",
    "rows",
    "instance_id",
    # a facade (WP-2.10e): counts and edge numbers; a door is [edge, metres along it]
    "storeys",
    "doors",
    "blank",
    "glass",
    "samples_per_pixel",
    "across_track",  # modulation transfer, 0-1 (WP-1.7d)
    "along_track",  # modulation transfer, 0-1 (WP-1.7d)
    "mtf_tolerance",  # difference of two modulation transfers (WP-1.7d)
    "seed",
    "schema_version",
    "count",  # copies of a scatter
    "weight",  # relative frequency
    "aisle_every_rows",  # a count of rows
    "empty_fraction",  # fraction 0-1
    "contrast",  # fraction 0-1
    "vary",  # fraction 0-1
    "spread",  # in units of a noise value
    # layered surfaces (WP-1.13c): fractions of area or of length, and ratios
    "amount",
    "area_fraction",
    "aspect_min",
    "branching",
    "broken",
    "core",
    "coverage",
    "cv",  # coefficient of variation
    "droplets",  # a count
    "irregularity",
    "paint_left",
    "patchiness",
    "random_fraction",
    "share",
    "sharpness",
    "softness",
    "strength",
    "wear",
    # a ramp (WP-1.13p-1): a ratio, a factor, and places on a scale from 0 to 1
    "mix",
    "stretch",
    "from_place",
    "to_place",
    # the dataset document (WP-2.7): shares and ratios, counts, the two recipes' samples, the
    # splits' scenes per block, and a range's ends, whose unit the field holding it names
    "aod_550nm_median",
    "aod_550nm_sigma_ln",
    "continental_share",
    "urban_share",
    "maritime_share",
    "empty_share",
    "uk_share",
    "ship_share",
    "quay_share",
    "offset_share",
    "f_number",
    "min",
    "max",
    "car_park",
    "lawn",
    "terminal",
    "train",
    "val",
    "test",
    "test_assets",
    "year",
    "snr",  # signal over noise (CR-7)
    "fixed_share",  # fraction 0-1 (CR-7)
    "dn_per_unit_reflectance",  # digital numbers per unit of a fraction (CR-7)
}
UNIT_SUFFIXES = (
    "_per_ha",  # per hectare (scatter density)
    "_per_m2",
    "_per_m",  # per metre: an absorption coefficient (WP-8.5a)
    "_mg_l",  # concentration in mg/L (WP-8.5a)
    "_mg_m3",  # concentration in mg/m3 (WP-8.5a)
    "_percent",
    "_deg",
    "_nm",
    "_m",
    "_mm",
    "_um",
    "_cm",
    "_s",
    "_du",
    "_hpa",
    "_au",
    "_electrons",
    "_electrons_per_s",
    "_electrons_per_dn",
    "_dn",  # digital numbers (WP-1.6a: bias_dn)
    "_px",  # detector pixels: the natural unit of a blur on the detector (WP-1.7d)
)


def leaves(tp: Any) -> list[Any]:
    """The concrete types inside an annotation (through Annotated, unions and containers)."""
    origin = get_origin(tp)
    if origin is Annotated:
        return leaves(get_args(tp)[0])
    if origin in (typing.Union, types.UnionType, tuple, list, dict):
        return [leaf for arg in get_args(tp) if arg is not Ellipsis for leaf in leaves(arg)]
    if origin is typing.Literal:
        return [type(a) for a in get_args(tp)]
    return [tp]


def all_models() -> set[type[BaseModel]]:
    seen: set[type[BaseModel]] = set()
    stack: list[type[BaseModel]] = list(SPEC_MODELS.values())
    while stack:
        model = stack.pop()
        if model in seen:
            continue
        seen.add(model)
        for field in model.model_fields.values():
            stack.extend(
                t
                for t in leaves(field.annotation)
                if isinstance(t, type) and issubclass(t, BaseModel)
            )
    return seen


def union_members() -> set[type[BaseModel]]:
    """Models that are a member of a union with at least two models."""
    members: set[type[BaseModel]] = set()

    def visit(tp: Any) -> None:
        if get_origin(tp) is Annotated:
            visit(get_args(tp)[0])
            return
        if get_origin(tp) in (typing.Union, types.UnionType):
            inner = [get_args(a)[0] if get_origin(a) is Annotated else a for a in get_args(tp)]
            models = [m for m in inner if isinstance(m, type) and issubclass(m, BaseModel)]
            if len(models) >= 2:
                members.update(models)
        for arg in get_args(tp):
            visit(arg)

    for model in all_models():
        for field in model.model_fields.values():
            visit(field.annotation)
    return members


MODELS = sorted(all_models(), key=lambda m: m.__name__)
UNION_MEMBERS = union_members()


def test_walk_finds_the_models() -> None:
    """WP-1.2 AC1: the walk reaches nested models (sanity check of this test module)."""
    names = {m.__name__ for m in MODELS}
    assert {
        "SceneSpec",
        "Transform",
        "ListedBand",
        "Detector",
        "StandardProfileAtmosphere",
        "RegularGrid",
        "SuperGaussianShape",
    } <= names
    assert {m.__name__ for m in UNION_MEMBERS} >= {
        "SunAngles",
        "Box",
        "GaussianShape",
        "BandList",
        "NoAtmosphere",
    }


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_model_config(model: type[BaseModel]) -> None:
    """WP-1.2 AC1: every model is a frozen SpecModel with extra="forbid" and no NaN/inf."""
    assert issubclass(model, SpecModel)
    assert model.model_config.get("extra") == "forbid"
    assert model.model_config.get("frozen") is True
    assert model.model_config.get("allow_inf_nan") is False
    assert model.__doc__


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_fields_have_descriptions_and_units(model: type[BaseModel]) -> None:
    """WP-1.2 AC1: every field is described, and numeric field names carry their unit."""
    for name, field in model.model_fields.items():
        assert field.description, f"{model.__name__}.{name} has no description"
        numeric = any(t in (int, float) for t in leaves(field.annotation))
        if numeric and name not in DIMENSIONLESS:
            assert name.endswith(UNIT_SUFFIXES), f"{model.__name__}.{name} has no unit suffix"


@pytest.mark.parametrize(("kind", "model"), SPEC_MODELS.items())
def test_documents_have_kind_and_schema_version(kind: str, model: type[BaseModel]) -> None:
    """WP-1.2 AC1: each document has a required literal kind and schema_version."""
    fields = model.model_fields
    assert list(fields)[:3] == ["kind", "schema_version", "metadata"]
    assert fields["kind"].is_required()
    assert fields["schema_version"].is_required()
    assert get_args(fields["kind"].annotation) == (kind,)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_type_tags(model: type[BaseModel]) -> None:
    """WP-1.2 AC1: a 'type' tag is required in multi-variant unions and defaulted elsewhere."""
    if "type" not in model.model_fields:
        return
    field = model.model_fields["type"]
    assert get_origin(field.annotation) is typing.Literal
    # flat ground and a constant depth are the default members of their unions, so that
    # ``ground`` and ``water.bottom.depth`` may leave ``type`` out
    if model in UNION_MEMBERS and model.__name__ not in ("FlatGround", "ConstantDepth"):
        assert field.is_required(), f"{model.__name__}.type must be required in its union"
    else:
        assert not field.is_required(), f"{model.__name__}.type should default (single variant)"


def test_spec_foundation_imports_nothing_heavy() -> None:
    """WP-1.2: orss.specs imports pydantic but no service, core, YAML, numpy or scipy module."""
    code = (
        "import sys, orss.specs.base, orss.specs.issues, orss.scene.spec, orss.instrument.spec, "
        "orss.atmosphere.spec\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'scipy', 'yaml') "
        "or m.startswith(('orss.services', 'orss.core')))\n"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
