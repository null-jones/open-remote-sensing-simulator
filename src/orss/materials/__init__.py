"""Materials: material packs built from OpenSpecLib spectral libraries.

A *material pack* is a set of measured spectra selected from OpenSpecLib Format v1
collection files by quantity, measurement geometry, wavelength coverage and licence,
brought onto one spectral grid, grouped into material classes, and carrying each
spectrum's licence, citation and processing record. The renderer draws spectra from it by
class. BRDF models and the USD material schema are later work packages.

The starter pack (about 30 hand-checked classes) is one call::

    pack = starter_pack("data/openspeclib/v0.3.0")  # or set ORSS_OPENSPECLIB_DIR
    load_taxonomy().classes  # every class of the taxonomy

Public API::

    pack = build_pack(paths, SpectralGrid.regular(400, 2500, 5))
    pack.save("pack.parquet")
    pack = MaterialPack.load("pack.parquet")
    pack.classes
    pack.members("vegetation")
    pack.get(spectrum_id)
    pack.sample_uniform(
        "vegetation", numpy.random.default_rng(seed)
    )  # uniform, over the whole pack
    pack.render_ready()  # values in [0, 1], no NaN: spectra measured over the whole pack range
    pack.exclusions  # every rejected spectrum with a reason code

    # What a run uses: spectra measured over every wavelength the run needs, on its grid.
    view = pack.for_run(run_grid, band_set, leave_out_nm=OPAQUE_WATER_VAPOUR_NM)
    view.skipped_by_class, view.composition  # what was skipped and why; class make-up by dataset
    sampler = view.sampler(
        numpy.random.SeedSequence(seed),  # hierarchical, one stream per class
        options_by_class={  # options per class (and per draw: draw(name, n, options=...))
            "vegetation": SamplingOptions(scale="canopy"),
            "soil": SamplingOptions(scale="sample"),
        },
    )
    sampler.draw("vegetation", 10)  # ViewSpectrum: values on the run grid, run-grid has_missing

    # Services build packs from JSON (a BuildRequest, with a JSON Schema):
    pack = build_pack(paths, grid, request={"selection": {"categories": ["soil"]}})

Rules, thresholds and their justification: ``docs/science/physics/materials.md``.

Constants:

* ``ALBEDO_GEOMETRIES``: geometries whose reflectance is an albedo (directional-hemispherical,
  bihemispherical).
* ``REFLECTANCE_FACTOR_GEOMETRIES``: geometries whose reflectance is a reflectance factor, which
  can exceed 1 (biconical, hemispherical-conical, hemispherical-directional, bidirectional).
* ``DEFAULT_GEOMETRIES``: the geometries a default :class:`Selection` admits.
* ``SELECTABLE_QUANTITIES``: the quantities a pack can hold (reflectance, transmittance,
  emissivity).
* ``DEFAULT_PACK_LIMITS``, ``TIGHT_PACK_LIMITS``: the :class:`PackLimits` a loaded file is
  checked against (``MaterialPack.load(path, limits=...)``).
* ``OPAQUE_WATER_VAPOUR_NM``: the two water-vapour absorption ranges to leave out of a run's
  needs, 1340 to 1460 nm and 1790 to 1960 nm.
* ``TIERS``, ``SCALES``: the reflectance tiers A to D with their expected Lambertian error, and
  the measurement scales ``sample``, ``canopy`` and ``unknown``.
* ``BUILD_REQUEST_SCHEMA_VERSION``: the ``schema_version`` of a :class:`BuildRequest` (a pack
  build described as JSON; ``build_request_json_schema()`` is its JSON Schema and
  ``parse_build_request()`` checks one, naming the field path of every problem).
* ``ProgressCallback``: the type of the optional ``progress(stage, done, total)`` argument of
  ``MaterialPack.load`` and ``MaterialPack.for_run``.
* ``load_taxonomy``, ``load_class_rules``, ``load_starter_definition``: the shipped data, read
  once (cached).
* ``PLAUSIBILITY_TESTS``: the named physical tests of the starter classes.
* ``COMMERCIAL_REDISTRIBUTABLE``: the default :class:`LicencePolicy`.
* ``ANY_STATED``: the :class:`LicencePolicy` that admits every stated licence.
* :func:`lacks_water_bands`: True for a spectrum with no data in both water-vapour bands, the
  signature of sunlight.
* ``ATTRIBUTION_RULES``: the :class:`AttributionRule` of each licence whose spectra oblige a pack
  to carry a citation or notice (the ECOSTRESS terms, MPL-2.0); every pack records the ones that
  apply in its ``attributions`` (:func:`required_attributions`).

Errors (all derive from :class:`MaterialError`): :class:`CollectionFormatError`,
:class:`PackNotFoundError` (also a ``FileNotFoundError``), :class:`PackIntegrityError`,
:class:`InvalidBuildRequestError`,
:class:`UnsupportedFormatVersionError`, :class:`DuplicateCollectionError`,
:class:`UnusableAxisError`, :class:`InvalidSelectionError`, :class:`MaterialPackFormatError`,
:class:`PackExistsError`, :class:`PackVersionError`, :class:`PackLimitError`,
:class:`PackLicenceError`, :class:`PackWriteError`, :class:`UnknownMaterialClassError`,
:class:`UnknownSpectrumError`, :class:`InvalidRunRequestError`, :class:`SamplingError`,
:class:`MixedScaleError`.

**Data files.** The default pack also comes as files by source group, :data:`SPECTRA_FILES`,
and :data:`LEAVES_FILE` for the leaf transmittances: :func:`load_pack_folder` reads those that
are there as one pack (:func:`merge_packs`), and :func:`absent_classes` and
:func:`absent_note` say what a missing file takes away.
"""

from orss.errors import (
    CollectionFormatError,
    DuplicateCollectionError,
    InvalidBuildRequestError,
    InvalidRunRequestError,
    InvalidSelectionError,
    MaterialError,
    MaterialPackFormatError,
    MixedScaleError,
    PackExistsError,
    PackIntegrityError,
    PackLicenceError,
    PackLimitError,
    PackNotFoundError,
    PackVersionError,
    PackWriteError,
    SamplingError,
    StarterPackDataError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
    UnsupportedFormatVersionError,
    UnusableAxisError,
)
from orss.materials._build_entry import build_pack
from orss.materials._progress import ProgressCallback
from orss.materials.attributions import (
    ATTRIBUTION_RULES,
    AttributionRule,
    required_attributions,
)
from orss.materials.bridging import BridgedRange, GapBridge
from orss.materials.collection import CollectionFile, SourceRow, open_collection
from orss.materials.licence import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    LicenceDecision,
    LicenceOutcome,
    LicencePolicy,
)
from orss.materials.pack import (
    DEFAULT_PACK_LIMITS,
    TIGHT_PACK_LIMITS,
    MaterialPack,
    PackLimits,
    PackSpectrum,
    SpectrumRecord,
)
from orss.materials.parts import (
    LEAVES_FILE,
    SPECTRA_FILES,
    absent_classes,
    absent_note,
    load_pack_folder,
    merge_packs,
)
from orss.materials.plausibility import (
    PLAUSIBILITY_TESTS,
    PlausibilityTest,
    band_depth,
    check_leaf_pair,
    check_plausibility,
)
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode
from orss.materials.request import (
    BUILD_REQUEST_SCHEMA_VERSION,
    BuildArguments,
    BuildRequest,
    ClassCriteriaRequest,
    ClassRuleRequest,
    ProcessingRequest,
    SelectionRequest,
    build_request_json_schema,
    parse_build_request,
)
from orss.materials.runview import (
    OPAQUE_WATER_VAPOUR_NM,
    FillPolicy,
    RunView,
    SkippedSpectrum,
    SkipReason,
    ViewSpectrum,
)
from orss.materials.sampling import (
    ClassSampler,
    SamplingMode,
    SamplingOptions,
    class_generator,
    selection_probabilities,
)
from orss.materials.selection import (
    ALBEDO_GEOMETRIES,
    DEFAULT_GEOMETRIES,
    REFLECTANCE_FACTOR_GEOMETRIES,
    SELECTABLE_QUANTITIES,
    ClassRule,
    ProcessingOptions,
    RuleCriteria,
    Selection,
    SpectrumFacts,
    assign_class,
)
from orss.materials.starter import (
    CoverageRule,
    StarterClass,
    StarterDefinition,
    load_starter_definition,
    starter_pack,
    starter_transmittance_pack,
)
from orss.materials.taxonomy import (
    MaterialClass,
    Taxonomy,
    load_class_rules,
    load_taxonomy,
)
from orss.materials.tiers import (
    SCALES,
    TIERS,
    ReflectanceTier,
    is_laboratory_measurement,
    lacks_water_bands,
    measurement_scale,
    reflectance_tier,
    tier_info,
)

__all__ = [
    "ALBEDO_GEOMETRIES",
    "ANY_STATED",
    "ATTRIBUTION_RULES",
    "BUILD_REQUEST_SCHEMA_VERSION",
    "COMMERCIAL_REDISTRIBUTABLE",
    "DEFAULT_GEOMETRIES",
    "DEFAULT_PACK_LIMITS",
    "LEAVES_FILE",
    "OPAQUE_WATER_VAPOUR_NM",
    "PLAUSIBILITY_TESTS",
    "REFLECTANCE_FACTOR_GEOMETRIES",
    "SCALES",
    "SELECTABLE_QUANTITIES",
    "SPECTRA_FILES",
    "TIERS",
    "TIGHT_PACK_LIMITS",
    "AttributionRule",
    "BridgedRange",
    "BuildArguments",
    "BuildRequest",
    "ClassCriteriaRequest",
    "ClassRule",
    "ClassRuleRequest",
    "ClassSampler",
    "CollectionFile",
    "CollectionFormatError",
    "CoverageRule",
    "DuplicateCollectionError",
    "Exclusion",
    "ExclusionReport",
    "FillPolicy",
    "GapBridge",
    "InvalidBuildRequestError",
    "InvalidRunRequestError",
    "InvalidSelectionError",
    "LicenceDecision",
    "LicenceOutcome",
    "LicencePolicy",
    "MaterialClass",
    "MaterialError",
    "MaterialPack",
    "MaterialPackFormatError",
    "MixedScaleError",
    "PackExistsError",
    "PackIntegrityError",
    "PackLicenceError",
    "PackLimitError",
    "PackLimits",
    "PackNotFoundError",
    "PackSpectrum",
    "PackVersionError",
    "PackWriteError",
    "PlausibilityTest",
    "ProcessingOptions",
    "ProcessingRequest",
    "ProgressCallback",
    "ReasonCode",
    "ReflectanceTier",
    "RuleCriteria",
    "RunView",
    "SamplingError",
    "SamplingMode",
    "SamplingOptions",
    "Selection",
    "SelectionRequest",
    "SkipReason",
    "SkippedSpectrum",
    "SourceRow",
    "SpectrumFacts",
    "SpectrumRecord",
    "StarterClass",
    "StarterDefinition",
    "StarterPackDataError",
    "Taxonomy",
    "UnknownMaterialClassError",
    "UnknownSpectrumError",
    "UnsupportedFormatVersionError",
    "UnusableAxisError",
    "ViewSpectrum",
    "absent_classes",
    "absent_note",
    "assign_class",
    "band_depth",
    "build_pack",
    "build_request_json_schema",
    "check_leaf_pair",
    "check_plausibility",
    "class_generator",
    "is_laboratory_measurement",
    "lacks_water_bands",
    "load_class_rules",
    "load_pack_folder",
    "load_starter_definition",
    "load_taxonomy",
    "measurement_scale",
    "merge_packs",
    "open_collection",
    "parse_build_request",
    "reflectance_tier",
    "required_attributions",
    "selection_probabilities",
    "starter_pack",
    "starter_transmittance_pack",
    "tier_info",
]
