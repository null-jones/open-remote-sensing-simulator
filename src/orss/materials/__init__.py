"""Materials: material packs built from OpenSpecLib spectral libraries.

A *material pack* is a set of measured spectra selected from OpenSpecLib Format v1
collection files by quantity, measurement geometry, wavelength coverage and licence,
brought onto one spectral grid, grouped into material classes, and carrying each
spectrum's licence, citation and processing record. The renderer draws spectra from it by
class. BRDF models and the USD material schema are later work packages.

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
    view = pack.for_run(run_grid, band_set, leave_out_nm=opaque_water_vapour_ranges_nm())
    view.skipped_by_class, view.composition  # what was skipped and why; class make-up by dataset
    sampler = view.sampler(numpy.random.SeedSequence(seed))  # hierarchical, one stream per class
    sampler.draw("vegetation", 10)

Rules, thresholds and their justification: ``docs/physics/materials.md``.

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
* ``COMMERCIAL_REDISTRIBUTABLE``: the default :class:`LicencePolicy`.
* ``ANY_STATED``: the :class:`LicencePolicy` that admits every stated licence.

Errors (all derive from :class:`MaterialError`): :class:`CollectionFormatError`,
:class:`UnsupportedFormatVersionError`, :class:`DuplicateCollectionError`,
:class:`UnusableAxisError`, :class:`InvalidSelectionError`, :class:`MaterialPackFormatError`,
:class:`PackExistsError`, :class:`PackVersionError`, :class:`PackLimitError`,
:class:`PackLicenceError`, :class:`PackWriteError`, :class:`UnknownMaterialClassError`,
:class:`UnknownSpectrumError`, :class:`InvalidRunRequestError`, :class:`SamplingError`,
:class:`MixedScaleError`.
"""

from orss.errors import (
    CollectionFormatError,
    DuplicateCollectionError,
    InvalidRunRequestError,
    InvalidSelectionError,
    MaterialError,
    MaterialPackFormatError,
    MixedScaleError,
    PackExistsError,
    PackLicenceError,
    PackLimitError,
    PackVersionError,
    PackWriteError,
    SamplingError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
    UnsupportedFormatVersionError,
    UnusableAxisError,
)
from orss.materials.build import build_pack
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
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode
from orss.materials.runview import (
    OPAQUE_WATER_VAPOUR_NM,
    FillPolicy,
    RunView,
    SkippedSpectrum,
    opaque_water_vapour_ranges_nm,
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
    Selection,
)
from orss.materials.tiers import (
    SCALES,
    TIERS,
    ReflectanceTier,
    measurement_scale,
    reflectance_tier,
    tier_info,
)

__all__ = [
    "ALBEDO_GEOMETRIES",
    "ANY_STATED",
    "COMMERCIAL_REDISTRIBUTABLE",
    "DEFAULT_GEOMETRIES",
    "DEFAULT_PACK_LIMITS",
    "OPAQUE_WATER_VAPOUR_NM",
    "REFLECTANCE_FACTOR_GEOMETRIES",
    "SCALES",
    "SELECTABLE_QUANTITIES",
    "TIERS",
    "TIGHT_PACK_LIMITS",
    "ClassRule",
    "ClassSampler",
    "CollectionFile",
    "CollectionFormatError",
    "DuplicateCollectionError",
    "Exclusion",
    "ExclusionReport",
    "FillPolicy",
    "InvalidRunRequestError",
    "InvalidSelectionError",
    "LicenceDecision",
    "LicenceOutcome",
    "LicencePolicy",
    "MaterialError",
    "MaterialPack",
    "MaterialPackFormatError",
    "MixedScaleError",
    "PackExistsError",
    "PackLicenceError",
    "PackLimitError",
    "PackLimits",
    "PackSpectrum",
    "PackVersionError",
    "PackWriteError",
    "ProcessingOptions",
    "ReasonCode",
    "ReflectanceTier",
    "RunView",
    "SamplingError",
    "SamplingMode",
    "SamplingOptions",
    "Selection",
    "SkippedSpectrum",
    "SourceRow",
    "SpectrumRecord",
    "UnknownMaterialClassError",
    "UnknownSpectrumError",
    "UnsupportedFormatVersionError",
    "UnusableAxisError",
    "build_pack",
    "class_generator",
    "measurement_scale",
    "opaque_water_vapour_ranges_nm",
    "open_collection",
    "reflectance_tier",
    "selection_probabilities",
    "tier_info",
]
