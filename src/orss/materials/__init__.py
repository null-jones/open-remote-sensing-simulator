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
    pack.sample("vegetation", numpy.random.default_rng(seed))
    pack.render_ready()  # values in [0, 1], no NaN
    pack.exclusions  # every rejected spectrum with a reason code

Rules, thresholds and their justification: ``docs/physics/materials.md``.

Constants:

* ``ALBEDO_GEOMETRIES``: geometries whose reflectance is an albedo (directional-hemispherical,
  bihemispherical).
* ``REFLECTANCE_FACTOR_GEOMETRIES``: geometries whose reflectance is a reflectance factor, which
  can exceed 1 (biconical, hemispherical-conical, hemispherical-directional, bidirectional).
* ``DEFAULT_GEOMETRIES``: the geometries a default :class:`Selection` admits.
* ``SELECTABLE_QUANTITIES``: the quantities a pack can hold (reflectance, transmittance,
  emissivity).
* ``COMMERCIAL_REDISTRIBUTABLE``: the default :class:`LicencePolicy`.
* ``ANY_STATED``: the :class:`LicencePolicy` that admits every stated licence.

Errors (all derive from :class:`MaterialError`): :class:`CollectionFormatError`,
:class:`UnsupportedFormatVersionError`, :class:`DuplicateCollectionError`,
:class:`UnusableAxisError`, :class:`InvalidSelectionError`, :class:`MaterialPackFormatError`,
:class:`PackExistsError`, :class:`UnknownMaterialClassError`, :class:`UnknownSpectrumError`.
"""

from orss.errors import (
    CollectionFormatError,
    DuplicateCollectionError,
    InvalidSelectionError,
    MaterialError,
    MaterialPackFormatError,
    PackExistsError,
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
from orss.materials.pack import MaterialPack, PackSpectrum, SpectrumRecord
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode
from orss.materials.selection import (
    ALBEDO_GEOMETRIES,
    DEFAULT_GEOMETRIES,
    REFLECTANCE_FACTOR_GEOMETRIES,
    SELECTABLE_QUANTITIES,
    ClassRule,
    ProcessingOptions,
    Selection,
)

__all__ = [
    "ALBEDO_GEOMETRIES",
    "ANY_STATED",
    "COMMERCIAL_REDISTRIBUTABLE",
    "DEFAULT_GEOMETRIES",
    "REFLECTANCE_FACTOR_GEOMETRIES",
    "SELECTABLE_QUANTITIES",
    "ClassRule",
    "CollectionFile",
    "CollectionFormatError",
    "DuplicateCollectionError",
    "Exclusion",
    "ExclusionReport",
    "InvalidSelectionError",
    "LicenceDecision",
    "LicenceOutcome",
    "LicencePolicy",
    "MaterialError",
    "MaterialPack",
    "MaterialPackFormatError",
    "PackExistsError",
    "PackSpectrum",
    "ProcessingOptions",
    "ReasonCode",
    "Selection",
    "SourceRow",
    "SpectrumRecord",
    "UnknownMaterialClassError",
    "UnknownSpectrumError",
    "UnsupportedFormatVersionError",
    "UnusableAxisError",
    "build_pack",
    "open_collection",
]
