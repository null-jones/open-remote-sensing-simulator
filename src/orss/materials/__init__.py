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
"""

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
    "Exclusion",
    "ExclusionReport",
    "LicenceDecision",
    "LicenceOutcome",
    "LicencePolicy",
    "MaterialPack",
    "PackSpectrum",
    "ProcessingOptions",
    "ReasonCode",
    "Selection",
    "SourceRow",
    "SpectrumRecord",
    "build_pack",
    "open_collection",
]
