"""Constants of the OpenSpecLib Format, version 1.0.0, that the reader checks against.

Transcribed from the normative specification (``docs/spec/format-v1.md``) and its
machine-readable parts (``schemas/format-v1/columns.json``, ``vocabularies.json``,
``footer.schema.json``) of the OpenSpecLib project, version 1.0.0. A minor version 1.x may
add vocabulary values, extensions and columns (spec section 11); the reader accepts those
from 1.x files with x > 0 and ignores what it does not know.
"""

from __future__ import annotations

from typing import Final

#: Footer key-value metadata key of a collection file, and of an index file.
FOOTER_KEY: Final = b"openspeclib"
INDEX_FOOTER_KEY: Final = b"openspeclib_index"

#: The highest minor version of Format v1 whose vocabularies this module transcribes.
KNOWN_MINOR: Final = 0

# Column name -> (canonical Arrow type, nullable, extension or None for core, "*" for any).
# Canonical types: see ``collection._canonical_type``.
COLUMNS: Final[dict[str, tuple[str, bool, str | None]]] = {
    "id": ("string", False, None),
    "collection": ("string", False, None),
    "original_id": ("string", False, None),
    "name": ("string", False, None),
    "material_name": ("string", False, None),
    "material_category": ("string", False, None),
    "quantity": ("string", False, None),
    "geometry": ("string", False, None),
    "wavelength_unit": ("string", False, None),
    "wavelengths": ("list<float64>", False, None),
    "values": ("list<float32>", False, None),
    "wavelength_min_nm": ("float64", False, None),
    "wavelength_max_nm": ("float64", False, None),
    "license": ("string", False, None),
    "dataset_id": ("string", True, None),
    "material_subcategory": ("string", True, "material"),
    "material_formula": ("string", True, "material"),
    "material_keywords": ("list<string>", True, "material"),
    "sample_id": ("string", True, "sample"),
    "sample_description": ("string", True, "sample"),
    "sample_particle_size": ("string", True, "sample"),
    "sample_origin": ("string", True, "sample"),
    "sample_owner": ("string", True, "sample"),
    "sample_collection_date": ("date32", True, "sample"),
    "sample_preparation": ("string", True, "sample"),
    "measurement_instrument": ("string", True, "measurement"),
    "measurement_instrument_type": ("string", True, "measurement"),
    "measurement_laboratory": ("string", True, "measurement"),
    "measurement_date": ("date32", True, "measurement"),
    "measurement_processing": ("list<string>", True, "measurement"),
    "measurement_light_source": ("string", True, "measurement"),
    "measurement_venue": ("string", True, "measurement"),
    "measurement_acquisition_method": ("string", True, "measurement"),
    "measurement_foreoptic": ("string", True, "measurement"),
    "measurement_reference": ("string", True, "measurement"),
    "bandpass_fwhm": ("list<float32>", True, "bandpass"),
    "values_stddev": ("list<float32>", True, "uncertainty"),
    "quality_notes": ("string", True, "quality"),
    "extra": ("string", True, "*"),
}

CORE_COLUMNS: Final = tuple(name for name, (_, _, ext) in COLUMNS.items() if ext is None)

#: Core string columns that must not hold empty or whitespace-only strings (rule F2).
NON_EMPTY_COLUMNS: Final = (
    "id",
    "collection",
    "original_id",
    "name",
    "material_name",
    "license",
    "dataset_id",
)

EXTENSIONS: Final = frozenset(
    {"material", "sample", "measurement", "bandpass", "uncertainty", "quality"}
)

QUANTITIES: Final = frozenset({"reflectance", "transmittance", "emissivity", "absorbance"})

GEOMETRIES: Final = frozenset(
    {
        "bidirectional",
        "biconical",
        "directional_hemispherical",
        "hemispherical_directional",
        "hemispherical_conical",
        "bihemispherical",
        "directional",
        "unknown",
    }
)

WAVELENGTH_UNITS: Final = frozenset({"nm", "um", "cm-1"})

MATERIAL_CATEGORIES: Final = frozenset(
    {
        "mineral",
        "rock",
        "soil",
        "vegetation",
        "npv",
        "water",
        "snow_ice",
        "man_made",
        "meteorite",
        "lunar",
        "organic_compound",
        "mixture",
        "other",
    }
)

# footer.schema.json, transcribed.
FORMAT_VERSION_PATTERN: Final = r"^1\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
ANY_VERSION_PATTERN: Final = r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
COLLECTION_ID_PATTERN: Final = r"^[a-z0-9][a-z0-9_]{1,62}$"
DATASET_ID_PATTERN: Final = r"^[A-Za-z0-9._~-]{1,200}$"
LOCAL_ID_PATTERN: Final = r"[A-Za-z0-9._~-]{1,200}"
LICENSE_REF_KEY_PATTERN: Final = r"^LicenseRef-[A-Za-z0-9.-]+$"
DOI_PATTERN: Final = r"^10\.[0-9]{4,}/\S+$"
DATE_TIME_PATTERN: Final = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})$"
)

FOOTER_KEYS: Final = frozenset(
    {"format_version", "collection", "datasets", "extensions", "created", "generator"}
)
FOOTER_REQUIRED: Final = frozenset(
    {"format_version", "collection", "extensions", "created", "generator"}
)
COLLECTION_KEYS: Final = frozenset(
    {
        "id",
        "title",
        "description",
        "version",
        "url",
        "doi",
        "publisher",
        "license",
        "license_note",
        "license_refs",
        "citation",
        "inclusion",
        "inclusion_notes",
        "keywords",
    }
)
COLLECTION_REQUIRED: Final = frozenset({"id", "title", "license", "citation", "inclusion"})
DATASET_KEYS: Final = frozenset(
    {
        "title",
        "description",
        "url",
        "doi",
        "license",
        "license_note",
        "citation",
        "authors",
        "organization",
        "inclusion",
        "inclusion_notes",
        "spectra_available",
        "spectra_included",
    }
)
LICENSE_REF_KEYS: Final = frozenset({"name", "text", "url"})
INCLUSIONS: Final = frozenset({"complete", "subset"})

#: Rule F9: finite values of larger magnitude are sentinels, not measurements.
SENTINEL_MAGNITUDE: Final = 1e10
#: Rule F10: relative tolerance between the nm extent columns and the converted axis.
EXTENT_RTOL: Final = 1e-6
