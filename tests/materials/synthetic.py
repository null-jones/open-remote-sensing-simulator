"""Write small OpenSpecLib Format v1 collection files for tests.

Written from the specification (``docs/spec/format-v1.md``, ``columns.json``,
``vocabularies.json`` and ``footer.schema.json`` of OpenSpecLib 1.0.0), not from the reader,
so that a disagreement between the two shows up as a failing test.

By default :func:`write_collection` writes a conformant file: a footer under the
``openspeclib`` key, every core column with its specified Arrow type, ``format_version``
``1.0.0``. Every part can be overridden to make one specific fault:

* ``rows``: a list of dicts from :func:`make_row`, or any list of dicts with the same keys.
  ``make_row(0, values=[...])`` overrides one field of one row. ``wavelength_min_nm`` and
  ``wavelength_max_nm`` follow the axis unless given.
* ``footer``: a dict (see :func:`make_footer`), ``bytes`` written verbatim as the footer value,
  or :data:`NO_FOOTER` to omit the ``openspeclib`` key.
* ``drop_columns``: core column names to leave out.
* ``column_types``: ``{column: pyarrow type}`` to write a column with another type.
* ``column_arrays``: ``{column: pyarrow Array}`` replacing a column wholesale (length must
  equal the row count).
* ``extra_columns``: further ``{name: pyarrow Array}`` columns (e.g. ``x_note``).
* ``extra_metadata``: further Parquet key-value metadata (e.g. ``{b"openspeclib_index": b"{}"}``).

Quantities are plain fractions; the default axis is 400 to 2500 nm in 50 nm steps and the
default values vary smoothly inside 0.1 to 0.5, so they are always inside [0, 1].
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

__all__ = [
    "COLLECTION_ID",
    "CORE_COLUMN_TYPES",
    "DEFAULT_AXIS_NM",
    "NO_FOOTER",
    "make_footer",
    "make_row",
    "write_collection",
]

COLLECTION_ID: Final = "synth"

#: Default wavelength axis, nm.
DEFAULT_AXIS_NM: Final = tuple(float(x) for x in range(400, 2501, 50))

#: Core columns of Format v1 and their Arrow types (spec section 4), in file order.
CORE_COLUMN_TYPES: Final[dict[str, pa.DataType]] = {
    "id": pa.string(),
    "collection": pa.string(),
    "original_id": pa.string(),
    "name": pa.string(),
    "material_name": pa.string(),
    "material_category": pa.string(),
    "quantity": pa.string(),
    "geometry": pa.string(),
    "wavelength_unit": pa.string(),
    "wavelengths": pa.list_(pa.float64()),
    "values": pa.list_(pa.float32()),
    "wavelength_min_nm": pa.float64(),
    "wavelength_max_nm": pa.float64(),
    "license": pa.string(),
    "dataset_id": pa.string(),
}

#: Pass as ``footer`` to leave out the ``openspeclib`` metadata key.
NO_FOOTER: Final = object()


def make_footer(**collection_overrides: Any) -> dict[str, Any]:
    """A conformant footer (spec section 3). Keyword arguments override ``collection`` members.

    Mutate the returned dict to make a footer fault, e.g. ``footer["format_version"] = "2.0.0"``
    or ``del footer["created"]``.
    """
    collection: dict[str, Any] = {
        "id": COLLECTION_ID,
        "title": "Synthetic test collection",
        "license": "CC-BY-4.0",
        "citation": "Synthetic, A. (2026). A test collection.",
        "inclusion": "complete",
    }
    collection.update(collection_overrides)
    return {
        "format_version": "1.0.0",
        "collection": collection,
        "extensions": [],
        "created": "2026-01-02T03:04:05Z",
        "generator": "orss test helper",
    }


def _extent_nm(wavelengths: Sequence[float], unit: str) -> tuple[float, float]:
    """(min, max) of an axis in nm, from first principles: nm = 1000 * um = 1e7 / cm-1."""
    axis = np.asarray(wavelengths, dtype=np.float64)
    if unit == "nm":
        nm = axis
    elif unit == "um":
        nm = axis * 1000.0
    elif unit == "cm-1":
        nm = 1.0e7 / axis
    else:
        raise ValueError(f"make_row cannot convert unit {unit!r}; pass the extents explicitly")
    return float(nm.min()), float(nm.max())


def make_row(index: int = 0, **overrides: Any) -> dict[str, Any]:
    """One conformant row. ``index`` makes ``id`` and the values distinct.

    Any core column can be overridden by keyword. ``wavelength_min_nm`` and
    ``wavelength_max_nm`` are derived from the (possibly overridden) axis and unit unless given.
    """
    row: dict[str, Any] = {
        "id": f"{COLLECTION_ID}:s{index}",
        "collection": COLLECTION_ID,
        "original_id": f"orig{index}",
        "name": f"Sample {index}",
        "material_name": f"Material {index}",
        "material_category": "mineral",
        "quantity": "reflectance",
        "geometry": "biconical",
        "wavelength_unit": "nm",
        "wavelengths": list(DEFAULT_AXIS_NM),
        "values": [0.1 + 0.4 * (0.5 + 0.5 * np.sin(0.01 * w + index)) for w in DEFAULT_AXIS_NM],
        "license": "CC-BY-4.0",
        "dataset_id": None,
    }
    row.update(overrides)
    if "wavelength_min_nm" not in row or "wavelength_max_nm" not in row:
        low, high = _extent_nm(row["wavelengths"], row["wavelength_unit"])
        row.setdefault("wavelength_min_nm", low)
        row.setdefault("wavelength_max_nm", high)
    return row


def write_collection(
    path: Path,
    rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    footer: Mapping[str, Any] | bytes | object | None = None,
    drop_columns: Sequence[str] = (),
    column_types: Mapping[str, pa.DataType] | None = None,
    column_arrays: Mapping[str, pa.Array] | None = None,
    extra_columns: Mapping[str, pa.Array] | None = None,
    extra_metadata: Mapping[bytes, bytes] | None = None,
) -> Path:
    """Write a collection file at ``path`` and return it. See the module docstring.

    ``rows=None`` writes three default rows; ``rows=[]`` writes an empty collection.
    ``footer=None`` writes :func:`make_footer`'s default.
    """
    if rows is None:
        rows = [make_row(i) for i in range(3)]
    types = {**CORE_COLUMN_TYPES, **(column_types or {})}
    arrays: dict[str, pa.Array] = {}
    for name, arrow_type in types.items():
        if name in drop_columns:
            continue
        if column_arrays and name in column_arrays:
            arrays[name] = column_arrays[name]
        else:
            arrays[name] = pa.array([row[name] for row in rows], type=arrow_type)
    for name, array in (extra_columns or {}).items():
        arrays[name] = array
    table = pa.table(arrays)

    metadata: dict[bytes, bytes] = dict(extra_metadata or {})
    if footer is NO_FOOTER:
        pass
    elif isinstance(footer, bytes):
        metadata[b"openspeclib"] = footer
    else:
        content = copy.deepcopy(dict(footer)) if isinstance(footer, Mapping) else make_footer()
        metadata[b"openspeclib"] = json.dumps(content).encode("utf-8")
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, path)
    return path
