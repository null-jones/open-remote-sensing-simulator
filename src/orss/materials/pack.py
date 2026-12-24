"""The material pack: spectra on one grid, grouped into classes, with full provenance.

Storage is one Parquet file (``docs/science/physics/materials.md`` section 6): one row per spectrum
with its metadata and provenance columns and its values on the pack grid
(``list<float32>``); a small JSON footer under the key ``orss_material_pack`` with the grid,
selection, licence policy, processing options, class rules, software version, the licence
counts and the content hash; and two *section* row groups after the spectra that hold the
large per-pack tables (the sources with their complete OpenSpecLib footers, and the exclusion
report) as compressed JSON. Every piece of metadata is stored once.

A spectrum may be only partly measured (WP-1.3e): its values are NaN where missing, its record
lists the measured ranges, the missing ranges with reasons, the filled ranges and the clipping.

**What the content hash is.** ``content_sha256`` is an unkeyed SHA-256 over everything the API
returns. It protects against accidental corruption and identifies a pack's content for
provenance. It is *not* tamper protection: anyone who edits a pack can recompute it. What
:meth:`MaterialPack.load` checks beyond the hash is internal consistency (see its docstring);
``policy=`` checks that the file's licence claims are consistent with a policy, and only
``expected_sha256=`` (a hash the caller got from a trusted source) protects against a pack
that was relabelled and saved again.

This module is the public face; the file format is implemented in the private modules
``_pack_schema`` (columns, layouts, versions), ``_pack_records`` (records), ``_pack_hash``,
``_pack_verify`` (consistency checks), ``_pack_load``, ``_pack_save`` and ``_pack_limits``.
"""

from __future__ import annotations

import itertools
import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from orss.core import BandSet, SpectralGrid
from orss.errors import (
    MaterialPackFormatError,
    PackLicenceError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
)
from orss.materials._composition import class_dataset_shares
from orss.materials._pack_hash import canonical_json, content_sha256_of
from orss.materials._pack_limits import DEFAULT_PACK_LIMITS, TIGHT_PACK_LIMITS, PackLimits
from orss.materials._pack_load import load_pack
from orss.materials._pack_records import PackSpectrum, Records, SpectrumRecord, records_table
from orss.materials._pack_save import atomic_write
from orss.materials._pack_schema import (
    CURRENT,
    DERIVED_KEYS,
    FOOTER_KEYS,
    PACK_FOOTER_KEY,
    PACK_FORMAT_VERSION,
    RECORD_COLUMNS,
    RECORD_NAMES,
    ROW_GROUP,
    SECTIONS,
)
from orss.materials._pack_verify import (
    check_columns,
    check_new_fields,
    check_values,
    derived_views,
    verify_consistency,
)
from orss.materials._progress import ProgressCallback
from orss.materials.attributions import required_attributions
from orss.materials.licence import LicencePolicy
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode

if TYPE_CHECKING:
    from orss.materials.bridging import GapBridge
    from orss.materials.runview import FillPolicy, RunView

__all__ = [
    "DEFAULT_PACK_LIMITS",
    "PACK_FOOTER_KEY",
    "PACK_FORMAT_VERSION",
    "TIGHT_PACK_LIMITS",
    "MaterialPack",
    "PackLimits",
    "PackSpectrum",
    "SpectrumRecord",
]


class MaterialPack:
    """An immutable set of spectra on one grid, grouped into material classes.

    Build one with :func:`orss.materials.build_pack` or read one with :meth:`load`. The
    constructor is for code that already holds the parts (the builder, tests); it is **as strict
    as** :meth:`load`: it sets ``pack_format_version`` itself, requires every footer key and both
    sections (``sources``, ``exclusions``), re-decides every licence against the recorded policy,
    and checks the accounting of spectra and exclusions against the sources, so that **every pack
    that exists can be saved and read back by** :meth:`load` (and is equal to itself after it).
    Metadata that would not load raises :class:`~orss.errors.MaterialPackFormatError` naming
    the key. The three ways to make a pack are :func:`~orss.materials.build_pack`,
    :meth:`load` and :meth:`render_ready`; they all go through this one check.

    Invariants (checked on construction and on load): spectra are sorted by id and ids are
    unique; ``values`` has shape ``(n_spectra, grid.size)``, float32, every value in [0, 1]
    or NaN; a spectrum has NaN if and only if its record says ``has_missing``. A spectrum with
    NaN is partly measured: see :attr:`SpectrumRecord.measured_ranges_nm`.

    Attributes:
        grid: the pack grid.
        values: read-only float32 array ``(n_spectra, grid.size)``.
        records: one :class:`SpectrumRecord` per row of ``values`` (a read-only sequence; the
            objects are created when first used).
    """

    __slots__ = (
        "_absent",
        "_classes",
        "_columns",
        "_core_json",
        "_digest",
        "_file_format_version",
        "_index",
        "_missing",
        "_sections",
        "grid",
        "records",
        "values",
    )

    grid: SpectralGrid
    values: NDArray[np.float32]
    records: Sequence[SpectrumRecord]
    _absent: tuple[str, ...]
    _columns: pa.Table
    _core_json: str
    _sections: dict[str, bytes]
    _digest: str
    _file_format_version: str
    _missing: NDArray[np.bool_]
    _classes: dict[str, tuple[int, ...]]
    _index: dict[str, int]

    def __init__(
        self,
        grid: SpectralGrid,
        values: NDArray[np.float32],
        records: Sequence[SpectrumRecord],
        metadata: Mapping[str, Any],
    ) -> None:
        records = tuple(records)
        array = np.array(values, dtype=np.float32, copy=True)
        if array.ndim != 2 or array.shape != (len(records), grid.size):
            raise MaterialPackFormatError(
                f"values must have shape ({len(records)}, {grid.size}), got {array.shape}"
            )
        ids = [r.spectrum_id for r in records]
        if any(a >= b for a, b in itertools.pairwise(ids)):
            raise MaterialPackFormatError("spectra must be sorted by id with no duplicates")
        flags = np.array([r.has_missing for r in records], dtype=bool)
        check_values(array, flags, ids)
        try:
            columns = records_table(records)
        except (UnicodeError, pa.ArrowException, TypeError) as exc:
            raise MaterialPackFormatError(
                "a record holds a value the pack file cannot store (text with a lone surrogate, "
                f"or a field of the wrong type): {exc}"
            ) from exc
        check_columns(columns)
        check_new_fields(columns, array)
        array.flags.writeable = False
        core, sections = self._split_metadata(grid, metadata)
        self._assemble(grid, array, columns, core, sections, flags, Records(columns, records))
        # Everything load checks that does not need the file: the pack must save and load back.
        sources = json.loads(sections["sources"])
        exclusions = json.loads(sections["exclusions"])
        try:
            ExclusionReport.from_dict(exclusions)
        except (KeyError, TypeError, ValueError) as exc:
            raise MaterialPackFormatError(
                f"metadata 'exclusions' is not an exclusion report "
                f"(ExclusionReport.to_dict()): {exc!r}"
            ) from exc
        try:
            verify_consistency(
                {**core, "content_sha256": self._digest}, sources, exclusions, columns, None
            )
        except PackLicenceError as exc:
            raise MaterialPackFormatError(f"metadata: {exc}") from exc

    @staticmethod
    def _split_metadata(
        grid: SpectralGrid, metadata: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """The footer part and the canonical JSON of each section; every piece stored once.

        Sets ``pack_format_version``; refuses a different one, a missing key, an unknown key and
        a value that is not JSON."""
        meta = dict(metadata)
        stored_grid = meta.pop("grid_wavelength_nm", None)
        if stored_grid is not None and not np.array_equal(
            np.asarray(stored_grid, dtype=np.float64), grid.wavelength_nm
        ):
            raise MaterialPackFormatError("metadata grid_wavelength_nm differs from the grid")
        given_version = meta.pop("pack_format_version", PACK_FORMAT_VERSION)
        if given_version != PACK_FORMAT_VERSION:
            raise MaterialPackFormatError(
                f"metadata pack_format_version is {given_version!r}; the constructor sets it "
                f"(to {PACK_FORMAT_VERSION!r}), so leave it out"
            )
        for key in ("class_dataset_shares", "content_sha256", "file_format_version"):
            meta.pop(key, None)  # derived or computed, never stored
        sections: dict[str, bytes] = {}
        for name in SECTIONS:
            if meta.get(name) is None:
                raise MaterialPackFormatError(
                    f"metadata {name!r} is missing: a pack records the {name} it was built "
                    "from (see build_pack, or pack.metadata of an existing pack)"
                )
            try:
                sections[name] = canonical_json(meta.pop(name))
            except (TypeError, ValueError) as exc:
                raise MaterialPackFormatError(
                    f"metadata {name!r} is not JSON-serialisable (finite numbers, strings, "
                    f"lists and objects with string keys only): {exc}"
                ) from exc
        derived = derived_views(json.loads(sections["sources"]))
        for key in DERIVED_KEYS:
            given = meta.pop(key, None)
            if given is not None and derived is not None and given != derived[key]:
                raise MaterialPackFormatError(
                    f"metadata {key!r} disagrees with the sources' footers it is derived from"
                )
        meta["pack_format_version"] = PACK_FORMAT_VERSION
        meta["grid_wavelength_nm"] = grid.wavelength_nm.tolist()
        unknown = sorted(set(meta) - set(FOOTER_KEYS))
        missing = sorted(set(FOOTER_KEYS) - set(meta))
        if unknown or missing:
            raise MaterialPackFormatError(
                f"metadata keys: unknown {unknown}, missing {missing}; a pack has exactly "
                f"{sorted((*FOOTER_KEYS, *SECTIONS))} (pack_format_version, "
                "grid_wavelength_nm and the derived views are set or derived by the constructor)"
            )
        try:
            canonical_json(meta)
        except (TypeError, ValueError) as exc:
            raise MaterialPackFormatError(
                f"metadata is not JSON-serialisable (finite numbers, strings, lists and objects "
                f"with string keys only): {exc}"
            ) from exc
        return meta, sections

    def _assemble(
        self,
        grid: SpectralGrid,
        array: NDArray[np.float32],
        columns: pa.Table,
        core: dict[str, Any],
        sections: dict[str, bytes],
        missing: NDArray[np.bool_],
        records: Sequence[SpectrumRecord],
        digest: str | None = None,
        file_format_version: str = PACK_FORMAT_VERSION,
    ) -> None:
        footer = canonical_json(core)
        computed = content_sha256_of(grid, array, columns, footer, sections)
        if digest is not None and digest != computed:
            raise MaterialPackFormatError(
                "content checksum mismatch: the file was modified or corrupted"
            )
        core = {**core, "content_sha256": computed}
        ids = columns.column("spectrum_id").to_pylist()
        names = columns.column("class_name").to_pylist()
        classes: dict[str, list[int]] = {}
        for row, name in enumerate(names):
            classes.setdefault(name, []).append(row)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "values", array)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "_absent", ())
        object.__setattr__(self, "_columns", columns)
        object.__setattr__(self, "_core_json", canonical_json(core).decode("utf-8"))
        object.__setattr__(self, "_sections", sections)
        object.__setattr__(self, "_digest", computed)
        object.__setattr__(self, "_file_format_version", file_format_version)
        object.__setattr__(self, "_missing", missing)
        object.__setattr__(self, "_index", {sid: row for row, sid in enumerate(ids)})
        object.__setattr__(
            self, "_classes", {name: tuple(rows) for name, rows in sorted(classes.items())}
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("MaterialPack is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("MaterialPack is immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MaterialPack):
            return NotImplemented
        return (
            self._digest == other._digest
            and self._core_json == other._core_json
            and self._sections == other._sections
        )

    def __hash__(self) -> int:
        return hash(self._digest)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[PackSpectrum]:
        for row, record in enumerate(self.records):
            yield PackSpectrum(record, self.values[row])

    def __repr__(self) -> str:
        return (
            f"MaterialPack(n_spectra={len(self)}, n_classes={len(self._classes)}, "
            f"grid={self.grid!r})"
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """The pack-level record (a fresh copy): grid, selection, policy, processing, class
        rules, sources with their footers, licence definitions and citations (derived from the
        sources), ``class_dataset_shares`` (per class, the number and share of its spectra
        from each dataset, derived from the records), exclusion report, software version,
        ``created`` and ``content_sha256``; ``file_format_version`` is the format version of the
        file the pack was read from (the current one for a pack built here), whereas
        ``pack_format_version`` is the version a :meth:`save` writes. Parses the sections each
        time it is called."""
        data: dict[str, Any] = json.loads(self._core_json)
        data["file_format_version"] = self._file_format_version
        for name in SECTIONS:
            value = json.loads(self._sections[name])
            if value is not None:
                data[name] = value
        derived = derived_views(data.get("sources"))
        if derived is not None and "sources" in data:
            data.update(derived)
        data["class_dataset_shares"] = class_dataset_shares(self.records)
        return data

    @property
    def absent_files(self) -> tuple[str, ...]:
        """For a pack read from a folder of data files (:func:`~orss.materials.load_pack_folder`):
        the names of the files that were not there. Empty otherwise."""
        return self._absent

    @property
    def format_version(self) -> str:
        """The format version of the file this pack was read from; :data:`PACK_FORMAT_VERSION` for
        a pack that was built here. A pack read from an older file of the same major version is
        upgraded in memory (its new fields filled as ``docs/science/physics/materials.md`` 6.3 says)
        and
        :meth:`save` writes the current version: the original is untouched."""
        return self._file_format_version

    @property
    def content_sha256(self) -> str:
        """SHA-256 over the grid, values, records and metadata: equal content, equal hash.

        An unkeyed hash: it detects accidental corruption and identifies content for
        provenance; it does **not** prove that nobody edited and re-hashed the pack."""
        return self._digest

    @property
    def exclusions(self) -> ExclusionReport:
        """Every spectrum left out, with its reason code (parsed from the stored report each
        time; empty if the pack carries none)."""
        report = json.loads(self._sections["exclusions"])
        if report is None:
            return ExclusionReport.from_entries([])
        return ExclusionReport.from_dict(report)

    @property
    def ids(self) -> tuple[str, ...]:
        """Spectrum ids, sorted."""
        return tuple(self._index)

    @property
    def classes(self) -> tuple[str, ...]:
        """Material class names, sorted."""
        return tuple(self._classes)

    @property
    def is_render_ready(self) -> bool:
        """True if no spectrum has a NaN value (every value is then in [0, 1])."""
        return not bool(self._missing.any())

    def members(self, class_name: str) -> tuple[str, ...]:
        """Ids of the spectra in a class, sorted.

        Raises:
            UnknownMaterialClassError: no such class.
        """
        return tuple(self.records[row].spectrum_id for row in self._rows(class_name))

    def _rows(self, class_name: str) -> tuple[int, ...]:
        try:
            return self._classes[class_name]
        except (KeyError, TypeError):
            from orss.materials.taxonomy import load_taxonomy

            cls = load_taxonomy().classes.get(class_name) if isinstance(class_name, str) else None
            hint = (
                f" ({class_name} is a physical {cls.model} model, not a diffuse albedo: no pack "
                "holds reflectance for it)"
                if cls is not None and cls.model != "reflectance"
                else ""
            )
            raise UnknownMaterialClassError(
                f"no material class {class_name!r}{hint}; classes: {list(self._classes)}"
            ) from None

    def get(self, spectrum_id: str) -> PackSpectrum:
        """The spectrum with this id.

        Raises:
            UnknownSpectrumError: no such id in the pack.
        """
        try:
            row = self._index[spectrum_id]
        except (KeyError, TypeError):
            raise UnknownSpectrumError(f"no spectrum {spectrum_id!r} in this pack") from None
        return PackSpectrum(self.records[row], self.values[row])

    def sample_uniform(self, class_name: str, rng: np.random.Generator) -> PackSpectrum:
        """Draw one spectrum of a class **uniformly over the whole pack**, for tests and
        exploration. A renderer must not use this: use ``pack.for_run(...).sampler(seed)``.

        Three differences from :meth:`RunView.sampler`: the spectrum may be only partly measured
        (its values are NaN where it is not: check :attr:`PackSpectrum.has_missing`); it ignores
        the measurement scale (a leaf spectrum and a canopy spectrum of one class are equally
        likely); and it is uniform over spectra, which a few large datasets dominate (the default
        of the sampler is uniform over datasets first, ``docs/science/physics/materials.md`` 5.4).

        The draw is ``members[rng.integers(len(members))]`` over the class's ids in sorted
        order, so the same generator state gives the same spectrum.

        Args:
            class_name: a name from :attr:`classes`.
            rng: the caller's generator; no global random state is used.

        Raises:
            TypeError: ``rng`` is not a ``numpy.random.Generator``.
            UnknownMaterialClassError: no such class.
        """
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                "rng must be a numpy.random.Generator, e.g. numpy.random.default_rng(seed); "
                f"got {type(rng).__name__}"
            )
        rows = self._rows(class_name)
        row = rows[int(rng.integers(len(rows)))]
        return PackSpectrum(self.records[row], self.values[row])

    def for_run(
        self,
        grid: SpectralGrid,
        needed: BandSet | Sequence[tuple[float, float]],
        *,
        leave_out_nm: Sequence[tuple[float, float]] = (),
        fill: FillPolicy | str | None = None,
        include_geometry_assumed: bool = True,
        bridge: GapBridge | None = None,
        hold_beyond_pack: bool = False,
        progress: ProgressCallback | None = None,
    ) -> RunView:
        """The spectra of this pack usable for one run, on the run's grid.

        A spectrum is used only if it is measured over **every needed wavelength**: at every
        pack grid point and every run grid point whose bin overlaps a needed range, its value
        is finite. Others are skipped and counted per class
        (:attr:`RunView.skipped_by_class`); the make-up of each class by dataset before and
        after is :attr:`RunView.composition`.

        Values are on ``grid``. If ``grid`` equals the pack grid they are the pack's values,
        unchanged. Otherwise each is resampled from the pack grid by the package's per-point
        rule (:func:`orss.materials.processing.resample_to_grid`: the mean over the run bin
        where the pack resolves it, else the linear interpolation at the run wavelength, never
        extrapolated).

        **Guarantee:** inside the needed ranges (``needed`` minus ``leave_out_nm``) every value
        of every spectrum is finite and in [0, 1]. Outside them a value may be NaN, and
        :attr:`RunView.has_missing_outside_needed` says so. A renderer that needs a finite
        reflectance at every transfer wavelength (ADR-0001) must pass ``fill=``: the choice is
        explicit and every filled range is recorded (``docs/science/physics/materials.md`` 5.3).

        Args:
            grid: the run's spectral grid (nm).
            needed: the wavelengths the run needs: ``(low_nm, high_nm)`` pairs, or a
                :class:`orss.core.BandSet`, whose needed ranges are each band's
                ``support_nm`` (the response's full support, not its FWHM).
            leave_out_nm: ranges to leave out of ``needed``, for example the opaque
                water-vapour bands (:func:`orss.materials.OPAQUE_WATER_VAPOUR_NM`).
                A spectrum missing only there is kept.
            fill: None (default: NaN stays), ``"linear"`` / :attr:`FillPolicy.LINEAR` (the
                recommended fill: the straight line in wavelength between the nearest measured
                values on each side of a gap, the end value held beyond the measured range) or
                ``"nearest"`` / :attr:`FillPolicy.NEAREST` (the nearest measured value). Every
                filled range is recorded (:attr:`ViewSpectrum.filled_ranges_nm`).
            include_geometry_assumed: True (default) keeps spectra whose geometry was assumed
                (laboratory spectra of unknown geometry admitted as reflectance factors,
                ``SpectrumRecord.geometry_assumed``); False leaves them out and counts them in
                :attr:`RunView.skipped` with reason ``geometry_assumed_excluded``.
            bridge: None (default: a spectrum not measured over every needed wavelength is left
                out), or a :class:`~orss.materials.GapBridge` that completes one lacking only a
                short gap or end and records each stretch (:attr:`ViewSpectrum.bridged`).
            hold_beyond_pack: False (default: a run grid point outside the pack grid has no
                value). True gives it the spectrum's value at that end of the pack before the
                run grid is checked, and records it in :attr:`ViewSpectrum.filled_ranges_nm`.
                For a transfer grid that reaches past the pack while the bands do not.
            progress: optional ``progress(stage, done, total)`` called while the pack grid is
                checked and while spectra are resampled (counts of spectra); for long jobs.

        Returns:
            A :class:`RunView` (immutable).

        Raises:
            InvalidRunRequestError: invalid arguments; nothing needed; a needed range
                outside the pack grid or the run grid.
        """
        from orss.materials.runview import make_run_view

        return make_run_view(
            self,
            grid,
            needed,
            leave_out_nm=leave_out_nm,
            fill=fill,
            include_geometry_assumed=include_geometry_assumed,
            bridge=bridge,
            hold_beyond_pack=hold_beyond_pack,
            progress=progress,
        )

    def render_ready(self) -> MaterialPack:
        """The pack without spectra that contain NaN: every value finite and in [0, 1].

        Spectra left out are added to the exclusion report with reason ``unfilled_gap``.
        Returns ``self`` if there is nothing to remove.
        """
        if self.is_render_ready:
            return self
        keep = [row for row, r in enumerate(self.records) if not r.has_missing]
        dropped = [
            Exclusion(
                r.spectrum_id,
                r.collection_id,
                ReasonCode.UNFILLED_GAP,
                r.license,
                f"partly measured ({r.measured_fraction:.3f} of the pack range; missing "
                + ", ".join(f"{a:.6g}-{b:.6g} nm {why}" for a, b, why in r.missing_ranges_nm[:6])
                + "); left out of the render-ready view, which allows no NaN",
            )
            for r in self.records
            if r.has_missing
        ]
        return self._without(keep, dropped)

    def subset(self, spectrum_ids: Iterable[str]) -> MaterialPack:
        """The pack holding only these spectra (class names, values and records unchanged).

        The others are added to the exclusion report with reason ``name_not_selected``.

        Args:
            spectrum_ids: ids of spectra in this pack.

        Raises:
            UnknownSpectrumError: an id is not in the pack.
        """
        wanted = set(spectrum_ids)
        for spectrum_id in sorted(wanted):
            self.get(spectrum_id)
        keep = [row for row, r in enumerate(self.records) if r.spectrum_id in wanted]
        dropped = [
            Exclusion(
                r.spectrum_id,
                r.collection_id,
                ReasonCode.NAME_NOT_SELECTED,
                r.license,
                "not in the list of spectrum ids of this subset",
            )
            for r in self.records
            if r.spectrum_id not in wanted
        ]
        return self._without(keep, dropped)

    def _without(self, keep: list[int], dropped: list[Exclusion]) -> MaterialPack:
        """The pack of rows ``keep``, with ``dropped`` added to the exclusion report."""
        meta = self.metadata
        before = self.exclusions
        report = ExclusionReport.from_entries([*before.entries, *dropped], before.not_examined)
        meta["exclusions"] = report.to_dict()
        kept = [self.records[row] for row in keep]
        if "licences_included" in meta:  # the recorded counts must agree with the kept records
            meta["licences_included"] = dict(sorted(Counter(r.license for r in kept).items()))
        if "sources" in meta:  # the attributions follow the kept spectra too
            meta["attributions"] = required_attributions(
                ((r.collection_id, r.license_basis) for r in kept), meta["sources"]
            )
        return MaterialPack(self.grid, self.values[keep], kept, meta)

    # ------------------------------------------------------------------ storage

    def _file_tables(self) -> tuple[pa.Table, list[pa.Table]]:
        """The spectrum rows and the one-row section tables, in the file schema."""
        dense = self._columns
        record_schema = pa.schema([pa.field(n, t) for n, t, _ in RECORD_COLUMNS])
        if not dense.schema.equals(record_schema):  # a loaded pack keeps strings as dictionaries
            dense = dense.cast(record_schema)
        n = len(self)
        offsets = pa.array(np.arange(n + 1, dtype=np.int64) * self.grid.size, pa.int32())
        flat = pa.array(self.values.reshape(-1), type=pa.float32())
        arrays: dict[str, pa.Array | pa.ChunkedArray] = {
            name: dense.column(name) for name in RECORD_NAMES
        }
        arrays["values"] = pa.ListArray.from_arrays(offsets, flat)
        arrays["section_name"] = pa.nulls(n, pa.string())
        arrays["section_data"] = pa.nulls(n, pa.binary())
        spectra = pa.table(
            [arrays[name] for name in CURRENT.file_names], schema=CURRENT.file_schema
        )
        sections = []
        for name in SECTIONS:
            one: dict[str, pa.Array] = {
                field.name: pa.nulls(1, field.type) for field in CURRENT.file_schema
            }
            one["section_name"] = pa.array([name], pa.string())
            one["section_data"] = pa.array([self._sections[name]], pa.binary())
            sections.append(
                pa.table([one[n] for n in CURRENT.file_names], schema=CURRENT.file_schema)
            )
        return spectra, sections

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
        """Write the pack to one Parquet file, atomically.

        The file is written to a hidden temporary sibling (``.name.<random>.tmp``), flushed and
        synchronised, then given its final name without ever replacing a file that appeared
        meanwhile: with ``overwrite=False`` by a hard link (which fails if the name exists, so
        of several processes saving to one name exactly one wins), with ``overwrite=True`` by
        an atomic rename. On any failure the temporary file is removed and an existing target
        is untouched.

        Args:
            path: target file, conventionally ``*.parquet``.
            overwrite: replace an existing regular file.

        Returns:
            The path written.

        Raises:
            PackExistsError: the file exists and ``overwrite`` is False.
            PackWriteError: any file-system failure (missing directory, the target is a
                directory or a symbolic link, permissions, a full disk); the original
                ``OSError`` is ``__cause__``.
        """
        target = Path(path)
        spectra, sections = self._file_tables()
        footer = self._core_json
        row_group_size = ROW_GROUP

        def write(handle: BinaryIO) -> None:
            writer = pq.ParquetWriter(
                handle,
                CURRENT.file_schema,
                compression="zstd",
                use_dictionary=["class_name", "collection_id", "geometry", "license"],
                column_encoding={"values.list.element": "BYTE_STREAM_SPLIT"},
                write_statistics=False,  # unchecked by load, so not written
                store_schema=False,  # the Arrow schema would repeat the footer: stored once
                write_page_checksum=True,
            )
            writer.add_key_value_metadata({PACK_FOOTER_KEY: footer})
            with writer:
                if spectra.num_rows:
                    writer.write_table(spectra, row_group_size=row_group_size)
                for section in sections:
                    writer.write_table(section)

        atomic_write(target, write, overwrite=overwrite)
        return target

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        policy: LicencePolicy | None = None,
        limits: PackLimits = DEFAULT_PACK_LIMITS,
        expected_sha256: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> MaterialPack:
        """Read a pack written by :meth:`save`, refusing a file that is oversized, malformed or
        not self-consistent.

        What is checked, in order, with :class:`MaterialPackFormatError` (or a subclass)
        naming the file:

        1. *Limits* (``limits``), from the footer alone, before any data page is decoded
           (:class:`PackLimitError` names the limit): the footer's size; the rows and the
           decoded value bytes per row group; and, for every column chunk, the number of
           values it decodes to (read from the footer, see ``docs/science/physics/materials.md``
           6.5):
           a scalar column has one per spectrum, the spectrum column one per grid point per
           spectrum, a list column at most ``max_list_length`` per spectrum, a string column
           at most ``max_string_bytes`` per string, a section at most ``max_section_bytes``.
           After a row group is decoded the exact longest list and string are checked and the
           record columns together against ``max_record_bytes``.
        2. *Structure*: a Parquet file with exactly the documented columns and types, the one
           footer key, no unknown or repeated footer or metadata keys; format version (same
           major as this reader, minor not greater: :class:`PackVersionError`) and the columns
           of exactly that version; a valid grid; Parquet page checksums; values in [0, 1] or
           NaN with NaN exactly where ``has_missing``; sorted unique ids; finite numbers; the
           exclusion report parses with consistent totals.
        3. *Content hash*: the SHA-256 recorded in the footer equals the one computed over
           everything the API returns. This detects accidental corruption. It is not tamper
           protection: whoever edits a pack can recompute it.
        4. *Consistency of the file's claims with each other*, which does not trust the hash:
           every record's licence is re-decided by the pack's **own recorded** policy against
           the licence definitions the pack **itself** stores; a spectrum that policy does not
           admit, or whose ``license_basis`` differs from its answer, is refused
           (:class:`PackLicenceError`); a recorded policy named like a built-in policy must not
           admit anything the built-in does not; the recorded licence counts, citations and
           source files agree with the records; no id is both in the pack and in the exclusion
           report; and per collection, spectra plus exclusions equal the rows of the source
           recorded in ``sources``.
        5. ``policy``, if given: every record's licence must also be admitted by it.
        6. ``expected_sha256``, if given: the content hash the file records must equal it
           (:class:`PackIntegrityError`), compared before any data is read.

        **What protects against a relabelled pack.** A pack is data: anyone can change a
        record's ``license`` to ``"CC-BY-4.0"`` and its stored licence definitions to match,
        save it and recompute the hash. Steps 3 to 5 then pass, because they check the file's
        claims against the file's own claims: ``policy=`` tells you that the pack *says* every
        spectrum is admitted by your policy, not that it is true. Only provenance protects:
        pass ``expected_sha256`` (the ``content_sha256`` of the pack you built or were given by
        someone you trust, obtained out of band) and any change at all is refused. For a file of
        an older minor version the hash the file itself records is compared (the upgraded pack
        has another one).

        What it does **not** check: that the file is the one a trusted party wrote (anyone can
        build a self-consistent pack), that ``sources`` match the collection files they name
        (no such file is read), or the truth of a recorded custom policy. A file whose pages
        disagree with its own footer is refused when pyarrow reads the page, which is after
        the page was decoded: for a file from an adversary, also bound the process.

        Args:
            path: the file.
            policy: a policy the file's claims must be consistent with; ``None`` trusts the
                recorded one. See above: this is not protection against relabelling.
            limits: bounds on the file; :data:`TIGHT_PACK_LIMITS` for untrusted input.
            expected_sha256: 64 lower-case hex digits: the ``content_sha256`` you expect.
            progress: called as ``progress(stage, done, total)`` while the file is read
                (stages ``"reading the footer"``, ``"reading spectra"`` by row group,
                ``"verifying"``); an exception it raises stops the load.

        Raises:
            PackNotFoundError: there is no file at ``path``.
            MaterialPackFormatError: not a pack, malformed, hash mismatch or inconsistent.
            PackVersionError: another major version or a greater minor version.
            PackLimitError: over a limit.
            PackLicenceError: a licence the recorded policy (or ``policy``) does not admit.
            PackIntegrityError: the file's hash is not ``expected_sha256``.
            TypeError, ValueError: an argument has the wrong type or form.
        """
        if policy is not None and not isinstance(policy, LicencePolicy):
            raise TypeError(f"policy must be a LicencePolicy or None, got {type(policy).__name__}")
        if not isinstance(limits, PackLimits):
            raise TypeError(f"limits must be a PackLimits, got {type(limits).__name__}")
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str):
                raise TypeError(
                    f"expected_sha256 must be a hex string or None, got "
                    f"{type(expected_sha256).__name__}"
                )
            if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
                raise ValueError(
                    "expected_sha256 must be 64 lower-case hexadecimal digits (the "
                    f"content_sha256 of the pack you expect), got {expected_sha256!r}"
                )
        return load_pack(cls, path, policy, limits, expected_sha256, progress)
