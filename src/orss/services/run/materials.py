"""The spectra of a run: what the renderer's material draws take, and the surroundings.

Library and class spectra come from the material pack through its per-run view (measured over
every wavelength the run needs, filled elsewhere), and each one used is recorded with its
licence. Everything that could fail is checked before the renderer is given the scene.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import MixedScaleError, SpecValidationError
from orss.io import SpectrumSource
from orss.render.materials import Curve
from orss.render.optical_constants import NAMED_CONSTANTS
from orss.scene.layered import used_spectra
from orss.scene.smooth import constants_name, reflectance_of
from orss.scene.spec import (
    ClassSpectrum,
    ConstantSpectrum,
    GlassMaterial,
    LibrarySpectrum,
    Material,
    MetalMaterial,
    TabulatedSpectrum,
)
from orss.scene.spec.models import SpectrumSource as SpectrumSpec
from orss.scene.spec.surfaces import LayeredMaterial
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue, json_pointer

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack
    from orss.materials.runview import RunView
    from orss.scene.spec import SceneSpec

__all__ = ["RunSpectra", "needs_pack", "used_materials"]

#: a band end this close to the end of the pack is inside it
_IN_PACK_TOL_NM = 0.01

FloatArray = NDArray[np.float64]


def used_materials(scene: SceneSpec) -> tuple[str, ...]:
    """Ids of the plain materials the ground and the objects of an expanded scene use, those
    inside layered surfaces and dirt included, sorted."""
    return used_spectra(scene)[0]


def used_constants(scene: SceneSpec) -> tuple[tuple[str, str], ...]:
    """``(what, citation)`` of every table of optical constants the scene draws, sorted."""
    names = {
        constants_name(material)
        for name in used_materials(scene)
        if isinstance(material := scene.materials[name], GlassMaterial | MetalMaterial)
    }
    return tuple((NAMED_CONSTANTS[n].label, NAMED_CONSTANTS[n].citation) for n in sorted(names))


def needs_pack(scene: SceneSpec, surroundings: SpectrumSpec | None = None) -> bool:
    """Whether any material used by the scene (or the surroundings) comes from a pack."""
    sources = [_source(scene, name) for name in used_materials(scene)]
    sources += [source for _, source, _ in used_spectra(scene)[1]]
    if surroundings is not None:
        sources.append(surroundings)
    return any(isinstance(s, ClassSpectrum | LibrarySpectrum) for s in sources)


def _source(scene: SceneSpec, name: str) -> SpectrumSpec:
    material = scene.materials[name]
    assert not isinstance(material, LayeredMaterial)  # noqa: S101 - used_materials: plain
    return reflectance_of(material)


def _warning(document: str, path: str, message: str) -> Issue:
    return Issue(document, path, IssueCode.APPROXIMATED, message, severity=Severity.WARNING)


class RunSpectra:
    """The renderer's :class:`~orss.render.scene.SpectrumResolver` for one run.

    Args:
        wavelength_nm: the transfer grid.
        pack: material pack, or ``None`` if nothing needs one (see :func:`needs_pack`).
        needed_nm: wavelength ranges a library spectrum must be measured over.
        leaves: opens the pack of leaf transmittances (``None`` if there is none); called once,
            when a leaf spectrum is first put on a thin surface.
        strict: refuse a spectrum not measured over every needed wavelength, instead of
            completing a short gap or end (:class:`~orss.materials.GapBridge`).
    """

    def __init__(
        self,
        wavelength_nm: FloatArray,
        pack: MaterialPack | None,
        needed_nm: Sequence[tuple[float, float]],
        leaves: Callable[[], MaterialPack | None],
        *,
        strict: bool = False,
    ) -> None:
        self.wavelength_nm = wavelength_nm
        self.pack = pack
        self.needed_nm = needed_nm
        self.strict = strict
        self.used: dict[str, SpectrumSource] = {}
        #: the estimated stretches of the spectra used, by curve key and start
        self.fills: dict[str, dict[str, object]] = {}
        self.warnings: list[Issue] = []
        #: what was done to a spectrum that the renderer should report, by curve key
        self.issues: dict[str, str] = {}
        #: the leaf transmittance pack, once one was used
        self.leaf_pack: MaterialPack | None = None
        self._view: RunView | None = None
        self._complete: RunView | None = None
        self._open_leaves = leaves
        self._leaf_view: RunView | None = None
        self._pairs: dict[str, str] | None = None

    @property
    def spectra(self) -> tuple[SpectrumSource, ...]:
        """Pack spectra used so far, sorted by id."""
        return tuple(self.used[i] for i in sorted(self.used))

    @property
    def gap_fills(self) -> tuple[dict[str, object], ...]:
        """One record per estimated stretch of a spectrum used, sorted by spectrum."""
        return tuple(self.fills[key] for key in sorted(self.fills))

    def _record_fills(self, key: str, view: RunView, row: int, quantity: str) -> None:
        record = view.records[row]
        self._record_held(key, view, row, quantity)
        for part in view.bridged[row]:
            self.fills[f"{key}:{part.low_nm:09.3f}"] = {
                "class": record.class_name,
                "spectrum_id": record.spectrum_id,
                "quantity": quantity,
                "range_nm": [part.low_nm, part.high_nm],
                "width_nm": part.width_nm,
                "method": part.method,
                "level": part.level,
                "typical_error_p95": part.error_p95,
                "typical_error_p95_vapour": part.error_vapour_p95,
            }
            if quantity == "transmittance":
                # the error table was measured on reflectances only
                self.fills[f"{key}:{part.low_nm:09.3f}"].update(
                    typical_error_p95=None,
                    typical_error_p95_vapour=None,
                    typical_error_note="not measured",
                )

    def _record_held(self, key: str, view: RunView, row: int, quantity: str) -> None:
        """One record per end of the pack that a band reads past."""
        pack = self.leaf_pack if quantity == "transmittance" else self.pack
        assert pack is not None  # noqa: S101 - the view was made from it
        low, high = pack.grid.start_nm, pack.grid.stop_nm
        first = min(a for a, _ in self.needed_nm)
        last = max(b for _, b in self.needed_nm)
        record = view.records[row]
        if first >= low - _IN_PACK_TOL_NM and last <= high + _IN_PACK_TOL_NM:
            return
        # the value is held from where this spectrum (or its estimate) ends, not the pack
        index = next(i for i, r in enumerate(pack.records) if r.spectrum_id == record.spectrum_id)
        known = pack.grid.wavelength_nm[np.isfinite(pack.values[index])]
        bottom = min([float(known[0]), *(p.low_nm for p in view.bridged[row])])
        top = max([float(known[-1]), *(p.high_nm for p in view.bridged[row])])
        for start, stop, past in (
            (first, max(bottom, low), first < low),
            (min(top, high), last, last > high),
        ):
            if not past or stop - start <= _IN_PACK_TOL_NM:
                continue
            self.fills[f"{key}:{start:09.3f}"] = {
                "class": record.class_name,
                "spectrum_id": record.spectrum_id,
                "quantity": quantity,
                "range_nm": [start, stop],
                "width_nm": stop - start,
                "method": "end_value_held",
                "level": None,
                "typical_error_p95": None,
                "typical_error_p95_vapour": None,
                "typical_error_note": "not measured",
            }

    def _for_run(self, pack: MaterialPack, *, complete_only: bool = False) -> RunView:
        from orss.materials import OPAQUE_WATER_VAPOUR_NM, GapBridge

        low, high = pack.grid.start_nm, pack.grid.stop_nm
        # A needed range is cut only to the pack itself. The transfer grid may reach past it:
        # those points hold the end value (hold_beyond_pack), and a band that does so too is
        # recorded (_record_held) or, under strict_spectra, refused (_check_in_pack).
        needed = [
            (max(a, low), min(b, high))
            for a, b in self.needed_nm
            if min(b, high) - max(a, low) > _IN_PACK_TOL_NM
        ]
        if not needed:
            raise SpecValidationError(
                [
                    Issue(
                        "run",
                        "/spectral_grid",
                        IssueCode.UNKNOWN_REFERENCE,
                        f"every band lies wholly beyond the measured spectra of the material "
                        f"pack ({low:g} to {high:g} nm): use a sensor with bands inside it, or "
                        "plain reflectance values",
                    )
                ]
            )
        return pack.for_run(
            SpectralGrid(self.wavelength_nm),
            needed,
            hold_beyond_pack=True,
            leave_out_nm=OPAQUE_WATER_VAPOUR_NM,
            fill="linear",
            bridge=None if self.strict or complete_only else GapBridge(),
        )

    def _run_view(self) -> RunView:
        if self._view is None:
            if self.pack is None:
                raise SpecValidationError(
                    [
                        Issue(
                            "scene",
                            "/materials",
                            IssueCode.MISSING_DEPENDENCY,
                            "this run takes spectra from a material pack; fetch the spectra with "
                            "`orss data get openspeclib`, or give a pack with --pack (or set "
                            "ORSS_MATERIAL_PACK or ORSS_OPENSPECLIB_DIR)",
                        )
                    ]
                )
            low, high = self.pack.grid.start_nm, self.pack.grid.stop_nm
            if any(a < low or b > high for a, b in self.needed_nm):
                self.warnings.append(
                    _warning(
                        "run",
                        "/spectral_grid",
                        f"the material pack covers {low:g} to {high:g} nm; outside it every "
                        "library spectrum holds its end value",
                    )
                )
            self._view = self._for_run(self.pack)
        return self._view

    def _complete_view(self) -> RunView:
        """The spectra that need no estimate: what ``strict_spectra`` leaves."""
        view = self._run_view()
        if self.strict:
            return view
        if self._complete is None:
            assert self.pack is not None  # noqa: S101 - _run_view checked
            self._complete = self._for_run(self.pack, complete_only=True)
        return self._complete

    def _classes(self, class_id: str) -> tuple[RunView, list[str]]:
        """The classes a class source draws from, and the view it draws from: the complete
        spectra, or, where the class has none for this run, the completed ones."""
        for view in (self._complete_view(), self._run_view()):
            available = sorted({r.class_name for r in view.records})
            if class_id.endswith(".*"):
                found = [c for c in available if c.startswith(class_id[:-1])]
            else:
                found = [class_id] if class_id in available else []
            if found:
                break
        return view, found

    def _why_not(self, wanted: Callable[[str, str], bool]) -> str:
        """What the pack's first spectrum for which ``wanted(id, class)`` holds lacks, and what
        would work; empty if the pack has none."""
        skipped = next(
            (x for x in self._run_view().skipped if wanted(x.spectrum_id, x.class_name)), None
        )
        if skipped is None:
            return ""
        missing = skipped.detail or "it is not measured over " + ", ".join(
            f"{a:g} to {b:g} nm" for a, b in skipped.ranges_nm
        )
        remedy = (
            "set strict_spectra: false to have short gaps and ends estimated, or "
            if self.strict
            else ""
        )
        return (
            f": of {skipped.spectrum_id!r}, {missing}; {remedy}use a sensor without bands "
            "there, another class, or a material pack with a spectrum measured there"
        )

    def _absent(self) -> str:
        """What the pack's missing data files take away, for a refusal; empty if complete."""
        if self.pack is None or not self.pack.absent_files:
            return ""
        from orss.materials.parts import absent_note

        return f". {absent_note(self.pack)}"

    def check(self, source: SpectrumSpec, document: str, path: str) -> None:
        """Refuse a class or library source the run cannot draw from."""
        if self.strict and isinstance(source, ClassSpectrum | LibrarySpectrum):
            self._check_in_pack(document, path)
        if isinstance(source, ClassSpectrum):
            _, found = self._classes(source.class_id)
            if not found:
                available = sorted({r.class_name for r in self._run_view().records})
                wanted = source.class_id
                why = self._why_not(
                    lambda _, name: (
                        name.startswith(wanted[:-1]) if wanted.endswith(".*") else name == wanted
                    )
                )
                raise SpecValidationError(
                    [
                        Issue(
                            document,
                            f"{path}/class",
                            IssueCode.UNKNOWN_REFERENCE,
                            f"no spectrum of class {source.class_id!r} in the material pack "
                            f"covers this run{why}. It has "
                            f"{', '.join(available) or 'no class that does'}{self._absent()}",
                            source.class_id,
                        )
                    ]
                )
        elif isinstance(source, LibrarySpectrum):
            have = {r.spectrum_id for r in self._run_view().records}
            missing = [i for i in source.spectrum_ids if i not in have]
            if missing:
                first = missing[0]
                raise SpecValidationError(
                    [
                        Issue(
                            document,
                            f"{path}/spectrum_ids",
                            IssueCode.UNKNOWN_REFERENCE,
                            f"spectrum {first!r} is not in the material pack, or is not "
                            "measured over the wavelengths this run needs"
                            + self._why_not(lambda spectrum_id, _: spectrum_id == first)
                            + self._absent(),
                            first,
                        )
                    ]
                )

    def prepare(self, scene: SceneSpec) -> SceneSpec:
        """Check every material used and hold the ends of tables that stop short of the
        transfer grid (the renderer never extrapolates)."""
        low, high = float(self.wavelength_nm[0]), float(self.wavelength_nm[-1])
        materials = dict(scene.materials)
        for _, inline, where in used_spectra(scene)[1]:
            self.check(inline, "scene", json_pointer(where[:-1]))
        for name in used_materials(scene):
            material = materials[name]
            if not isinstance(material, Material):
                continue  # glass and metal: tables of the package, never held at the ends
            source = material.reflectance
            path = json_pointer(["materials", name, "reflectance"])
            self.check(source, "scene", path)
            if not isinstance(source, TabulatedSpectrum):
                continue
            wavelength, values = list(source.wavelength_nm), list(source.values)
            if wavelength[0] <= low and wavelength[-1] >= high:
                continue
            self.warnings.append(
                _warning(
                    "scene",
                    path,
                    f"tabulated from {wavelength[0]:g} to {wavelength[-1]:g} nm; the end values "
                    f"are held over the rest of the transfer grid ({low:g} to {high:g} nm)",
                )
            )
            if wavelength[0] > low:
                wavelength, values = [low, *wavelength], [values[0], *values]
            if wavelength[-1] < high:
                wavelength, values = [*wavelength, high], [*values, values[-1]]
            held = source.model_copy(
                update={"wavelength_nm": tuple(wavelength), "values": tuple(values)}
            )
            materials[name] = material.model_copy(update={"reflectance": held})
        return scene.model_copy(update={"materials": materials})

    # ------------------------------------------------------------------ SpectrumResolver

    def _check_in_pack(self, document: str, path: str) -> None:
        """Under ``strict_spectra``, refuse bands that reach past the pack: all they could
        read there is a held end value."""
        self._run_view()
        assert self.pack is not None  # noqa: S101 - _run_view checked
        low, high = self.pack.grid.start_nm, self.pack.grid.stop_nm
        outside = [
            f"{number} ({a:g} to {b:g} nm)"
            for number, (a, b) in enumerate(self.needed_nm, start=1)
            if a < low - _IN_PACK_TOL_NM or b > high + _IN_PACK_TOL_NM
        ]
        if outside:
            shown = ", ".join(outside[:6]) + (
                f" and {len(outside) - 6} more" if len(outside) > 6 else ""
            )
            raise SpecValidationError(
                [
                    Issue(
                        document,
                        path,
                        IssueCode.UNKNOWN_REFERENCE,
                        f"strict_spectra: band {shown} reads beyond the material pack "
                        f"({low:g} to {high:g} nm), where only a held end value exists; set "
                        "strict_spectra: false to hold it (it is recorded), or use a sensor "
                        "without bands there",
                    )
                ]
            )

    def spectrum(self, spectrum_id: str) -> Curve:
        view = self._run_view()
        row = next(i for i, r in enumerate(view.records) if r.spectrum_id == spectrum_id)
        record = view.records[row]
        self.used[spectrum_id] = SpectrumSource(spectrum_id, record.license, record.citation)
        self._record_fills(spectrum_id, view, row, "reflectance")
        # measurement noise leaves some values slightly negative
        values = np.clip(np.asarray(view.values[row], dtype=np.float64), 0.0, 1.0)
        return Curve(f"pack:{spectrum_id}", self.wavelength_nm, values)

    def whole(self, curve: Curve) -> Curve:
        """A library spectrum over all the pack holds of it, whatever this run needs; any
        other curve as it is."""
        kind, _, spectrum_id = curve.key.partition(":")
        if kind != "pack":
            return curve
        assert self.pack is not None  # noqa: S101 - a pack curve came from it
        row = next(i for i, r in enumerate(self.pack.records) if r.spectrum_id == spectrum_id)
        values = np.clip(np.asarray(self.pack.values[row], dtype=np.float64), 0.0, 1.0)
        return Curve(f"whole:{spectrum_id}", self.pack.grid.wavelength_nm, values)

    def transmittance(self, reflectance: Curve) -> Curve | None:
        """The measured transmittance of the same leaf, for a library spectrum that has one.
        Where the two sum to more than 1 the transmittance is lowered (and reported)."""
        kind, _, spectrum_id = reflectance.key.partition(":")
        if kind != "pack":
            return None
        if self._pairs is None:
            from orss.materials.starter import load_starter_definition

            self._pairs = load_starter_definition().leaf_pairs()
        pair = self._pairs.get(spectrum_id)
        if pair is None:
            return None
        view = self._leaves()
        row = next((i for i, r in enumerate(view.records) if r.spectrum_id == pair), None)
        if row is None:
            raise SpecValidationError(
                [
                    Issue(
                        "scene",
                        "/materials",
                        IssueCode.UNKNOWN_REFERENCE,
                        f"the leaf pack has no transmittance {pair!r} covering this run",
                        pair,
                    )
                ]
            )
        values = np.clip(np.asarray(view.values[row], dtype=np.float64), 0.0, 1.0)
        excess = np.nan_to_num(values + reflectance.values) - 1.0
        if excess.max(initial=0.0) > 1e-6:
            worst = int(np.argmax(excess))
            self.issues[f"leaf:{pair}"] = (
                f"leaf transmittance {pair!r} and its reflectance sum to "
                f"{1 + excess[worst]:.4f} at {self.wavelength_nm[worst]:g} nm; the "
                "transmittance was lowered to 1 - reflectance where they exceed 1"
            )
            values = np.where(excess > 0, 1.0 - reflectance.values, values)
        record = view.records[row]
        self.used[f"leaf:{pair}"] = SpectrumSource(pair, record.license, record.citation)
        self._record_fills(f"leaf:{pair}", view, row, "transmittance")
        # its own key: curves with one key are one spectrum to the renderer
        return Curve(f"leaf:{pair}", self.wavelength_nm, values)

    def _leaves(self) -> RunView:
        if self._leaf_view is None:
            if self.leaf_pack is None:
                self.leaf_pack = self._open_leaves()
            if self.leaf_pack is None:
                raise SpecValidationError(
                    [
                        Issue(
                            "scene",
                            "/materials",
                            IssueCode.MISSING_DEPENDENCY,
                            "the scene has leaf surfaces and there is no leaf transmittance "
                            "pack, without which they would be opaque: fetch the spectra with "
                            "`orss data get openspeclib`, or give one with --leaf-pack (or set "
                            "ORSS_LEAF_PACK or ORSS_OPENSPECLIB_DIR)",
                        )
                    ]
                )
            self._leaf_view = self._for_run(self.leaf_pack)
        return self._leaf_view

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        from orss.materials.sampling import ClassSampler, SamplingOptions

        view, members = self._classes(class_id)
        name = members[int(rng.integers(len(members)))]
        sampler = ClassSampler(view, int(rng.integers(2**63)))
        try:
            (drawn,) = sampler.draw(name)
        except MixedScaleError:
            warning = _warning(
                "scene",
                "/materials",
                f"class {name!r} holds spectra of more than one measurement scale; drawn from all",
            )
            if warning not in self.warnings:
                self.warnings.append(warning)
            (drawn,) = sampler.draw(name, options=SamplingOptions(mixed_scales=True))
        return self.spectrum(drawn.record.spectrum_id)

    def surroundings(self, source: SpectrumSpec, seed: int) -> FloatArray:
        """The albedo of the run's surroundings on the transfer grid."""
        grid = self.wavelength_nm
        self.check(source, "run", "/surroundings/reflectance")
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5355]))
        if isinstance(source, ConstantSpectrum):
            return np.full(grid.size, source.value)
        if isinstance(source, TabulatedSpectrum):
            if source.wavelength_nm[0] > grid[0] or source.wavelength_nm[-1] < grid[-1]:
                self.warnings.append(
                    _warning(
                        "run",
                        "/surroundings/reflectance",
                        "the table stops short of the transfer grid; its end values are held",
                    )
                )
            return np.asarray(np.interp(grid, source.wavelength_nm, source.values))
        if isinstance(source, ClassSpectrum):
            return np.asarray(self.draw(source.class_id, rng).values)
        ids = source.spectrum_ids
        return np.asarray(self.spectrum(ids[int(rng.integers(len(ids)))]).values)
