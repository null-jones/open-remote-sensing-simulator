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
from orss.scene.spec import (
    ClassSpectrum,
    ConstantSpectrum,
    LibrarySpectrum,
    Material,
    TabulatedSpectrum,
)
from orss.scene.spec.models import SpectrumSource as SpectrumSpec
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue, json_pointer

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack
    from orss.materials.runview import RunView
    from orss.scene.spec import SceneSpec

__all__ = ["RunSpectra", "needs_pack", "used_materials"]

FloatArray = NDArray[np.float64]


def used_materials(scene: SceneSpec) -> tuple[str, ...]:
    """Ids of the materials the ground and the objects of an expanded scene use, sorted."""
    used = {scene.ground.material}
    for item in scene.objects.values():
        used.update(item.slots.values() if item.slots else ())
        if item.material is not None:
            used.add(item.material)
    return tuple(sorted(used))


def needs_pack(scene: SceneSpec, surroundings: SpectrumSpec | None = None) -> bool:
    """Whether any material used by the scene (or the surroundings) comes from a pack."""
    # A layered surface cannot be rendered yet, so plan_run refuses it: no pack is loaded.
    found = [scene.materials[name] for name in used_materials(scene)]
    sources = [m.reflectance for m in found if isinstance(m, Material)]
    if surroundings is not None:
        sources.append(surroundings)
    return any(isinstance(s, ClassSpectrum | LibrarySpectrum) for s in sources)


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
        for part in view.bridged[row]:
            self.fills[f"{key}:{part.low_nm:09.3f}"] = {
                "class": record.class_name,
                "spectrum_id": record.spectrum_id,
                "quantity": quantity,
                "range_nm": [part.low_nm, part.high_nm],
                "width_nm": part.width_nm,
                "method": part.method,
                "typical_error_p95": part.error_p95,
            }

    def _for_run(self, pack: MaterialPack) -> RunView:
        from orss.materials import OPAQUE_WATER_VAPOUR_NM, GapBridge

        low, high = pack.grid.start_nm, pack.grid.stop_nm
        needed = [(max(a, low), min(b, high)) for a, b in self.needed_nm if a < high and b > low]
        return pack.for_run(
            SpectralGrid(self.wavelength_nm),
            needed or [(low, high)],
            leave_out_nm=OPAQUE_WATER_VAPOUR_NM,
            fill="linear",
            bridge=None if self.strict else GapBridge(),
        )

    def _run_view(self) -> RunView:
        if self._view is None:
            if self.pack is None:
                raise SpecValidationError(
                    [
                        Issue(
                            "scene",
                            "/materials",
                            IssueCode.UNKNOWN_REFERENCE,
                            "this run takes spectra from a material pack; give one with --pack "
                            "(or set ORSS_MATERIAL_PACK), or set ORSS_OPENSPECLIB_DIR to build "
                            "the starter pack",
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

    def _classes(self, class_id: str) -> list[str]:
        available = sorted({r.class_name for r in self._run_view().records})
        if class_id.endswith(".*"):
            return [c for c in available if c.startswith(class_id[:-1])]
        return [class_id] if class_id in available else []

    def check(self, source: SpectrumSpec, document: str, path: str) -> None:
        """Refuse a class or library source the run cannot draw from."""
        if isinstance(source, ClassSpectrum):
            if not self._classes(source.class_id):
                available = sorted({r.class_name for r in self._run_view().records})
                raise SpecValidationError(
                    [
                        Issue(
                            document,
                            f"{path}/class",
                            IssueCode.UNKNOWN_REFERENCE,
                            f"no spectrum of class {source.class_id!r} in the material pack "
                            f"covers this run; it has {', '.join(available)}",
                            source.class_id,
                        )
                    ]
                )
        elif isinstance(source, LibrarySpectrum):
            have = {r.spectrum_id for r in self._run_view().records}
            missing = [i for i in source.spectrum_ids if i not in have]
            if missing:
                raise SpecValidationError(
                    [
                        Issue(
                            document,
                            f"{path}/spectrum_ids",
                            IssueCode.UNKNOWN_REFERENCE,
                            f"spectrum {missing[0]!r} is not in the material pack, or is not "
                            "measured over the wavelengths this run needs",
                            missing[0],
                        )
                    ]
                )

    def prepare(self, scene: SceneSpec) -> SceneSpec:
        """Check every material used and hold the ends of tables that stop short of the
        transfer grid (the renderer never extrapolates)."""
        low, high = float(self.wavelength_nm[0]), float(self.wavelength_nm[-1])
        materials = dict(scene.materials)
        for name in used_materials(scene):
            material = materials[name]
            if not isinstance(material, Material):
                raise SpecValidationError(
                    [
                        Issue(
                            "scene",
                            json_pointer(["materials", name]),
                            IssueCode.UNSUPPORTED_BY_BACKEND,
                            "layered surfaces are described by scenes but the renderer cannot "
                            "draw them yet; give this material one reflectance",
                        )
                    ]
                )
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

    def spectrum(self, spectrum_id: str) -> Curve:
        view = self._run_view()
        row = next(i for i, r in enumerate(view.records) if r.spectrum_id == spectrum_id)
        record = view.records[row]
        self.used[spectrum_id] = SpectrumSource(spectrum_id, record.license, record.citation)
        self._record_fills(spectrum_id, view, row, "reflectance")
        # measurement noise leaves some values slightly negative
        values = np.clip(np.asarray(view.values[row], dtype=np.float64), 0.0, 1.0)
        return Curve(f"pack:{spectrum_id}", self.wavelength_nm, values)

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
                            IssueCode.UNKNOWN_REFERENCE,
                            "the scene has leaf surfaces and there is no leaf transmittance "
                            "pack, without which they would be opaque: give one with "
                            "--leaf-pack (or set ORSS_LEAF_PACK), or set ORSS_OPENSPECLIB_DIR",
                        )
                    ]
                )
            self._leaf_view = self._for_run(self.leaf_pack)
        return self._leaf_view

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        from orss.materials.sampling import ClassSampler, SamplingOptions

        members = self._classes(class_id)
        name = members[int(rng.integers(len(members)))]
        sampler = ClassSampler(self._run_view(), int(rng.integers(2**63)))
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
