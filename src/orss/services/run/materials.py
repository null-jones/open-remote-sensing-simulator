"""Turn a scene's materials into reflectance spectra on the transfer grid.

Every random choice (a spectrum of a class, one of several library ids) comes from the run seed,
keyed by material id and instance id, so it does not depend on the order of anything.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from orss.core import SpectralGrid
from orss.errors import MixedScaleError, SpecValidationError, UnknownMaterialClassError
from orss.io import SpectrumSource
from orss.scene.spec import ClassSpectrum, ConstantSpectrum, LibrarySpectrum, TabulatedSpectrum
from orss.scene.spec.models import SpectrumSource as SpectrumSpec
from orss.services.run.renderer import Surface
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue, json_pointer

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack
    from orss.materials.runview import RunView
    from orss.scene.spec import SceneSpec

__all__ = ["ResolvedMaterials", "needs_pack", "resolve_materials"]

FloatArray = NDArray[np.float64]


@dataclass
class ResolvedMaterials:
    """The surfaces of a scene, their names, and what was used to make them."""

    surfaces: dict[str, Surface]
    ground: Surface
    material_names: tuple[str, ...]
    class_names: tuple[str, ...]
    instance_names: dict[int, str]
    spectra: tuple[SpectrumSource, ...] = ()
    draws: dict[str, dict[str, str]] = field(default_factory=dict)
    surroundings: FloatArray | None = None
    warnings: tuple[Issue, ...] = ()


def needs_pack(scene: SceneSpec, surroundings: SpectrumSpec | None = None) -> bool:
    """Whether any material used by the scene (or the surroundings) comes from a pack."""
    used = {scene.ground.material}
    for item in scene.objects.values():
        used.update(item.slots.values() if item.slots else ())
        if item.material is not None:
            used.add(item.material)
    sources = [scene.materials[name].reflectance for name in used]
    if surroundings is not None:
        sources.append(surroundings)
    return any(isinstance(s, ClassSpectrum | LibrarySpectrum) for s in sources)


def _words(*parts: str) -> list[int]:
    digest = hashlib.sha256("\x00".join(parts).encode()).digest()
    return [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 16, 4)]


class _Resolver:
    def __init__(
        self,
        scene: SceneSpec,
        wavelength_nm: FloatArray,
        seed: int,
        pack: MaterialPack | None,
        needed_nm: Sequence[tuple[float, float]],
    ) -> None:
        self.scene = scene
        self.wavelength_nm = wavelength_nm
        self.seed = seed
        self.pack = pack
        self.needed_nm = needed_nm
        self._view: RunView | None = None
        self.used: dict[str, SpectrumSource] = {}
        self.draws: dict[str, dict[str, str]] = {}
        self.warnings: list[Issue] = []
        self.mixed: set[str] = set()

    # ------------------------------------------------------------------ the pack

    def view(self) -> RunView:
        if self._view is None:
            from orss.materials import OPAQUE_WATER_VAPOUR_NM

            assert self.pack is not None  # noqa: S101 - checked by the caller
            low, high = self.pack.grid.start_nm, self.pack.grid.stop_nm
            needed = [
                (max(a, low), min(b, high)) for a, b in self.needed_nm if a < high and b > low
            ]
            clipped = any(a < low or b > high for a, b in self.needed_nm)
            if clipped:
                self.warnings.append(
                    Issue(
                        "run",
                        "/spectral_grid",
                        IssueCode.APPROXIMATED,
                        f"the material pack covers {low:g} to {high:g} nm; outside it every "
                        "library spectrum holds its end value",
                        severity=Severity.WARNING,
                    )
                )
            self._view = self.pack.for_run(
                SpectralGrid(self.wavelength_nm),
                needed or [(low, high)],
                leave_out_nm=OPAQUE_WATER_VAPOUR_NM,
                fill="linear",
            )
        return self._view

    def _record(self, spectrum_id: str, record: object) -> None:
        self.used[spectrum_id] = SpectrumSource(
            spectrum_id,
            record.license,  # type: ignore[attr-defined]
            record.citation,  # type: ignore[attr-defined]
        )

    def _refuse(self, path: str, code: IssueCode, message: str) -> SpecValidationError:
        return SpecValidationError([Issue("scene", path, code, message)])

    def _draw_class(self, class_id: str, key: list[int], path: str) -> tuple[str, FloatArray]:
        from orss.materials.sampling import ClassSampler, SamplingOptions

        view = self.view()
        available = sorted({r.class_name for r in view.records})
        if class_id.endswith(".*"):
            members = [c for c in available if c.startswith(class_id[:-1])]
        else:
            members = [class_id] if class_id in available else []
        if not members:
            raise self._refuse(
                path,
                IssueCode.UNKNOWN_REFERENCE,
                f"no spectrum of class {class_id!r} in the material pack covers this run; the "
                f"pack has {', '.join(available)}",
            )
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, *key]))
        name = members[int(rng.integers(len(members)))]
        sampler = ClassSampler(view, np.random.SeedSequence([self.seed, *key, 1]))
        try:
            (spectrum,) = sampler.draw(name)
        except MixedScaleError:
            self.mixed.add(name)
            (spectrum,) = sampler.draw(name, options=SamplingOptions(mixed_scales=True))
        except UnknownMaterialClassError as exc:  # pragma: no cover - members come from the view
            raise self._refuse(path, IssueCode.UNKNOWN_REFERENCE, str(exc)) from None
        identifier = spectrum.record.spectrum_id
        self._record(identifier, spectrum.record)
        return identifier, np.asarray(spectrum.values, dtype=np.float64)

    def _library(self, ids: Sequence[str], key: list[int], path: str) -> tuple[str, FloatArray]:
        view = self.view()
        have = {r.spectrum_id: row for row, r in enumerate(view.records)}
        missing = [i for i in ids if i not in have]
        if missing:
            raise self._refuse(
                path,
                IssueCode.UNKNOWN_REFERENCE,
                f"spectrum {missing[0]!r} is not in the material pack, or is not measured over "
                "the wavelengths this run needs",
            )
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, *key]))
        identifier = ids[int(rng.integers(len(ids)))]
        row = have[identifier]
        self._record(identifier, view.records[row])
        return identifier, np.asarray(view.values[row], dtype=np.float64)

    # ------------------------------------------------------------------ spectra

    def spectrum(
        self, source: SpectrumSpec, name: str, instance: int, path: str
    ) -> FloatArray:
        """The albedo of one use of a material (instance 0 is the ground)."""
        grid = self.wavelength_nm
        if isinstance(source, ConstantSpectrum):
            return np.full(grid.size, source.value)
        if isinstance(source, TabulatedSpectrum):
            low, high = source.wavelength_nm[0], source.wavelength_nm[-1]
            if low > grid[0] or high < grid[-1]:
                self.warnings.append(
                    Issue(
                        "scene",
                        path,
                        IssueCode.APPROXIMATED,
                        f"tabulated from {low:g} to {high:g} nm; the end values are held over "
                        f"the rest of the transfer grid ({grid[0]:g} to {grid[-1]:g} nm)",
                        severity=Severity.WARNING,
                    )
                )
            return np.asarray(np.interp(grid, source.wavelength_nm, source.values))
        per_instance = getattr(source, "draw", "per_instance") == "per_instance"
        key = _words(name, str(instance) if per_instance else "scene")
        if isinstance(source, ClassSpectrum):
            identifier, values = self._draw_class(source.class_id, key, path)
        else:
            assert isinstance(source, LibrarySpectrum)  # noqa: S101
            identifier, values = self._library(source.spectrum_ids, key, path)
        self.draws.setdefault(name, {})[str(instance) if per_instance else "scene"] = identifier
        return values


def resolve_materials(
    scene: SceneSpec,
    *,
    wavelength_nm: FloatArray,
    seed: int,
    pack: MaterialPack | None,
    needed_nm: Sequence[tuple[float, float]],
    surroundings: SpectrumSpec | None = None,
) -> ResolvedMaterials:
    """Reflectance of the ground and every object of an expanded scene.

    Args:
        scene: with its scatter already expanded.
        wavelength_nm: the transfer grid.
        seed: the run's seed.
        pack: needed if :func:`needs_pack`.
        needed_nm: wavelength ranges a library spectrum must be measured over.
        surroundings: a spectrum source for the background, or ``None``.

    Raises:
        SpecValidationError: a pack is needed and none was given, or a class or spectrum is not
            available for this run.
    """
    if pack is None and needs_pack(scene, surroundings):
        raise SpecValidationError(
            [
                Issue(
                    "scene",
                    "/materials",
                    IssueCode.UNKNOWN_REFERENCE,
                    "this scene takes spectra from a material pack; give one with --pack (or "
                    "set ORSS_MATERIAL_PACK), or set ORSS_OPENSPECLIB_DIR to build the starter "
                    "pack",
                )
            ]
        )
    resolver = _Resolver(scene, wavelength_nm, seed, pack, needed_nm)
    used = {scene.ground.material}
    for item in scene.objects.values():
        used.update(item.slots.values() if item.slots else ())
        if item.material is not None:
            used.add(item.material)
    materials = tuple(sorted(used))
    material_index = {name: i for i, name in enumerate(materials)}
    classes = tuple(
        sorted({scene.ground.semantic_class, *(o.semantic_class for o in scene.objects.values())})
    )
    class_index = {name: i for i, name in enumerate(classes)}

    def surface(
        instance: int, semantic_class: str, slots: Mapping[str | None, str]
    ) -> Surface:
        reflectance = {
            slot: resolver.spectrum(
                scene.materials[name].reflectance,
                name,
                instance,
                json_pointer(["materials", name, "reflectance"]),
            )
            for slot, name in slots.items()
        }
        return Surface(
            instance,
            class_index[semantic_class],
            reflectance,
            {slot: material_index[name] for slot, name in slots.items()},
        )

    ground = surface(0, scene.ground.semantic_class, {None: scene.ground.material})
    surfaces: dict[str, Surface] = {}
    names = {0: "ground"}
    for key, item in scene.objects.items():
        slots: dict[str | None, str] = dict(item.slots or {})
        if item.material is not None:
            slots[None] = item.material
        surfaces[key] = surface(item.instance_id, item.semantic_class, slots)
        names[item.instance_id] = key
    background = None
    if surroundings is not None:
        background = resolver.spectrum(surroundings, "surroundings", 0, "/surroundings")
    for name in sorted(resolver.mixed):
        resolver.warnings.append(
            Issue(
                "scene",
                "/materials",
                IssueCode.APPROXIMATED,
                f"class {name!r} holds spectra of more than one measurement scale; drawn from all",
                severity=Severity.WARNING,
            )
        )
    return ResolvedMaterials(
        surfaces,
        ground,
        materials,
        classes,
        names,
        tuple(resolver.used[i] for i in sorted(resolver.used)),
        resolver.draws,
        background,
        tuple(dict.fromkeys(resolver.warnings)),
    )
