"""Atmosphere: data model, backends, solar models and the table cache.

**Data model** (:mod:`orss.atmosphere.model`)

* :class:`AtmosphereState`: surface pressure and aerosol parameters (keyword-only, validated).
* :class:`SunViewGeometry`: sun and view directions, Earth-Sun distance, sensor altitude;
  build it from a solar position with :meth:`SunViewGeometry.from_solar_position`.
* :class:`AtmosphereTables`: the atmosphere's side of the ADR-0001 assembly on one spectral
  grid (immutable, validated, serialisable, content-hashed).
* :class:`Backend`: the protocol every atmosphere code implements;
  :class:`NoAtmosphereBackend` is the no-atmosphere limit and
  :class:`~orss.atmosphere.discrete_ordinates.DiscreteOrdinatesBackend`, the multiple-scattering
  backend and the default (:func:`default_backend`), with its tabulated sky shapes
  :class:`~orss.atmosphere.sky.TabulatedSky`; and
  :class:`~orss.atmosphere.analytic.AnalyticBackend`, the single-scattering **preview**.
  With a gas table the tables also carry :class:`LineProducts`.
  :meth:`DiscreteOrdinatesBackend.solve_points` returns a :class:`PointSolution` for the
  monochromatic points of an absorbing gas (:mod:`orss.atmosphere.points`).
* :class:`SkyBasis`, :class:`IsotropicSky` and the registry :func:`register_sky_basis` /
  :func:`sky_basis_from_spec`: the angular sky shapes, identified by name and spec.

**Views** (:mod:`orss.atmosphere.views`)

* :class:`ViewNode`, a point of the fixed lattice of view directions, and the constant
  :data:`ALL_VIEW_NODES`; :meth:`DiscreteOrdinatesBackend.compute_views` returns the tables
  of several nodes from one set of solves, and :func:`~orss.atmosphere.views.interpolate_tables`
  those of a view between them, from the nodes :func:`~orss.atmosphere.views.view_stencil` names.

**Sun** (:mod:`orss.atmosphere.sun`, :mod:`orss.atmosphere.solar_irradiance`)

* :func:`solar_position` (returns a :class:`SolarPosition`), :func:`direction_vector`,
  :func:`angles_from_vector` and the constant :data:`DEFAULT_DELTA_T_S` (the default
  Delta T, seconds, of the position algorithm).
* :class:`SolarSpectrum` (always the irradiance at 1 AU; only the backends apply the
  Earth-Sun distance) and its constructors :func:`synthetic_solar_irradiance`,
  :func:`solar_irradiance_from_arrays` and :func:`load_solar_irradiance_text`.

**Cache** (:mod:`orss.atmosphere.cache`)

* :class:`TableCache`, :func:`cache_key` and the constant :data:`CACHE_FORMAT_VERSION` (the
  version tag of the key and the file format).

Every exception raised on purpose derives from :class:`orss.errors.AtmosphereError`. The
physics, equations and references are in ``docs/science/physics/atmosphere.md``.

The submodule holding the sun functions is named ``sun`` (not ``solar_position``) so that
``import orss.atmosphere.sun`` never collides with the exported function
:func:`solar_position`.

The names above are imported on first use, not when the package is imported, so that
:mod:`orss.atmosphere.spec` (the atmosphere document, which must stay light) can be imported
without loading NumPy.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from orss.atmosphere.analytic import AnalyticBackend
    from orss.atmosphere.cache import CACHE_FORMAT_VERSION, TableCache, cache_key
    from orss.atmosphere.discrete_ordinates import DiscreteOrdinatesBackend, default_backend
    from orss.atmosphere.model import (
        AtmosphereState,
        AtmosphereTables,
        Backend,
        IsotropicSky,
        LineProducts,
        NoAtmosphereBackend,
        SkyBasis,
        SunViewGeometry,
        register_sky_basis,
        sky_basis_from_spec,
    )
    from orss.atmosphere.points import PointSolution
    from orss.atmosphere.sky import TabulatedSky
    from orss.atmosphere.solar_irradiance import (
        SolarSpectrum,
        load_solar_irradiance_text,
        solar_irradiance_from_arrays,
        synthetic_solar_irradiance,
    )
    from orss.atmosphere.sun import (
        DEFAULT_DELTA_T_S,
        SolarPosition,
        angles_from_vector,
        direction_vector,
        solar_position,
    )
    from orss.atmosphere.views import (
        ALL_VIEW_NODES,
        ViewNode,
        interpolate_tables,
        view_stencil,
    )

__all__ = [
    "ALL_VIEW_NODES",
    "CACHE_FORMAT_VERSION",
    "DEFAULT_DELTA_T_S",
    "AnalyticBackend",
    "AtmosphereState",
    "AtmosphereTables",
    "Backend",
    "DiscreteOrdinatesBackend",
    "IsotropicSky",
    "LineProducts",
    "NoAtmosphereBackend",
    "PointSolution",
    "SkyBasis",
    "SolarPosition",
    "SolarSpectrum",
    "SunViewGeometry",
    "TableCache",
    "TabulatedSky",
    "ViewNode",
    "angles_from_vector",
    "cache_key",
    "default_backend",
    "direction_vector",
    "interpolate_tables",
    "load_solar_irradiance_text",
    "register_sky_basis",
    "sky_basis_from_spec",
    "solar_irradiance_from_arrays",
    "solar_position",
    "synthetic_solar_irradiance",
    "view_stencil",
]

# Where each exported name lives; resolved on first access (PEP 562).
_EXPORTS: dict[str, str] = {
    "ALL_VIEW_NODES": "orss.atmosphere.views",
    "ViewNode": "orss.atmosphere.views",
    "interpolate_tables": "orss.atmosphere.views",
    "view_stencil": "orss.atmosphere.views",
    "AnalyticBackend": "orss.atmosphere.analytic",
    "DiscreteOrdinatesBackend": "orss.atmosphere.discrete_ordinates",
    "TabulatedSky": "orss.atmosphere.sky",
    "PointSolution": "orss.atmosphere.points",
    "default_backend": "orss.atmosphere.discrete_ordinates",
    "CACHE_FORMAT_VERSION": "orss.atmosphere.cache",
    "TableCache": "orss.atmosphere.cache",
    "cache_key": "orss.atmosphere.cache",
    "AtmosphereState": "orss.atmosphere.model",
    "AtmosphereTables": "orss.atmosphere.model",
    "Backend": "orss.atmosphere.model",
    "IsotropicSky": "orss.atmosphere.model",
    "LineProducts": "orss.atmosphere.model",
    "NoAtmosphereBackend": "orss.atmosphere.model",
    "SkyBasis": "orss.atmosphere.model",
    "SunViewGeometry": "orss.atmosphere.model",
    "register_sky_basis": "orss.atmosphere.model",
    "sky_basis_from_spec": "orss.atmosphere.model",
    "SolarSpectrum": "orss.atmosphere.solar_irradiance",
    "load_solar_irradiance_text": "orss.atmosphere.solar_irradiance",
    "solar_irradiance_from_arrays": "orss.atmosphere.solar_irradiance",
    "synthetic_solar_irradiance": "orss.atmosphere.solar_irradiance",
    "DEFAULT_DELTA_T_S": "orss.atmosphere.sun",
    "SolarPosition": "orss.atmosphere.sun",
    "angles_from_vector": "orss.atmosphere.sun",
    "direction_vector": "orss.atmosphere.sun",
    "solar_position": "orss.atmosphere.sun",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
