"""WP-1.4e item 8: the public API of ``orss.atmosphere``."""

from __future__ import annotations

import inspect
import math
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import pytest

import orss.atmosphere as atmosphere
from orss.errors import AtmosphereError

EXPECTED = {
    # data model
    "AtmosphereState",
    "SunViewGeometry",
    "AtmosphereTables",
    "Backend",
    "SkyBasis",
    "IsotropicSky",
    "LineProducts",
    "NoAtmosphereBackend",
    "register_sky_basis",
    "sky_basis_from_spec",
    # the sun
    "SolarPosition",
    "solar_position",
    "direction_vector",
    "angles_from_vector",
    "DEFAULT_DELTA_T_S",
    "SolarSpectrum",
    "synthetic_solar_irradiance",
    "solar_irradiance_from_arrays",
    "load_solar_irradiance_text",
    # backend and cache
    "AnalyticBackend",
    "DiscreteOrdinatesBackend",
    "TabulatedSky",
    "PointSolution",
    "default_backend",
    "TableCache",
    "cache_key",
    "CACHE_FORMAT_VERSION",
    # the view lattice (WP-1.14a)
    "ViewNode",
    "ALL_VIEW_NODES",
    "view_stencil",
    "interpolate_tables",
}


def test_all_lists_exactly_the_public_names() -> None:
    """Item 8: __all__ is the agreed list, without duplicates, and nothing else is public API."""
    assert len(atmosphere.__all__) == len(set(atmosphere.__all__))
    assert set(atmosphere.__all__) == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_exported_name_exists_and_is_documented(name: str) -> None:
    """Item 8: each exported name exists; each class and function has its own docstring;
    each constant is described in the package docstring."""
    assert hasattr(atmosphere, name)
    obj = getattr(atmosphere, name)
    if inspect.isclass(obj) or inspect.isfunction(obj):
        doc = obj.__dict__.get("__doc__") if inspect.isclass(obj) else obj.__doc__
        assert isinstance(doc, str)
        # A dataclass without a docstring gets an auto-generated "Name(field, ...)" one.
        assert not doc.startswith(f"{name}(")
        assert len(doc.split()) >= 5
    else:
        assert name in (atmosphere.__doc__ or "")


def test_package_docstring_mentions_every_name() -> None:
    """Item 8: the package docstring is an index of the API."""
    doc = atmosphere.__doc__ or ""
    missing = [n for n in EXPECTED if n not in doc]
    assert not missing, missing


def test_importing_the_package_does_not_import_pvlib() -> None:
    """Item 8: pvlib is a test-only dependency; importing orss.atmosphere must not need it."""
    code = (
        "import sys\n"
        "import orss.atmosphere\n"
        "assert 'pvlib' not in sys.modules, 'pvlib was imported'\n"
        "print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    assert out.stdout.strip() == "ok"


def test_every_exception_derives_from_atmosphere_error() -> None:
    """Item 7: every exception class in orss.errors that the atmosphere package raises
    derives from AtmosphereError (the solar position errors were re-parented)."""
    from orss import errors

    for name in (
        "SolarPositionError",
        "InvalidTimeError",
        "NaiveDatetimeError",
        "NonUtcTimezoneError",
        "YearOutOfRangeError",
        "InvalidLatitudeError",
        "InvalidLongitudeError",
        "NonFiniteInputError",
        "InvalidVectorError",
        "InvalidAtmosphereStateError",
        "InvalidGeometryError",
        "TableShapeError",
        "TableValueError",
        "UnsupportedArrayTypeError",
        "TableConsistencyError",
        "CacheError",
        "CacheDirectoryError",
        "CacheEntryPathError",
        "UnsupportedSkyBasisError",
        "SkyBasisRegistryError",
        "InvalidSkyBasisSpecError",
        "BackendResultMismatchError",
        "InvalidSolarSpectrumError",
        "OutsideAnalyticValidityError",
        "SolarSpectrumFileError",
        "SolarSpectrumFileNotFoundError",
    ):
        assert issubclass(getattr(errors, name), AtmosphereError), name


def test_end_to_end_from_a_time_and_a_site() -> None:
    """Item 8: written as user code. From a UTC time and a site: the solar position, the
    geometry, no-atmosphere tables, and then the global horizontal irradiance and the sky
    radiance in a direction. Oracles are closed forms: with no atmosphere GHI is
    E_1AU(lambda) cos(zenith) / d^2 and the sky is dark."""
    from orss.atmosphere import (
        AtmosphereState,
        NoAtmosphereBackend,
        SunViewGeometry,
        solar_position,
        synthetic_solar_irradiance,
    )
    from orss.core import SpectralGrid

    when = datetime(2024, 3, 20, 12, 0, tzinfo=UTC)  # near the equinox, solar noon at 0 E
    position = solar_position(when, latitude_deg=40.0, longitude_deg=0.0)
    geometry = SunViewGeometry.from_solar_position(
        position, view_zenith_deg=0.0, view_azimuth_deg=0.0
    )
    grid = SpectralGrid.regular(400.0, 900.0, 5.0)
    solar = synthetic_solar_irradiance()
    state = AtmosphereState(
        surface_pressure_hpa=1013.25,
        aod_550nm=0.1,
        angstrom_exponent=1.3,
        aerosol_single_scattering_albedo=0.95,
        aerosol_asymmetry=0.7,
    )
    tables = NoAtmosphereBackend(solar).compute(state, geometry, grid)

    ghi = tables.global_horizontal_irradiance_w_m2_nm()
    sky = tables.sky_radiance_w_m2_sr_nm(zenith_deg=45.0, azimuth_deg=180.0)

    # Equinox noon at latitude 40: the sun is 40 degrees from the zenith (declination ~0,
    # equation of time -7 min changes the hour angle by 1.8 degrees, so zenith within 3 deg).
    assert geometry.solar_zenith_deg == pytest.approx(40.0, abs=3.0)
    expected = solar.on_grid(grid).values * math.cos(math.radians(geometry.solar_zenith_deg))
    expected = expected / geometry.earth_sun_distance_au**2
    # One cos and one division on top of the 1 AU values: rounding 1e-16; 1e-13 is margin.
    assert ghi == pytest.approx(expected, rel=1e-13, abs=0)
    assert ghi.shape == (grid.size,)
    assert sky.shape == (grid.size,)
    assert not sky.any()
    assert tables.approximation == "none"
    assert tables.solar_is_synthetic is True
    assert np.all(ghi > 0.0)


def test_importing_the_package_or_its_spec_does_not_load_numpy() -> None:
    """The package's names are imported on first use: `orss.atmosphere.spec` must stay light.

    Run in a fresh interpreter, because this test process has NumPy loaded already.
    """
    import subprocess
    import sys

    code = (
        "import sys, orss.atmosphere, orss.atmosphere.spec;"
        "assert 'numpy' not in sys.modules, 'numpy was imported';"
        "from orss.atmosphere import AtmosphereTables, solar_position;"
        "assert 'numpy' in sys.modules;"
        "assert 'AtmosphereTables' in dir(orss.atmosphere);"
        "print('ok')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_unknown_attribute_raises_attribute_error() -> None:
    """A name the package does not export is an AttributeError naming the module, as usual."""
    import pytest

    import orss.atmosphere

    with pytest.raises(AttributeError, match=r"orss\.atmosphere"):
        orss.atmosphere.no_such_name  # noqa: B018


def test_exported_function_and_the_sun_submodule_in_every_import_order() -> None:
    """Item 4: the submodule is `sun`; `orss.atmosphere.solar_position` is the function in
    every import order and `import orss.atmosphere.sun as s` binds the module (fresh
    interpreters)."""
    import subprocess
    import sys

    for first in (
        "import orss.atmosphere.model",
        "import orss.atmosphere.sun",
        "from orss.atmosphere.sun import SolarPosition",
        "from orss.atmosphere import solar_position",
        "import orss.atmosphere.sun as s; s.direction_vector",
    ):
        code = (
            f"{first}\n"
            "import orss.atmosphere as a\n"
            "import orss.atmosphere.sun as s\n"
            "from orss.atmosphere import solar_position\n"
            "assert callable(solar_position) and callable(a.solar_position), type(solar_position)\n"
            "from orss.atmosphere.sun import solar_position as direct\n"
            "assert solar_position is direct is s.solar_position\n"
            "assert callable(s.direction_vector)\n"
            "assert a.sun is s\n"
            "print('ok')\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, (first, done.stderr)
        assert done.stdout.strip() == "ok"


def test_package_module_class_is_not_swapped_and_dir_lists_exports_first() -> None:
    """Item 4: the package module is a plain module, and `dir()` lists every exported name
    before any of them has been accessed (fresh interpreter)."""
    import subprocess
    import sys

    code = (
        "import sys, types, orss.atmosphere as a\n"
        "assert type(a) is types.ModuleType, type(a)\n"
        "names = set(dir(a))\n"
        "missing = [n for n in a.__all__ if n not in names]\n"
        "assert not missing, missing\n"
        "assert 'numpy' not in sys.modules\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
