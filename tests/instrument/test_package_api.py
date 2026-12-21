"""WP-1.6b items 7 and 8: the lazy exports, the single gain field, and docstring hygiene."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import pkgutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from instrument_kit import make_params, sensor_doc

import orss.instrument as instrument
from orss.errors import InvalidInstrumentParameterError
from orss.instrument import (
    DetectorParameters,
    default_gain_electrons_per_dn,
    detector_parameters_from_spec,
    max_dn_for_bit_depth,
)
from orss.instrument.spec import SensorSpec

# ----------------------------------------------------------------------------- lazy exports


def test_all_and_the_lazy_table_list_the_same_names() -> None:
    """Item 7: ``set(__all__) == set(_MODULE_OF)`` (a name in one and not the other would be
    importable but undocumented, or advertised but missing), and ``__all__`` has no duplicates."""
    assert set(instrument.__all__) == set(instrument._MODULE_OF)
    assert len(instrument.__all__) == len(set(instrument.__all__))


@pytest.mark.parametrize("name", sorted(instrument.__all__))
def test_every_exported_name_resolves_to_its_modules_object(name: str) -> None:
    """Item 7: each name resolves lazily, to the object defined in the module the table names."""
    module = importlib.import_module(instrument._MODULE_OF[name])
    assert hasattr(module, name), f"{instrument._MODULE_OF[name]} does not define {name}"
    assert getattr(instrument, name) is getattr(module, name)
    assert name in module.__all__ or not name[0].islower() or name in dir(module)


def test_no_exported_name_equals_a_submodule_name() -> None:
    """Item 7: an exported name equal to a submodule name would be shadowed by (or would shadow)
    the submodule depending on import order."""
    submodules = {m.name for m in pkgutil.iter_modules(instrument.__path__)}
    assert {"noise", "params", "pipeline", "radiance", "snr", "streams", "spec", "limits"} <= (
        submodules
    )
    assert not set(instrument.__all__) & submodules


def test_dir_lists_the_module_globals_and_the_exports() -> None:
    """Item 7: ``dir(orss.instrument)`` is the module's globals plus the lazy exports, sorted,
    before any of them has been imported."""
    listed = dir(instrument)
    assert listed == sorted(listed)
    assert set(instrument.__all__) <= set(listed)
    assert set(vars(instrument)) <= set(listed)
    assert "__getattr__" in listed
    assert "_MODULE_OF" in listed


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no_such_name"):
        instrument.no_such_name  # noqa: B018


def test_importing_the_package_does_not_import_numpy_or_the_numerical_modules() -> None:
    """The sensor-document models must import without NumPy: ``import orss.instrument.spec``
    in a fresh interpreter loads none of the numerical modules."""
    code = (
        "import sys, orss.instrument.spec;"
        "bad = [m for m in ('numpy', 'scipy', 'orss.core', 'orss.instrument.noise',"
        " 'orss.instrument.radiance', 'orss.instrument._validate') if m in sys.modules];"
        "print(bad)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------------ the gain field


def test_the_gain_has_one_field_holding_the_resolved_float() -> None:
    """Item 7: ``gain_electrons_per_dn`` is the only gain name; no ``gain_e_per_dn``; the field
    always holds the resolved float (default full well / (2^bits - 1))."""
    names = {f.name for f in dataclasses.fields(DetectorParameters)}
    assert "gain_electrons_per_dn" in names
    assert not any("gain_e_per" in n for n in names)
    params = make_params()
    assert not hasattr(params, "gain_e_per_dn")
    assert type(params.gain_electrons_per_dn) is float
    assert params.gain_electrons_per_dn == pytest.approx(100_000.0 / 65_535, rel=1e-15, abs=0)
    resolved = make_params(gain_electrons_per_dn=None)
    assert resolved.gain_electrons_per_dn == params.gain_electrons_per_dn
    with pytest.raises(InvalidInstrumentParameterError, match="gain_electrons_per_dn"):
        make_params(gain_electrons_per_dn=float("nan"))  # NaN is refused, not read as the default
    explicit = make_params(gain_electrons_per_dn=3.5)
    assert explicit.gain_electrons_per_dn == 3.5
    assert dataclasses.replace(explicit, bit_depth=12).gain_electrons_per_dn == 3.5


@pytest.mark.parametrize("bit_depth", [1, 2, 8, 12, 16, 24, 32])
def test_gain_default_and_max_dn_have_one_source_which_agrees_with_the_sensor_document(
    bit_depth: int,
) -> None:
    """Item 7: ``default_gain_electrons_per_dn`` / ``max_dn_for_bit_depth`` are the one place the
    package computes them; the parameters built from a sensor document use them, and the
    document's own rule (full well / (2^bits - 1), the text of its ``gain_electrons_per_dn``
    description) gives the same number."""
    assert max_dn_for_bit_depth(bit_depth) == 2**bit_depth - 1
    spec = SensorSpec.model_validate(
        sensor_doc(bit_depth=bit_depth, full_well_electrons=123_456.0, bias_dn=0.0)
    )
    assert spec.detector.gain_electrons_per_dn is None
    assert "2**bit_depth - 1" in str(type(spec.detector).model_fields["gain_electrons_per_dn"])
    params = detector_parameters_from_spec(spec)
    expected = 123_456.0 / (2**bit_depth - 1)
    assert params.gain_electrons_per_dn == pytest.approx(expected, rel=1e-15, abs=0)
    assert default_gain_electrons_per_dn(123_456.0, bit_depth) == params.gain_electrons_per_dn
    assert params.max_dn == max_dn_for_bit_depth(bit_depth)
    assert params.max_dn * params.gain_electrons_per_dn == pytest.approx(
        123_456.0, rel=1e-12, abs=0
    )


def test_a_gain_given_in_the_document_is_kept() -> None:
    spec = SensorSpec.model_validate(sensor_doc(gain_electrons_per_dn=7.0))
    assert detector_parameters_from_spec(spec).gain_electrons_per_dn == 7.0


# ------------------------------------------------------------------------ docstring hygiene

PHYSICS_FUNCTIONS = [
    "add_offset_pattern",
    "add_read_noise",
    "analytic_snr",
    "band_photon_radiance",
    "band_radiance",
    "band_responsivity_electrons",
    "collect_charge",
    "dark_current_pattern",
    "detect",
    "detect_block",
    "electrons_to_dn",
    "make_dark_current_map",
    "make_offset_map",
    "make_prnu_map",
    "offset_pattern",
    "photon_band_weights",
    "prnu_pattern",
    "signal_electrons",
    "simulate_dn",
    "simulate_dn_block",
    "snr_for_radiance",
    "detector_parameters_from_spec",
]


def _public_callable(name: str) -> Any:
    if name == "noise_equivalent_radiance":
        return instrument.SnrResult.noise_equivalent_radiance
    return getattr(instrument, name)


@pytest.mark.parametrize("name", [*PHYSICS_FUNCTIONS, "noise_equivalent_radiance"])
def test_physics_docstrings_give_equation_units_validity_and_reference(name: str) -> None:
    """Item 8 / CLAUDE.md: every public physics function's docstring states the equation (or says
    where it is stated), the units, the validity range and a reference. Checked by keyword; the
    wording is reviewed by hand."""
    doc = inspect.getdoc(_public_callable(name)) or ""
    text = doc.lower()
    assert "equation" in text or "dn =" in text or "e =" in text, f"{name}: equation"
    assert any(u in text for u in ("electrons", "w m^-2", "photons", "dimensionless", "dn")), (
        f"{name}: units"
    )
    assert "validity" in text or "valid" in text or "assumes" in text, f"{name}: validity"
    assert "reference" in text, f"{name}: reference"


def test_noise_equivalent_radiance_documents_zero_signal_and_saturation() -> None:
    """Item 8: ``S = 0`` gives infinity and a saturated band NaN, and the docstring says so (and
    the behaviour is real)."""
    doc = inspect.getdoc(instrument.SnrResult.noise_equivalent_radiance) or ""
    assert "infinity" in doc
    assert "NaN" in doc
    assert "saturated" in doc
    params = make_params()
    result = instrument.analytic_snr(np.array([0.0, 1_000.0, 1e9]), params)
    nel = result.noise_equivalent_radiance(np.array([0.1, 0.1, 0.1]))
    assert np.isinf(nel[0])
    assert np.isfinite(nel[1])
    assert np.isnan(nel[2])


@pytest.mark.parametrize("name", sorted(instrument.__all__))
def test_every_public_name_has_a_docstring(name: str) -> None:
    obj = getattr(instrument, name)
    if inspect.isfunction(obj) or inspect.isclass(obj):
        assert (inspect.getdoc(obj) or "").strip(), name


@pytest.mark.parametrize("name", [*PHYSICS_FUNCTIONS, "noise_equivalent_radiance"])
def test_thread_safety_is_documented_for_every_public_function(name: str) -> None:
    """Item 6: each public function's docstring, or its module's, states its thread safety."""
    func = _public_callable(name)
    module = sys.modules[func.__module__]
    text = ((inspect.getdoc(func) or "") + (module.__doc__ or "")).lower()
    assert "thread safety" in text, name
