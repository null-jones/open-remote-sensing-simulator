"""WP-1.11 item 2: every ``from_dict`` in ``orss.materials`` raises the package's error for
input that is not valid, naming the field, never ``KeyError``, ``TypeError`` or a bare
``ValueError`` (the package's errors subclass ``ValueError``, so the exact class is asserted)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest

from orss.errors import InvalidSelectionError, MaterialPackFormatError, SamplingError
from orss.materials import (
    COMMERCIAL_REDISTRIBUTABLE,
    ClassRule,
    ProcessingOptions,
    Selection,
)
from orss.materials.licence import LicencePolicy, LicenceRefPin
from orss.materials.report import Exclusion, ExclusionReport, ReasonCode
from orss.materials.sampling import SamplingOptions

SHA = "a" * 64
PIN = {"name": "n", "url": None, "text_sha256": None, "definition_sha256": SHA, "release": "v1"}


def _report() -> dict[str, Any]:
    entry = Exclusion("s", "c", ReasonCode.CONSTANT_VALUES, "CC0-1.0", "all equal")
    return ExclusionReport((entry,)).to_dict()


def _policy() -> dict[str, Any]:
    return {
        "name": "p",
        "allowed": ["CC0-1.0"],
        "allowed_refs": {"LicenseRef-x": PIN},
        "admit_any_stated": False,
        "description": "d",
    }


#: name -> (from_dict, valid input, the error class, keys that may be left out)
CASES: dict[str, tuple[Callable[[Any], object], dict[str, Any], type[Exception], set[str]]] = {
    "Selection": (
        Selection.from_dict,
        Selection(coverage_nm=(400.0, 2500.0), categories=frozenset({"mineral"})).to_dict(),
        InvalidSelectionError,
        {"include_simulated", "assume_laboratory_geometry"},
    ),
    "ProcessingOptions": (
        ProcessingOptions.from_dict,
        ProcessingOptions().to_dict(),
        InvalidSelectionError,
        {
            "sunlit_water_bands_nm",
            "bridge_max_residual",
            "bridge_min_width_nm",
            "noise_relative_threshold",
            "coarse_noise_lag_nm",
            "spike_sigma",
            "spike_min_amplitude",
            "zero_pair_min_median",
        },
    ),
    "ClassRule": (
        ClassRule.from_dict,
        ClassRule("soil", categories=frozenset({"soil"})).to_dict(),
        InvalidSelectionError,
        {
            "subcategories",
            "collections",
            "description_patterns",
            "full_name_patterns",
            "extra",
            "foreoptics",
            "scales",
            "unless",
        },
    ),
    "LicenceRefPin": (LicenceRefPin.from_dict, PIN, InvalidSelectionError, set()),
    "LicencePolicy": (LicencePolicy.from_dict, _policy(), InvalidSelectionError, set()),
    "ExclusionReport": (
        ExclusionReport.from_dict,
        _report(),
        MaterialPackFormatError,
        set(),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_valid_input_still_round_trips(name: str) -> None:
    """The reference inputs are valid, so the failures below are caused by the edit made."""
    from_dict, valid, _, _ = CASES[name]
    obj = from_dict(valid)
    assert obj.to_dict() == valid  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("bad", [None, [], "text", 5, 1.5, [("quantity", "reflectance")], b"x"])
def test_a_non_mapping_is_refused(name: str, bad: object) -> None:
    from_dict, _, error, _ = CASES[name]
    with pytest.raises(error) as caught:
        from_dict(bad)
    assert type(caught.value) is error
    assert "object" in str(caught.value)


def _missing_cases() -> list[Any]:
    return [
        pytest.param(name, key, id=f"{name}-{key}")
        for name, (_, valid, _, optional) in CASES.items()
        for key in valid
        if key not in optional
    ]


@pytest.mark.parametrize(("name", "key"), _missing_cases())
def test_a_missing_key_is_named(name: str, key: str) -> None:
    from_dict, valid, error, _ = CASES[name]
    data = {k: v for k, v in valid.items() if k != key}
    with pytest.raises(error) as caught:
        from_dict(data)
    assert type(caught.value) is error
    assert f"['{key}']" in str(caught.value)
    assert "valid keys" in str(caught.value)


def _optional_cases() -> list[Any]:
    return [
        pytest.param(name, key, id=f"{name}-{key}")
        for name, (_, _, _, optional) in CASES.items()
        for key in sorted(optional)
    ]


@pytest.mark.parametrize(("name", "key"), _optional_cases())
def test_a_key_added_after_old_records_may_be_left_out(name: str, key: str) -> None:
    """A selection or processing record from before the key existed still loads (the loaded
    value says the rule was not applied)."""
    from_dict, valid, _, _ = CASES[name]
    from_dict({k: v for k, v in valid.items() if k != key})


@pytest.mark.parametrize("name", list(CASES))
def test_an_unknown_key_is_named(name: str) -> None:
    from_dict, valid, error, _ = CASES[name]
    with pytest.raises(error) as caught:
        from_dict({**valid, "surprise": 1})
    assert type(caught.value) is error
    assert "unknown ['surprise']" in str(caught.value)
    assert "valid keys" in str(caught.value)


#: (class, key, a wrong value, text the message must contain)
WRONG_VALUES: list[tuple[str, str, object, str]] = [
    *[("Selection", "quantity", v, "quantity") for v in (None, 5, ["reflectance"], "wavelength")],
    *[("Selection", "geometries", v, "geometries") for v in (None, 5, "hemispherical", [[1]], [])],
    ("Selection", "geometries", ["no_such_geometry"], "geometries"),
    *[("Selection", "coverage_nm", v, "coverage_nm") for v in (5, "ab", [1], [1, 2, 3], [5, 1])],
    ("Selection", "coverage_nm", ["a", "b"], "coverage_nm"),
    ("Selection", "coverage_nm", [None, 1.0], "coverage_nm"),
    *[("Selection", "categories", v, "categories") for v in (5, "mineral", [[1]], [])],
    ("Selection", "categories", ["no_such_category"], "categories"),
    *[("Selection", "name_patterns", v, "name_patterns") for v in (5, "asphalt*", [], [1], [""])],
    ("Selection", "include_simulated", "yes", "include_simulated"),
    ("Selection", "include_simulated", None, "include_simulated"),
    *[("ProcessingOptions", "max_gap_nm", v, "max_gap_nm") for v in (None, "10", -1, [10], True)],
    ("ProcessingOptions", "max_gap_nm", float("nan"), "max_gap_nm"),
    ("ProcessingOptions", "clip_tolerance", 0.9, "clip_tolerance"),
    *[
        ("ProcessingOptions", "required_ranges_nm", v, "required_ranges_nm")
        for v in (None, 5, "x", [5], [[1]], [[2, 1]], [["a", "b"]], [[1, 2, 3]])
    ],
    ("ProcessingOptions", "sunlit_water_bands_nm", [[1, "x"]], "sunlit_water_bands_nm"),
    *[
        ("ProcessingOptions", "min_source_samples", v, "min_source_samples")
        for v in (None, 2.5, "3", 1, True)
    ],
    *[("ClassRule", "class_name", v, "class_name") for v in (None, 5, "", "-x", ["a"])],
    *[("ClassRule", "categories", v, "categories") for v in (5, "soil", [[1]], ["nope"])],
    *[("ClassRule", "name_patterns", v, "name_patterns") for v in (5, "x*", [1], [])],
    ("LicenceRefPin", "name", None, "name"),
    ("LicenceRefPin", "url", 5, "url"),
    ("LicenceRefPin", "text_sha256", "abc", "text_sha256"),
    ("LicenceRefPin", "definition_sha256", None, "definition_sha256"),
    ("LicenceRefPin", "release", "", "release"),
    *[("LicencePolicy", "name", v, "name") for v in (None, 5, "Bad Name")],
    *[("LicencePolicy", "allowed", v, "allowed") for v in (None, 5, "CC0-1.0", [1], [[1]])],
    ("LicencePolicy", "allowed", ["CC0-1.0 AND MIT"], "allowed"),
    *[("LicencePolicy", "allowed_refs", v, "allowed_refs") for v in (None, 5, [], "x")],
    ("LicencePolicy", "allowed_refs", {"LicenseRef-x": 5}, "allowed_refs"),
    ("LicencePolicy", "allowed_refs", {"x": PIN}, "allowed_refs"),
    ("LicencePolicy", "admit_any_stated", "no", "admit_any_stated"),
    ("LicencePolicy", "description", 5, "description"),
    *[("ExclusionReport", "entries", v, "entries") for v in (None, 5, "x", {})],
    ("ExclusionReport", "entries", [5], "exclusion entry"),
    ("ExclusionReport", "entries", [["a", "b"]], "exclusion entry"),
    ("ExclusionReport", "entries", [["a", "b", "no_such_reason", "d", "e"]], "reason"),
    ("ExclusionReport", "entries", [["a", "b", "constant_values", 1, "e"]], "exclusion entry"),
    ("ExclusionReport", "totals", {"constant_values": 7}, "totals"),
    ("ExclusionReport", "totals", None, "totals"),
    ("ExclusionReport", "excluded_licences", {"CC0-1.0": 3}, "totals"),
]


@pytest.mark.parametrize(
    ("name", "key", "value", "text"),
    [pytest.param(*row, id=f"{row[0]}-{row[1]}-{i}") for i, row in enumerate(WRONG_VALUES)],
)
def test_a_wrong_value_is_refused_with_the_field_named(
    name: str, key: str, value: object, text: str
) -> None:
    from_dict, valid, error, _ = CASES[name]
    with pytest.raises(error) as caught:
        from_dict({**valid, key: value})
    assert type(caught.value) is error, repr(caught.value)
    assert text in str(caught.value), str(caught.value)


def test_sampling_options_from_dict_refuses_in_the_sampling_error() -> None:
    """SamplingOptions.from_dict already had the rule; the cases here pin it."""
    for bad in (None, 5, "x", []):
        with pytest.raises(SamplingError, match="must be an object"):
            SamplingOptions.from_dict(bad)  # type: ignore[arg-type]
    for data, text in (
        ({"surprise": 1}, "unknown sampling option"),
        ({"mode": None}, "mode"),
        ({"mode": ["weighted"]}, "mode"),
        ({"mode": "weighted"}, "weights"),
        ({"mode": "weighted", "weights": [1]}, "weights"),
        ({"mode": "weighted", "weights": {"a": "x"}}, "weight of"),
        ({"scale": 5}, "scale"),
        ({"mixed_scales": 1}, "mixed_scales"),
    ):
        with pytest.raises(SamplingError, match=text) as caught:
            SamplingOptions.from_dict(data)
        assert type(caught.value) is SamplingError


def test_the_default_policy_round_trips_through_from_dict() -> None:
    assert LicencePolicy.from_dict(COMMERCIAL_REDISTRIBUTABLE.to_dict()) == (
        COMMERCIAL_REDISTRIBUTABLE
    )


def test_a_mapping_that_is_not_a_dict_is_accepted() -> None:
    from types import MappingProxyType

    data: Mapping[str, Any] = MappingProxyType(CASES["Selection"][1])
    assert Selection.from_dict(data) == Selection.from_dict(dict(data))


def test_a_selection_recorded_before_include_simulated_kept_simulated_spectra() -> None:
    data = {k: v for k, v in CASES["Selection"][1].items() if k != "include_simulated"}
    assert Selection.from_dict(data).include_simulated is True
    assert Selection.from_dict({**data, "include_simulated": False}).include_simulated is False


@pytest.mark.parametrize("bad", [5, 1.5, object()])
def test_the_selection_constructor_refuses_a_coverage_that_is_not_a_pair(bad: object) -> None:
    """Not only ``from_dict``: ``coverage_nm=5`` is InvalidSelectionError, not TypeError."""
    with pytest.raises(InvalidSelectionError, match="coverage_nm"):
        Selection(coverage_nm=bad)  # type: ignore[arg-type]
