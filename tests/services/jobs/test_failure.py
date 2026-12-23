"""What a failed job says of itself (``orss.services.jobs._child``)."""

from __future__ import annotations

import errno

import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.services.jobs._child import _MAX_ISSUES, _failure
from orss.services.run.materials import RunSpectra
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue


def test_warnings_are_left_out_before_the_list_is_cut() -> None:
    warnings = [
        Issue(
            "scene",
            f"/w{i}",
            IssueCode.REFERENCE_NOT_FOUND,
            "a warning",
            severity=Severity.WARNING,
        )
        for i in range(_MAX_ISSUES + 5)
    ]
    errors = [
        Issue("scene", f"/e{i}", IssueCode.MISSING_DEPENDENCY, "an error")
        for i in range(_MAX_ISSUES + 1)
    ]
    found = _failure(SpecValidationError([*warnings, *errors])).field_errors
    assert [f.path for f in found] == [f"scene:/e{i}" for i in range(_MAX_ISSUES)]


@pytest.mark.parametrize("number", [errno.ENOSPC, errno.EDQUOT])
def test_a_full_disk_has_its_own_code_however_it_is_wrapped(number: int) -> None:
    cause = OSError(number, "No space left on device")
    assert _failure(cause).code == "disk_full"
    wrapped = RuntimeError("the product could not be written")
    wrapped.__cause__ = cause
    assert _failure(wrapped).code == "disk_full"
    cleaning = ValueError("while cleaning up")
    cleaning.__context__ = cause  # raised while the full disk was being handled
    assert _failure(cleaning).code == "disk_full"


def test_other_failures_are_not_a_full_disk() -> None:
    assert _failure(OSError(errno.EACCES, "Permission denied")).code == "operation_failed"
    looped = RuntimeError("a cause that leads back to itself")
    looped.__cause__ = looped
    assert _failure(looped).code == "operation_failed"


def test_a_missing_leaf_pack_says_it_is_missing_data() -> None:
    wavelength = np.array([500.0, 600.0])
    spectra = RunSpectra(wavelength, None, [(500.0, 600.0)], lambda: None)
    with pytest.raises(SpecValidationError) as caught:
        spectra._leaves()
    assert [(f.path, f.code) for f in _failure(caught.value).field_errors] == [
        ("scene:/materials", "missing_dependency")
    ]
