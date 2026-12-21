"""WP-1.3d finding 5: the reader agrees with the OpenSpecLib conformance suite.

Set ``ORSS_OPENSPECLIB_CONFORMANCE_DIR`` to the suite's ``tests/conformance`` directory (the
one holding ``expected.json`` and ``fixtures/``). Without it the tests are skipped. The
suite is not copied into this repository.

For every collection fixture (everything except ``index_*``, which are index files) the test
asserts that the reader accepts the file exactly when the fixture's ``conformant`` is true,
and, when it refuses, that the rule it names is one of the fixture's ``failed`` rules.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Final

import pytest

from orss.errors import CollectionFormatError
from orss.materials.collection import open_collection

pytestmark = pytest.mark.external

_DIR_ENV: Final = "ORSS_OPENSPECLIB_CONFORMANCE_DIR"

#: Fixtures this reader deliberately accepts although the suite calls them non-conformant.
#: ORSS is a safe consumer, not a validator (docs/physics/materials.md section 2): it
#: does not decode the columns it does not use, because decoding them would cost memory and
#: time for no benefit to the pack. Each entry maps to the reason.
NOT_CHECKED: Final[dict[str, str]] = {}

_CONFORMANCE = os.environ.get(_DIR_ENV)


def _fixtures() -> list[str]:
    if not _CONFORMANCE:
        return []
    expected = json.loads((Path(_CONFORMANCE) / "expected.json").read_text())
    return sorted(name for name in expected if not name.startswith("index_"))


@pytest.mark.skipif(not _CONFORMANCE, reason=f"{_DIR_ENV} is not set")
@pytest.mark.parametrize("name", _fixtures() or ["<unset>"])
def test_reader_agrees_with_conformance_fixture(name: str) -> None:
    """WP-1.3d finding 5: accept or refuse each fixture as the suite says."""
    assert _CONFORMANCE
    root = Path(_CONFORMANCE)
    expectation = json.loads((root / "expected.json").read_text())[name]
    path = root / "fixtures" / name
    rule: str | None = None
    try:
        collection = open_collection(path)
        for _ in collection.rows():
            pass
    except CollectionFormatError as exc:
        rule = exc.rule
    accepted = rule is None
    if name in NOT_CHECKED:
        assert accepted, f"{name} is listed as not checked but the reader now refuses it ({rule})"
        assert not expectation["conformant"], f"{name} is conformant; remove it from NOT_CHECKED"
        return
    assert accepted == expectation["conformant"], (
        f"{name}: reader {'accepts' if accepted else f'refuses ({rule})'}; suite says "
        f"conformant={expectation['conformant']} failed={expectation['failed']}"
    )
    if not accepted:
        assert rule in expectation["failed"], f"{name}: reader names {rule}, suite {expectation}"
