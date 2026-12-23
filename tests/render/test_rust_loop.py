"""WP-1.16d1: the tracing loop of plain scenes in Rust against the Python tracer.

The Python tracer is the oracle (ADR-0006): it was written first and shares no code with the
Rust one. Tests that need the core are skipped where it is not installed, and fail instead
where ``ORSS_REQUIRE_RUST`` is 1 (CI).
"""

from __future__ import annotations

import importlib
import os
import types

import numpy as np
import pytest

from orss.render import streams


@pytest.fixture(scope="module")
def core() -> types.ModuleType:
    try:
        return importlib.import_module("orss_core")
    except ModuleNotFoundError:
        if os.environ.get("ORSS_REQUIRE_RUST") == "1":
            raise
        pytest.skip("orss-core is not installed (mise run setup with a Rust toolchain)")


# -- step 1: random streams ---------------------------------------------------------------------


@pytest.mark.parametrize("key", [0, 1, 2**63 + 12345, 2**64 - 1])
def test_streams_and_numbers_are_the_same_bytes(core: types.ModuleType, key: int) -> None:
    """WP-1.16d1 equality, random streams: same bytes."""
    rng = np.random.default_rng(5)
    n = 500
    pixel = rng.integers(0, 2**40, n).astype(np.uint64)
    sample = rng.integers(0, 2**34, n).astype(np.uint64)
    replicate = rng.integers(0, 16, n).astype(np.uint64)
    own = streams.sample_streams(key, pixel, sample)
    wanted = streams.replicate_streams(own, replicate)
    for bounce, purpose, count in ((0, streams.JITTER, 2), (7, streams.BSDF, 3), (1023, 13, 1)):
        of = np.zeros(n, np.uint64)
        numbers = np.zeros((n, count), np.float32)
        core.stream_numbers(
            key, pixel, sample, replicate, bounce, purpose, count, of, numbers.ravel()
        )
        assert of.tobytes() == wanted.tobytes()
        assert numbers.tobytes() == streams.uniform(wanted, bounce, purpose, count).tobytes()
