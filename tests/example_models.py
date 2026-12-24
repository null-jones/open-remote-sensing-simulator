"""Shipped examples that place published 3D models (WP-2.17e).

A checkout has no models, so the tests that load every example and need no download leave these
out. ``tests/services/run/test_shipped_examples.py`` covers them: what they name against the
model index always, and a check and a render with fetched models as an ``external`` test.
"""

NEEDS_MODELS = frozenset({"car_park"})


def needs_models(name: str) -> bool:
    """Whether the example run ``name`` (``car_park`` or ``car_park.run.yaml``) does."""
    return name.removesuffix(".run.yaml") in NEEDS_MODELS
