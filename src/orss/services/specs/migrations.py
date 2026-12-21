"""Upgrades of spec documents written for an older ``schema_version``.

A migration is registered under ``(kind, from_version)`` and turns plain data of
that version into plain data of the next version. :func:`migrate` applies them in
order before validation, so a document of any supported older version is read
as the current one. No migrations exist yet: every document is version 0.
"""

from collections.abc import Callable, Mapping
from typing import Any

__all__ = ["MAX_MIGRATION_STEPS", "MIGRATIONS", "Migration", "migrate"]

type Migration = Callable[[dict[str, Any]], dict[str, Any]]

MIGRATIONS: dict[tuple[str, int], Migration] = {}
"""Registered migrations, keyed by (kind, version they upgrade from)."""

MAX_MIGRATION_STEPS = 100
"""Guard against a cycle in the registry."""


def migrate(data: object) -> object:
    """Apply registered migrations to plain document data; anything else is returned unchanged."""
    for _ in range(MAX_MIGRATION_STEPS):
        if not isinstance(data, Mapping):
            return data
        kind, version = data.get("kind"), data.get("schema_version")
        if not isinstance(kind, str) or type(version) is not int:
            return data
        step = MIGRATIONS.get((kind, version))
        if step is None:
            return data
        data = step(dict(data))
    raise RuntimeError(f"more than {MAX_MIGRATION_STEPS} migration steps; the registry has a cycle")
