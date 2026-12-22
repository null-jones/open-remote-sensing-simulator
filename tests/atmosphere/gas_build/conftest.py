"""Fixtures for the gas-table build tests: synthetic lines and files, no network, no key."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


def par_line(number: int, iso: str, nu: float, intensity: float, **values: float) -> str:
    """A 160-character HITRAN record holding the columns the build reads."""
    gamma_air = values.get("gamma_air", 0.07)
    gamma_self = values.get("gamma_self", 0.3)
    energy = values.get("energy", 100.0)
    n_air = values.get("n_air", 0.7)
    delta = values.get("delta", 0.0)
    record = (
        f"{number:2d}{iso}{nu:12.6f}{intensity:10.3E}{1.0:10.3E}"
        f"{gamma_air:5.3f}{gamma_self:5.3f}{energy:10.4f}{n_air:4.2f}{delta:8.6f}"
    )
    return record.ljust(160)


def cia_block(pair: str, numin: float, numax: float, temperature: float, values: list) -> str:
    head = f"{pair:>20}{numin:10.3f}{numax:10.3f}{len(values):7d}{temperature:7.1f}"
    rows = "".join(f"{nu:10.3f} {value:10.3E}\n" for nu, value in values)
    return head + " 1.0E-45 0.500 synthetic 1\n" + rows


@pytest.fixture
def records():
    return types.SimpleNamespace(par_line=par_line, cia_block=cia_block)


@pytest.fixture
def fake_hapi(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Stands in for HAPI (a build-only extra): partition sums that differ per isotopologue,
    ``Q_i(T) = i * T ** (1 + i / 10)``, so that the ratio Q(296)/Q(T) names its isotopologue."""
    module = types.ModuleType("hapi")
    module.partitionSum = lambda molecule, iso, temperature: iso * temperature ** (1 + iso / 10)
    module.prepareParlist = lambda dotpar: ["par_line"]
    module.prepareHeader = lambda names: {"order": names}
    monkeypatch.setitem(sys.modules, "hapi", module)
    return module


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "hitran_api_key"
    path.write_text("test-test-test-test-1234\n")
    path.chmod(0o600)
    return path
