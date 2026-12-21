import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def syn():
    """The synthetic line model (loaded by path: the suite uses importlib import mode)."""
    name = "gas_synthetic_lines"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / "synthetic.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]
