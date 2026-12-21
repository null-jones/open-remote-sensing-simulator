"""Make the shared test helpers (``instrument_kit.py``) importable from every test module here.

pytest runs with ``--import-mode=importlib``, which does not put the test directory on
``sys.path``; this is the one place that does it (the same arrangement as ``tests/materials``),
so test modules can write ``from instrument_kit import make_params``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = str(Path(__file__).parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
