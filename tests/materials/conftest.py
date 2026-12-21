"""Make the synthetic-collection helper importable from every test module in this directory.

pytest runs with ``--import-mode=importlib``, which does not put the test directory on
``sys.path``; this is the one place that does it, so test modules can write
``from synthetic import make_row, write_collection``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = str(Path(__file__).parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
