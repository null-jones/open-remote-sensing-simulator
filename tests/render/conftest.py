"""The leaf tests build material packs with the helpers of ``tests/materials``."""

import sys
from pathlib import Path

_MATERIALS = str(Path(__file__).resolve().parents[1] / "materials")

if _MATERIALS not in sys.path:
    sys.path.append(_MATERIALS)
