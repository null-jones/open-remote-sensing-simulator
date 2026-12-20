"""Make the spike's flat modules (s1lib, s04a_...) importable from tests/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
