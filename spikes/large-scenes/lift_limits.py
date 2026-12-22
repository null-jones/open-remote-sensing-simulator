"""Copy ``src/orss`` to a scratch directory with the size limits lifted.

    python lift_limits.py DESTINATION

The library itself is not changed. Run the other scripts with ``PYTHONPATH=DESTINATION``.
"""

import re
import shutil
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "orss"
LIFTED = {
    "scene/spec/models.py": {"MAX_OBJECTS": "1_000_000"},
    "scene/spec/common.py": {"MAX_SCENE_CORNERS": "10_000_000"},
    "scene/scatter.py": {
        "MAX_PLACES": "2_000_000",
        "MAX_ATTEMPTS": "100_000_000",
        "MAX_CHECKS": "10_000_000_000",
    },
    "services/specs/serialization.py": {
        "MAX_DOCUMENT_BYTES": "1024 * 1024 * 1024",
        "MAX_NODES": "100_000_000",
    },
}


def main() -> None:
    target = Path(sys.argv[1]) / "orss"
    if target.exists():
        raise SystemExit(f"{target} exists: name a new directory")
    shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns("__pycache__"))
    for name, constants in LIFTED.items():
        path = target / name
        text = path.read_text(encoding="utf-8")
        for constant, value in constants.items():
            text, found = re.subn(rf"(?m)^{constant} = .*$", f"{constant} = {value}", text)
            if found != 1:
                raise SystemExit(f"{name}: {constant} found {found} times")
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
