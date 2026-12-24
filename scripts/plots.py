"""Draw the figures that explain ideas in the documentation (docs/images/learn).

    mise exec -- uv run python scripts/plots.py                 redraw all, from committed numbers
    mise exec -- uv run python scripts/plots.py bands air       only these
    mise exec -- uv run python scripts/plots.py bands --compute run ORSS for the numbers first
    mise exec -- uv run python scripts/plots.py --check         write nothing; say what differs

Each figure is a module in scripts/plot_figures/ with a ``FIGURE``. ``--compute`` runs ORSS and
writes the numbers to docs/images/learn/numbers/NAME.json; drawing reads only that file, so it needs
no data, no renderer and no plotting library. The style and the list of figures are in
docs/development/design/documentation.md.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from plot_figures._frame import THEMES, Canvas, Figure, Theme  # noqa: E402

OUTPUT = HERE.parent / "docs" / "images" / "learn"
TOLERANCE = 0.2
"""How far a coordinate of a redrawn figure may be from the committed one, in units of a canvas 480
wide: two roundings to 0.1, on systems whose last bits differ."""

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def figures() -> dict[str, Figure]:
    """Every figure, by name."""
    found = {}
    for path in sorted((HERE / "plot_figures").glob("[a-z]*.py")):
        figure: Figure = importlib.import_module(f"plot_figures.{path.stem}").FIGURE
        if figure.name != path.stem.replace("_", "-"):
            raise SystemExit(f"{path.name}: its figure is named {figure.name!r}")
        found[figure.name] = figure
    return found


def numbers(figure: Figure) -> dict[str, Any]:
    """The committed numbers of a figure."""
    path = OUTPUT / "numbers" / f"{figure.name}.json"
    if not path.is_file():
        raise SystemExit(f"{figure.name} has no numbers yet: run with --compute")
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return data


def drawn(figure: Figure, theme: Theme) -> tuple[Canvas, str]:
    """The canvas of a figure and its SVG."""
    canvas = figure.draw(numbers(figure), theme)
    return canvas, canvas.svg(figure.question, figure.alt)


def differs(old: str, new: str) -> bool:
    """Whether two SVGs differ in anything but the last digit of a coordinate."""
    if _NUMBER.sub("#", old) != _NUMBER.sub("#", new):
        return True
    pairs = zip(_NUMBER.findall(old), _NUMBER.findall(new), strict=True)
    return any(abs(float(a) - float(b)) > TOLERANCE + 1e-9 for a, b in pairs)


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Draw the documentation's concept figures.")
    parser.add_argument("names", nargs="*", help="figures to draw; all when none is named")
    parser.add_argument("--compute", action="store_true", help="run ORSS for the numbers first")
    parser.add_argument("--check", action="store_true", help="write nothing; say what differs")
    given = parser.parse_args(arguments)
    known = figures()
    if unknown := set(given.names) - set(known):
        parser.error(f"no figure {', '.join(sorted(unknown))}; there are {', '.join(known)}")
    if given.compute and given.check:
        parser.error("--compute writes numbers; --check writes nothing")
    stale = 0
    for name in given.names or known:
        figure = known[name]
        if given.compute:
            path = OUTPUT / "numbers" / f"{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(figure.compute(), separators=(",", ":"), allow_nan=False)
            path.write_text(text + "\n", "utf-8")
        for theme in THEMES:
            path = OUTPUT / f"{name}-{theme.name}.svg"
            svg = drawn(figure, theme)[1]
            if given.check:
                old = path.read_text("utf-8") if path.is_file() else ""
                if differs(old, svg):
                    stale += 1
                    sys.stdout.write(f"{path.name} is not what scripts/plots.py draws\n")
            else:
                path.write_text(svg, "utf-8", newline="\n")
                sys.stdout.write(f"{path.name}\n")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
