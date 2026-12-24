"""The figure of step A: measured against simulated reflectance per band, drawn like the figures
of ``docs/images/learn``.

    mise exec -- uv run python -m validation.l5.figure

It holds the uncertainty of the mast's values, so while their licence is not settled it is
written, with its numbers, into the folder outside git (desert.derived_dir) and nowhere else.
It is not yet a page (WP-2.16e).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from validation.l5.compare import compare_stored
from validation.l5.desert import derived_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from plot_figures._frame import DARK, LIGHT, Canvas, Panel, Theme, rounded

QUESTION = "Does the simulated desert match what the satellite saw?"
ALT = (
    "Two panels over the Sentinel-2B bands. Above, the reflectance the satellite measured, with "
    "its uncertainty bar, and the reflectances ORSS simulated with two readings of the mast's "
    "view azimuth. Below, the difference of each from the satellite in percent, with the limit "
    "of two standard uncertainties around zero."
)


def numbers(result: Mapping[str, Any]) -> dict[str, Any]:
    """What the figure draws, from the full results of :func:`compare.compare`."""
    return dict(
        rounded(
            {
                name: {
                    "measured": v["measured"],
                    "simulated": v["simulated"],
                    "stated": v["stated_ground"],
                    "uncertainty": v["uncertainty"]["combined"],
                    "limit": v["uncertainty"]["combined_as_fixed"],
                    "judged": v["judged"],
                }
                for name, v in result["bands"].items()
            }
        )
    )


def draw(data: Mapping[str, Any], theme: Theme) -> Canvas:
    names = list(data)
    canvas = Canvas(theme, height=610)
    seen, ours, other = theme.series[1], theme.series[0], theme.series[2]
    top = max(max(v["measured"], v["simulated"]) for v in data.values())
    ymax = 0.1 * (int(top * 11) + 1)
    span = (-0.5, len(names) - 0.5)
    upper = Panel(canvas, 50, 70, 466, 300, span, (0.0, ymax))
    after = canvas.key(canvas.key(50, 24, "Sentinel-2B", seen), 24, "ORSS", ours)
    canvas.key(after, 24, "file's azimuth", other)
    upper.heading("Reflectance at the top of the air")
    upper.axes([], [(i / 10, f"{i / 10:.1f}") for i in range(round(ymax * 10) + 1)])
    differences = [100 * (v["simulated"] / v["measured"] - 1) for v in data.values()]
    others = [100 * (v["stated"] / v["measured"] - 1) for v in data.values()]
    # B10 sees almost nothing and is mostly noise: it does not set the scale
    shown = [d for n, d in zip(names, differences, strict=True) if n != "B10"]
    limits = [200 * v["limit"] for v in data.values() if v["judged"]]
    reach = 5 * (int(max(*(abs(d) for d in shown), *limits) / 5) + 1)
    lower = Panel(canvas, 50, 390, 466, 560, span, (-reach, reach))
    lower.heading("ORSS less satellite", "percent")
    step = max(5, 5 * round(reach / 15))
    ticks = [v for v in range(-reach, reach + 1) if v % step == 0]
    lower.axes([], [(v, f"{v:+d}" if v else "0") for v in ticks])
    for i, (name, v) in enumerate(data.items()):
        x = upper.x(i)
        m, u = v["measured"], v["uncertainty"]
        low, high = upper.y(m * (1 - u)), upper.y(min(m * (1 + u), ymax))
        canvas.line([(x - 3, low), (x - 3, high)], seen)
        for end in (low, high):
            canvas.line([(x - 9, end), (x + 3, end)], seen)
        canvas.dot(x - 3, upper.y(m), seen)
        canvas.dot(x + 8, upper.y(v["stated"]), other, radius=3.5)
        canvas.dot(x + 4, upper.y(v["simulated"]), ours)
        if v["judged"]:
            limit = min(200 * v["limit"], reach)
            canvas.area(
                [(x - 11, lower.y(limit)), (x + 11, lower.y(limit)),
                 (x + 11, lower.y(-limit)), (x - 11, lower.y(-limit))],
                theme.muted,
            )  # fmt: skip
        canvas.dot(x + 5, lower.y(max(min(others[i], reach), -reach)), other, radius=3.5)
        canvas.dot(x - 2, lower.y(max(min(differences[i], reach), -reach)), ours)
        for bottom in (300, 560):
            canvas.text(x, bottom + 20 + 18 * (i % 2), name.removeprefix("B"), size=15,
                        anchor="middle", muted=not v["judged"])  # fmt: skip
    canvas.text(258, 602, "band; shaded: two uncertainties; B10 off scale", size=15,
                anchor="middle", muted=True)  # fmt: skip
    return canvas


def main() -> int:
    folder = derived_dir()
    data = numbers(compare_stored())
    text = json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    (folder / "gobabeb_figure.json").write_bytes(text.encode("utf-8"))
    for theme in (LIGHT, DARK):
        svg = draw(data, theme).svg(QUESTION, ALT)
        (folder / f"gobabeb-{theme.name}.svg").write_bytes(svg.encode("utf-8"))
        sys.stdout.write(f"written: gobabeb-{theme.name}.svg\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
