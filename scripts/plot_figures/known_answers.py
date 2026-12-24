"""How far each test with a known answer came from it, out of what it was allowed."""

from __future__ import annotations

from typing import Any

from plot_figures._frame import SMALL, Canvas, Figure, Panel, Theme, rounded

LIMIT_Z = 5.0
"""Every |z| of the report must stay below this (validation/README.md)."""


def compute() -> dict[str, Any]:
    from pathlib import Path

    report = Path(__file__).resolve().parents[2] / "docs/science/validation/l1-report.md"
    worst: dict[str, float] = {}
    for line in report.read_text("utf-8").splitlines():
        cells = [c.strip() for c in line.replace("\\|", "/").split("|")]
        if len(cells) < 12 or cells[-2] not in ("pass", "FAIL"):
            continue
        name, z = cells[1], float(cells[8])
        worst[name] = max(worst.get(name, 0.0), z)
    return rounded({"tests": list(worst), "share_of_limit": [z / LIMIT_Z for z in worst.values()]})


def draw(data: dict[str, Any], theme: Theme) -> Canvas:
    tests, shares = data["tests"], data["share_of_limit"]
    step = 21.0
    top = 62.0
    canvas = Canvas(theme, height=top + step * len(tests) + 56)
    canvas.text(16, 24, "Largest miss of each test, out of the limit", bold=True)
    panel = Panel(canvas, 232, top, 452, top + step * len(tests), (0.0, 1.0), (0.0, 1.0))
    for value, label in ((0.0, "0"), (0.5, "half"), (1.0, "limit")):
        x = panel.x(value)
        canvas.line([(x, top - 6), (x, panel.bottom)], theme.line, width=1)
        canvas.text(x, panel.bottom + 21, label, size=SMALL, anchor="middle", muted=True)
    canvas.line([(panel.x(1.0), top - 6), (panel.x(1.0), panel.bottom)], theme.ink, width=2)
    for i, (name, share) in enumerate(zip(tests, shares, strict=True)):
        y = top + step * i + 10
        canvas.text(222, y + 5, name.replace("_", " "), size=SMALL, anchor="end")
        canvas.line([(panel.x(0.0), y), (panel.x(share), y)], theme.line, width=2)
        canvas.dot(panel.x(share), y, theme.series[1], radius=5.5)
    return canvas


FIGURE = Figure(
    name="known-answers",
    page="science/trust.md",
    question="How close does ORSS come when the answer is known?",
    alt=(
        "A dot for each of the 27 tests on scenes with known answers, placed by how far the "
        "worst result was from the known answer, out of the largest miss allowed. All 27 dots "
        "lie left of the limit line."
    ),
    compute=compute,
    draw=draw,
)
