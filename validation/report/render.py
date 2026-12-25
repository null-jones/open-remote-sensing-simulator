"""Write a report as markdown, self-contained HTML and JSON.

Both readable forms are built from one list of blocks, so that they cannot say different things.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from validation.report.model import Report, Row
from validation.report.notes import BLIND_SPOTS, CASE_LIMITS, NOT_SHOWN, OTHER_MEANS, Note

COLUMNS = (
    "Test",
    "What is tested",
    "Quantity shown",
    "Expected",
    "Simulated",
    "Difference %",
    "Uncertainty ±%",
    "Largest |z|",
    "Resolution %",
    "Result",
)
RESULT = {"pass": "pass", "fail": "FAIL", "error": "DID NOT RUN"}
HOW_TO_READ = (
    "Expected and Simulated are averages over the image, at the wavelength where they differ "
    "most for their noise; Uncertainty is one standard error of the difference shown.",
    "Largest |z|: the worst disagreement anywhere in the test, counted in units of its noise; "
    "every value must stay below 5.",
    "Resolution: an image average off by more than this, in per cent, would have failed the "
    "test; much smaller errors would pass unnoticed. It includes how well the expected value "
    "itself is known.",
    "A flat or tilted plate has two lines, direct sunlight (rho cos(theta) / pi) and sky, each "
    "with its own |z| and resolution.",
    "K_dir: brightness the camera sees for direct sunlight of 1 W/m²/nm (unit 1/sr). K_sky: "
    "brightness for a sky of radiance 1. These are the renderer's outputs before atmosphere and "
    "sensor.",
)


def number(value: float) -> str:
    return f"{value:.5g}"


def cells(row: Row) -> list[list[str]]:
    """The table cells of a row, one list for each line, the same text in markdown and HTML."""
    dash = "—"
    if not row.lines:
        return [[row.id, row.tests, *[dash] * 7, RESULT[row.status]]]
    out = []
    for line in row.lines:
        h = line.headline
        quantity = f"{h.quantity}, {h.wavelength_nm:g} nm [{h.unit}]"
        if h.expected_label != "expected":
            quantity += f" (expected: {h.expected_label}; simulated: {h.simulated_label})"
        fine = dash if line.resolution_pct is None else f"{line.resolution_pct:.2f}"
        if row.limit and line.resolution_pct is not None and line.resolution_pct > 1:
            fine += f" (coarser than 1%: {row.limit})"
        out.append(
            [
                row.id,
                row.tests,
                quantity,
                number(h.expected),
                number(h.simulated),
                dash if h.difference_pct is None else f"{h.difference_pct:+.3f}",
                dash if h.uncertainty_pct is None else f"{h.uncertainty_pct:.3f}",
                f"{line.max_abs_z:.2f}",
                fine,
                RESULT[row.status],
            ]
        )
    return out


def ordered(rows: list[Row]) -> list[Row]:
    """Failures first, then the order they ran in."""
    return sorted(rows, key=lambda r: r.status == "pass")


def _run_facts(report: Report) -> list[str]:
    dirty = {True: "with uncommitted changes", False: "clean", None: "state unknown"}
    return [
        f"Date (UTC): {report.date}",
        f"ORSS version: {report.orss_version}",
        f"Git commit: {report.git_commit} (working tree {dirty[report.git_dirty]})",
        "Platform: " + ", ".join(f"{k} {v}" for k, v in report.platform.items()),
        "Renderer settings: " + ", ".join(f"{k}: {v}" for k, v in report.settings.items()),
        f"Root seed: {report.root_seed} (each test uses numpy.random.SeedSequence(root seed, "
        "spawn_key=(test number,)))",
        f"Running time: {report.seconds:.0f} s",
    ]


def _note(note: Note) -> str:
    where = (
        " Covered elsewhere (not run here): " + ", ".join(f"`{t}`" for t in note.tests)
        if note.tests
        else ""
    )
    return f"**{note.topic}.** {note.text}{where}"


def _blocks(report: Report) -> Iterator[tuple[str, Any]]:
    """The report in reading order: ``(kind, content)``."""
    yield "h1", "ORSS validation report, level L1 (scenes with known answers)"
    if report.partial:
        yield (
            "warning",
            f"PARTIAL RUN: {report.tests_run} of {report.tests_total} tests were run. Nothing "
            f"is said about the others: {', '.join(report.not_run)}.",
        )
    yield "verdict", report.verdict
    failed = [r for r in report.rows() if r.status != "pass"]
    if failed:
        yield "h2", "Failed tests"
        yield "list", [f"`{r.id}` ({RESULT[r.status]}): {r.message}" for r in failed]
    yield "h2", "What a pass does not show"
    yield "list", list(NOT_SHOWN)
    yield "h2", "This run"
    yield "list", _run_facts(report)
    for level in report.levels:
        yield "h2", f"{level.level}: {level.title}"
        yield "list", list(HOW_TO_READ)
        yield "table", ordered(level.rows)
        yield "h2", f"{level.level} figures"
        yield (
            "text",
            "Maps show one image at one wavelength; the bar charts show a consistency check at "
            "all wavelengths. The difference always has a scale of its own, so noise looks "
            "large in it: read its size from the scale. Grey pixels: nothing is expected there. "
            "The scenes are plain shapes on purpose: each has an answer that can be worked out "
            "by hand.",
        )
        for row in ordered(level.rows):
            yield "h3", f"{row.id}: {RESULT[row.status]}"
            yield "text", row.tests
            for line in row.lines:
                if line.figure:
                    caption = f"{row.id}: {line.headline.quantity}"
                    yield "figure", (line.figure, caption)
            if not row.lines:
                yield "text", "No figure: the test did not get far enough to draw one."
    yield "h2", "What this does not test"
    yield "list", [_note(n) for n in BLIND_SPOTS]
    yield "h3", "Limits of individual tests"
    yield "list", list(CASE_LIMITS)
    yield "h2", "Checked by other means (not run by this command)"
    yield "text", "These results come from elsewhere in the project and were not repeated here."
    yield "list", [_note(n) for n in OTHER_MEANS]
    yield "h2", "How to reproduce"
    yield (
        "text",
        f"At commit {report.git_commit}, run `mise run setup` and then the command below. The "
        "same seed gives the same numbers on the same platform and library versions.",
    )
    yield "code", report.command


def _line(text: str) -> str:
    """One inert line: a test's message can hold anything."""
    return " ".join(text.split()).replace("<", "&lt;")


def _table_cell(text: str) -> str:
    return _line(text).replace("|", "\\|")


def markdown(report: Report) -> str:
    out: list[str] = []
    for kind, content in _blocks(report):
        if kind in ("h1", "h2", "h3"):
            out.append("#" * int(kind[1]) + f" {content}")
        elif kind == "warning":
            out.append(f"> **{content}**")
        elif kind == "verdict":
            out.append(f"**{content}**")
        elif kind == "text":
            out.append(content)
        elif kind == "list":
            out.append("\n".join(f"- {_line(t)}" for t in content))
        elif kind == "code":
            out.append(f"```bash\n{content}\n```")
        elif kind == "figure":
            path, caption = content
            out.append(f"![{caption}]({path})")
        else:
            lines = ["| " + " | ".join(_table_cell(c) for c in COLUMNS) + " |"]
            lines.append("|" + " --- |" * len(COLUMNS))
            for row in content:
                for shown in cells(row):
                    values = [_table_cell(c) for c in shown]
                    if row.status != "pass":
                        values[-1] = f"**{values[-1]}**"
                    lines.append("| " + " | ".join(values) + " |")
            out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;margin:24px auto;max-width:1200px;padding:0 16px;
color:#161616;background:#fff}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:12.5px;width:100%}
th,td{border:1px solid #c8c8c8;padding:4px 6px;text-align:left;vertical-align:top}
th{background:#f0f0f0}
.verdict{font-size:19px;font-weight:600;padding:10px 14px;border-left:6px solid #1c7c3c;
background:#eef7f0}
.verdict.bad{border-color:#b3261e;background:#fbedec}
.warning{font-weight:600;padding:10px 14px;border:2px solid #9a6700;background:#fff6dd}
tr.bad td{background:#fbedec}
img{max-width:100%;height:auto;border:1px solid #ddd}
code{font-size:0.9em;overflow-wrap:anywhere}
"""


def _rich(text: str) -> str:
    """Escape, then turn `code` and **bold** into tags."""
    text = html.escape(text, quote=False)
    for mark, tag in (("`", "code"), ("**", "strong")):
        parts = text.split(mark)
        if len(parts) % 2 == 1:
            text = "".join(f"<{tag}>{p}</{tag}>" if i % 2 else p for i, p in enumerate(parts))
    return text


def html_page(report: Report, directory: Path) -> str:
    """One page with no scripts and no links to the network; figures are embedded."""
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>ORSS validation report</title>",
        f"<style>{_STYLE}</style></head><body>",
    ]
    for kind, content in _blocks(report):
        if kind in ("h1", "h2", "h3"):
            out.append(f"<{kind}>{_rich(content)}</{kind}>")
        elif kind == "warning":
            out.append(f'<p class="warning">{_rich(content)}</p>')
        elif kind == "verdict":
            css = "verdict bad" if report.failed else "verdict"
            out.append(f'<p class="{css}">{_rich(content)}</p>')
        elif kind == "text":
            out.append(f"<p>{_rich(content)}</p>")
        elif kind == "list":
            out.append("<ul>" + "".join(f"<li>{_rich(t)}</li>" for t in content) + "</ul>")
        elif kind == "code":
            out.append(f"<pre><code>{html.escape(content)}</code></pre>")
        elif kind == "figure":
            path, caption = content
            data = base64.b64encode((directory / path).read_bytes()).decode("ascii")
            source = f"data:image/png;base64,{data}"
            out.append(f'<p><img alt="{html.escape(caption)}" src="{source}"></p>')
        else:
            head = "".join(f"<th>{html.escape(c)}</th>" for c in COLUMNS)
            out.append(f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>')
            for row in content:
                css = "" if row.status == "pass" else ' class="bad"'
                for shown in cells(row):
                    values = "".join(f"<td>{html.escape(c)}</td>" for c in shown)
                    out.append(f"<tr{css}>{values}</tr>")
            out.append("</tbody></table></div>")
    out.append("</body></html>")
    return "\n".join(out) + "\n"


def write(report: Report, directory: Path) -> list[Path]:
    """Write ``report.md``, ``report.html`` and ``report.json`` into ``directory``."""
    files = {
        "report.md": markdown(report),
        "report.html": html_page(report, directory),
        "report.json": report.model_dump_json(indent=2) + "\n",
    }
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8")
    return [directory / name for name in files]
