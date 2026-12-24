"""The frame every concept figure is drawn in: colours, type sizes, axes and the SVG writer.

The style is specified in docs/development/design/documentation.md, section 5. In short: a canvas
480 units wide, because a phone shows it at about 350 pixels; no text under 15 units; at most three
colours beside ink, always with a second sign (a dash pattern or a label at the line); a light and
a dark variant; one unit per axis and never two vertical axes in one panel.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from xml.sax.saxutils import escape, quoteattr

WIDTH = 480
TEXT = 16
SMALL = 15
"""The smallest text: 11 pixels on a phone 390 pixels wide."""

FONT = "'Source Sans 3', 'Segoe UI', system-ui, -apple-system, sans-serif"
_CHARACTER_WIDTH = 0.53  # mean width of a character over the type size; measured, a little generous


@dataclass(frozen=True)
class Theme:
    """The brand's colours (docs/assets/brand/README.md) and the Studio's three for series."""

    name: str
    background: str
    ink: str
    muted: str
    line: str
    accent: str
    series: tuple[str, str, str]


LIGHT = Theme(
    "light", "#f6f6f6", "#1a1a1a", "#595959", "#d2d2d2", "#4d6b00",
    ("#9a6500", "#0672b0", "#9c4478"),
)  # fmt: skip
DARK = Theme(
    "dark", "#171717", "#ececec", "#a8a8a8", "#363636", "#b9d65c",
    ("#e69f00", "#56b4e9", "#d98bb8"),
)  # fmt: skip
THEMES = (LIGHT, DARK)

SOLID, DASHED, DOTTED = None, "8 5", "1.5 5"
DASHES = (SOLID, DASHED, DOTTED)
"""The second sign of a series, in the order of :attr:`Theme.series`."""


@dataclass(frozen=True)
class Figure:
    """One concept figure.

    ``compute`` runs ORSS and returns plain numbers, rounded with :func:`rounded`; it may need the
    data that ``orss data get`` fetches, and minutes. ``draw`` turns those numbers into a picture
    and needs nothing but them. The numbers are committed beside the pictures, so that anyone can
    redraw and check them.
    """

    name: str
    page: str
    """The page it is for, from docs/."""
    question: str
    """What the reader can answer after looking at it."""
    alt: str
    """What it shows, for someone who cannot see it."""
    compute: Callable[[], dict[str, Any]]
    draw: Callable[[dict[str, Any], Theme], Canvas]
    credit: str = ""
    """Who measured what is drawn; stands under the figure on its page."""


def rounded(values: Any, digits: int = 4) -> Any:
    """Numbers to ``digits`` significant digits, through lists, tuples and dictionaries."""
    if isinstance(values, dict):
        return {key: rounded(value, digits) for key, value in values.items()}
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, list | tuple):
        return [rounded(value, digits) for value in values]
    if isinstance(values, float):
        return float(f"{values:.{digits}g}")
    return values


def text_width(text: str, size: float) -> float:
    """About how wide ``text`` is drawn, for placing labels and for the test that none collide."""
    return len(text) * size * _CHARACTER_WIDTH


def _n(value: float) -> str:
    return f"{value:.1f}".removesuffix(".0")


@dataclass
class Canvas:
    """An SVG being drawn; y grows downward, as in SVG."""

    theme: Theme
    height: float
    width: float = WIDTH
    parts: list[str] = field(default_factory=list)
    texts: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    """Each text with the box it fills: left, top, right, bottom."""

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = TEXT,
        anchor: str = "start",
        muted: bool = False,
        bold: bool = False,
    ) -> None:
        """Text with its baseline at ``y``. Text is ink or muted ink, never a series' colour."""
        wide = text_width(text, size)
        left = x - {"start": 0.0, "middle": wide / 2, "end": wide}[anchor]
        self.texts.append((text, left, y - 0.75 * size, left + wide, y + 0.2 * size))
        colour = self.theme.muted if muted else self.theme.ink
        weight = ' font-weight="600"' if bold else ""
        place = "" if anchor == "start" else f' text-anchor="{anchor}"'
        self.parts.append(
            f'<text x="{_n(x)}" y="{_n(y)}" font-size="{_n(size)}" fill="{colour}"'
            f"{weight}{place}>{escape(text)}</text>"
        )

    def line(
        self, points: Sequence[tuple[float, float]], colour: str, *, width: float = 2,
        dash: str | None = None,
    ) -> None:  # fmt: skip
        """A line through ``points``; a point that is not finite breaks it."""
        path, pen = "", "M"
        for x, y in points:
            if not (math.isfinite(x) and math.isfinite(y)):
                pen = "M"
                continue
            path += f"{pen}{_n(x)} {_n(y)}"
            pen = "L"
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{_n(width)}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dashes}/>'
        )

    def area(
        self, points: Sequence[tuple[float, float]], colour: str, *, opacity: float = 0.2
    ) -> None:
        """A filled shape, a wash of ``colour``."""
        path = "L".join(f"{_n(x)} {_n(y)}" for x, y in points)
        self.parts.append(f'<path d="M{path}Z" fill="{colour}" fill-opacity="{opacity}"/>')

    def rect(
        self, x: float, y: float, width: float, height: float, colour: str, *,
        outline: bool = False, stroke: float = 2,
    ) -> None:  # fmt: skip
        """A filled rectangle, or with ``outline`` only its edge."""
        paint = (
            f'fill="none" stroke="{colour}" stroke-width="{_n(stroke)}"'
            if outline
            else f'fill="{colour}"'
        )
        self.parts.append(
            f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" {paint}/>'
        )

    def dot(self, x: float, y: float, colour: str, *, radius: float = 4.5) -> None:
        """A marker with a ring of the background, so that it stays visible on a line."""
        self.parts.append(
            f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(radius)}" fill="{colour}" '
            f'stroke="{self.theme.background}" stroke-width="2"/>'
        )

    def image(self, x: float, y: float, width: float, height: float, png_base64: str) -> None:
        """A small picture, its pixels drawn as squares."""
        self.parts.append(
            f'<image x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" '
            f'preserveAspectRatio="none" style="image-rendering:pixelated" '
            f'href="data:image/png;base64,{png_base64}"/>'
        )

    def key(self, x: float, y: float, text: str, colour: str, *, dash: str | None = None) -> float:
        """A short piece of line and its name; returns where the next one can start."""
        self.line([(x, y - 5), (x + 26, y - 5)], colour, width=3, dash=dash)
        self.text(x + 33, y, text)
        return x + 33 + text_width(text, TEXT) + 18

    def swatch(self, x: float, y: float, text: str, colour: str, *, opacity: float = 0.2) -> float:
        """A patch of a wash and its name; returns where the next key can start."""
        self.area([(x, y - 14), (x + 26, y - 14), (x + 26, y + 2), (x, y + 2)], colour,
                  opacity=opacity)  # fmt: skip
        self.text(x + 33, y, text)
        return x + 33 + text_width(text, TEXT) + 18

    def svg(self, title: str, description: str) -> str:
        """The finished file."""
        size = f'width="{_n(self.width)}" height="{_n(self.height)}"'
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_n(self.width)} '
            f'{_n(self.height)}" {size} role="img" font-family={quoteattr(FONT)}>'
        )
        ground = f'<rect {size} rx="8" fill="{self.theme.background}"/>'
        return "\n".join(
            [
                head,
                f"<title>{escape(title)}</title>",
                f"<desc>{escape(description)}</desc>",
                ground,
                *self.parts,
                "</svg>\n",
            ]
        )


@dataclass(frozen=True)
class Panel:
    """One pair of axes on a canvas: ``x`` and ``y`` turn data into places."""

    canvas: Canvas
    left: float
    top: float
    right: float
    bottom: float
    x_range: tuple[float, float]
    y_range: tuple[float, float]

    def x(self, value: float) -> float:
        low, high = self.x_range
        return self.left + (value - low) / (high - low) * (self.right - self.left)

    def y(self, value: float) -> float:
        low, high = self.y_range
        return self.bottom - (value - low) / (high - low) * (self.bottom - self.top)

    def points(self, xs: Sequence[float], ys: Sequence[float]) -> list[tuple[float, float]]:
        return [(self.x(a), self.y(b)) for a, b in zip(xs, ys, strict=True)]

    def axes(
        self, x_ticks: Sequence[float], y_ticks: Sequence[tuple[float, str]], *,
        x_title: str = "", x_labels: bool = True,
    ) -> None:  # fmt: skip
        """Hairlines at the y ticks, tick labels, and the name and unit of the x axis below.

        What the y axis is goes into the panel's heading, where it is read without turning the
        head: no rotated text.
        """
        theme = self.canvas.theme
        for value, label in y_ticks:
            place = self.y(value)
            self.canvas.line([(self.left, place), (self.right, place)], theme.line, width=1)
            self.canvas.text(self.left - 8, place + 5, label, size=SMALL, anchor="end", muted=True)
        for value in x_ticks:
            place = self.x(value)
            self.canvas.line([(place, self.bottom), (place, self.bottom + 5)], theme.muted, width=1)
            if x_labels:
                self.canvas.text(
                    place, self.bottom + 21, f"{value:g}", size=SMALL, anchor="middle", muted=True
                )
        if x_title:
            middle = (self.left + self.right) / 2
            self.canvas.text(
                middle, self.bottom + 43, x_title, size=SMALL, anchor="middle", muted=True
            )

    def heading(self, text: str, unit: str = "") -> None:
        """The panel's name, and after it the unit of its y axis."""
        y = self.top - 12
        self.canvas.text(self.left, y, text, bold=True)
        if unit:
            after = self.left + text_width(text, TEXT) * 1.06 + 8
            self.canvas.text(after, y, unit, size=SMALL, muted=True)
