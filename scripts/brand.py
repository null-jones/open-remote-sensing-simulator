"""Write the brand SVGs in docs/assets/brand/ (see its README.md).

The mark is the Studio's (studio/src/ui/Mark.tsx) and the word "ORSS" is its outlines. The other
text is turned into outlines from the Studio's font, so no SVG needs a font to show.

    mise exec -- uv run --no-project --with fonttools==4.63.0 --with brotli==1.2.0 \
        python scripts/brand.py
    node scripts/brand_png.mjs
"""

import base64
import re
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "brand"
FONT = ROOT / "studio" / "src" / "ui" / "fonts" / "orss-bench-sans.woff2"
MARK_TSX = ROOT / "studio" / "src" / "ui" / "Mark.tsx"

# The values of studio/src/ui/tokens.css (--ui-ink, --ui-accent, --ui-bg).
DARK = {"ink": "#ececec", "accent": "#b9d65c", "bg": "#171717", "muted": "#a8a8a8"}
LIGHT = {"ink": "#1a1a1a", "accent": "#4d6b00"}

SQUARES = "M1 1h9v9H1zM11 1h4v4h-4zM11 6h4v4h-4zM1 11h4v4H1zM6 11h4v4H6z"
LOOKED_AT = "M11 11h4v4h-4z"


def word() -> str:
    """The outlines of "ORSS" as the Studio draws them (viewBox 0 -676 2499 700)."""
    match = re.search(r'\sd="(M342 12Q[^"]+)"', MARK_TSX.read_text("utf-8"))
    if match is None:
        raise ValueError(f"{MARK_TSX}: no wordmark outline found")
    return match.group(1)


def mark(ink: str, accent: str) -> str:
    return f'<path fill="{ink}" d="{SQUARES}"/><path fill="{accent}" d="{LOOKED_AT}"/>'


def svg(box: str, width: float, height: float, title: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" width="{width:g}" '
        f'height="{height:g}" role="img" aria-label="{title}"><title>{title}</title>{body}</svg>\n'
    )


def logo(colours: dict[str, str]) -> str:
    # The Studio's lockup: a 20 px mark, 7 px of space, the word 14 px high, centred.
    body = mark(colours["ink"], colours["accent"]) + (
        f'<path fill="{colours["ink"]}" transform="translate(21.6 13.216) scale(0.016)" '
        f'd="{word()}"/>'
    )
    return svg("0 0 61.6 16", 246.4, 64, "ORSS", body)


def outlines(text: str, size: float, weight: int, x: float, y: float, fill: str) -> str:
    font = instantiateVariableFont(TTFont(FONT), {"wght": weight})
    glyphs, names = font.getGlyphSet(), font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    paths, advance = [], 0
    for character in text:
        name = names[ord(character)]
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(pen)
        if commands := pen.getCommands():
            paths.append(f'<path transform="translate({advance})" d="{commands}"/>')
        advance += glyphs[name].width
    return (
        f'<g fill="{fill}" transform="translate({x} {y}) scale({scale:g} {-scale:g})">'
        f"{''.join(paths)}</g>"
    )


def social() -> str:
    picture = base64.b64encode((ROOT / "docs" / "images" / "car-park-simulated.png").read_bytes())
    ink, muted = DARK["ink"], DARK["muted"]
    body = (
        f'<rect width="1280" height="640" fill="{DARK["bg"]}"/>'
        '<svg x="700" width="580" height="640" viewBox="0 0 580 640">'
        '<image width="580" height="640" preserveAspectRatio="xMidYMid slice" '
        f'href="data:image/png;base64,{picture.decode()}"/></svg>'
        f'<g transform="translate(80 120) scale(7)">{mark(ink, DARK["accent"])}</g>'
        f'<path fill="{ink}" transform="translate(228 210) scale(0.135)" d="{word()}"/>'
        + outlines("Open Remote Sensing Simulator", 40, 600, 86, 348, ink)
        + outlines("Spectral images of 3D scenes,", 34, 400, 86, 420, muted)
        + outlines("as a sensor would record them.", 34, 400, 86, 464, muted)
        + outlines("Simulated picture, not a measurement.", 22, 400, 86, 560, muted)
    )
    return svg("0 0 1280 640", 1280, 640, "Open Remote Sensing Simulator", body)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tile = f'<rect width="16" height="16" rx="3" fill="{DARK["bg"]}"/>'
    files = {
        # For a place whose colour is not known: it follows the reader's colour scheme.
        "mark.svg": svg(
            "0 0 16 16",
            64,
            64,
            "ORSS",
            f"<style>.i{{fill:{LIGHT['ink']}}}.a{{fill:{LIGHT['accent']}}}"
            f"@media (prefers-color-scheme:dark){{.i{{fill:{DARK['ink']}}}"
            f".a{{fill:{DARK['accent']}}}}}</style>"
            f'<path class="i" d="{SQUARES}"/><path class="a" d="{LOOKED_AT}"/>',
        ),
        "mark-light.svg": svg("0 0 16 16", 64, 64, "ORSS", mark(LIGHT["ink"], LIGHT["accent"])),
        "mark-dark.svg": svg("0 0 16 16", 64, 64, "ORSS", mark(DARK["ink"], DARK["accent"])),
        "favicon.svg": svg("0 0 16 16", 64, 64, "ORSS", tile + mark(DARK["ink"], DARK["accent"])),
        "logo-light.svg": logo(LIGHT),
        "logo-dark.svg": logo(DARK),
        "social.svg": social(),
    }
    for name, content in files.items():
        (OUT / name).write_text(content, "utf-8")
    # The Studio serves its icon from studio/public/; tests/test_site.py keeps the two the same.
    public = ROOT / "studio" / "public"
    public.mkdir(exist_ok=True)
    (public / "favicon.svg").write_text(files["favicon.svg"], "utf-8")


if __name__ == "__main__":
    main()
