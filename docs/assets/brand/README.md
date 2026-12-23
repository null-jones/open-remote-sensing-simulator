# The ORSS identity

One mark and one word, used by the README, the documentation site and the Web Studio.

![The ORSS logo on a light background](logo-light.svg)

The mark is one scene pixel seen by ever finer sensors. The coloured square is the pixel being
looked at. It is drawn on a 16 by 16 grid, so its edges are sharp at 16 px.

## Files

| File | Use |
|---|---|
| `logo-light.svg`, `.png` | Mark and word, on a light background |
| `logo-dark.svg`, `.png` | Mark and word, on a dark background |
| `mark.svg` | The mark alone, following the reader's colour scheme |
| `mark-light.svg`, `mark-dark.svg` | The mark alone, for a light or a dark background |
| `favicon.svg`, `favicon-16.png`, `favicon-32.png` | Browser tab: the mark on a dark tile |
| `icon-180.png`, `icon-512.png` | Application icon |
| `social.png` | Social picture, 1280 by 640 |

The "light" and "dark" in a name is the background the file goes **on**.

In a Markdown file that GitHub shows (paths from the repository root):

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-dark.svg">
  <img src="docs/assets/brand/logo-light.svg" alt="ORSS" width="246">
</picture>
```

## Colours

The Studio's (`studio/src/ui/tokens.css`). Greys are neutral, so that nothing around a picture
tints how it is judged.

| Name | Light background | Dark background |
|---|---|---|
| Background | `#f6f6f6` | `#171717` |
| Ink | `#1a1a1a` | `#ececec` |
| Muted ink | `#595959` | `#a8a8a8` |
| Accent | `#4d6b00` | `#b9d65c` |
| Text on the accent | `#ffffff` | `#161a08` |

The lime `#b9d65c` is for dark backgrounds only: on white it cannot be read.

## Fonts

- **Text:** "ORSS Bench Sans", a Latin subset of Source Sans 3 (© 2023 Adobe) under another name,
  SIL Open Font License 1.1. The file and the licence are in `studio/src/ui/fonts/`.
- **Code:** the system's monospaced font.
- **The word "ORSS":** outlines of Source Sans 3 Bold, not live text. All text in the SVGs is
  outlines, so no file needs a font to show.

## Spacing

On the mark's 16-unit grid the word starts 5.6 units after the mark, is 11.2 units high and is
centred on it. Around the logo, leave clear space of at least one small square (4 units) on every
side. Smallest sizes: 16 px for the mark, 64 px wide for the logo.

## Do

- Use the files as they are.
- Use the one-colour mark (all squares in the ink colour) where only one colour can be printed.

## Don't

- Recolour, outline, rotate, stretch or add effects to the mark or the word.
- Move or add squares, or move the colour to another square.
- Put the logo on a picture without a plain tile behind it.
- Use it to suggest that a company, an agency or a satellite operator made or endorses something.

## Making the files again

`scripts/brand.py` writes the SVGs and `scripts/brand_png.mjs` draws the PNGs; the first lines of
each say how.
