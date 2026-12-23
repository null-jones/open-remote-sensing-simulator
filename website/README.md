# The documentation site

Built from `docs/` with [Zensical](https://zensical.org), published by
`.github/workflows/site.yml` at <https://elliej.dev/open-remote-sensing-simulator/>.

```bash
mise run site         # build into build/site; a broken link or anchor fails
mise run site-serve   # serve it with reload; run again after editing docs/
```

| File | What it is |
|---|---|
| `nav.yml` | The navigation: pages by file name, so that a moved page needs no change |
| `home.md` | The first page. It has the download buttons |
| `config.yml` | Zensical's settings |
| `assets/`, `overrides/` | Style, the equation script and two small template changes |
| `package.json` | KaTeX, which draws the equations; served by the site itself |

`scripts/site.py` stages a copy of `docs/` for the build and says what it changes; the files in
`docs/` stay as GitHub shows them. The site asks no other server for anything and sets no cookie.

Zensical and what it needs are the uv group `docs`: MIT and BSD, and `pathspec` (MPL-2.0), which
mypy already brings. KaTeX is MIT, its fonts OFL-1.1. The theme's scripts and icons come with
`zensical-ui` (MIT); their licence files are in that package.
