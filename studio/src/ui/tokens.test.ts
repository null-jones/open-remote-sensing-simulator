import { readFileSync } from 'node:fs';
import path from 'node:path';

import { describe, expect, it } from 'vitest';

const read = (name: string) => readFileSync(path.join(import.meta.dirname, name), 'utf8');
const tokens = read('tokens.css');

/** The colours of one theme, by name without `--ui-`. */
function theme(selector: string): Record<string, string> {
  const start = tokens.indexOf(`${selector} {`);
  expect(start).toBeGreaterThan(-1);
  const block = tokens.slice(start, tokens.indexOf('\n}', start));
  return Object.fromEntries(
    [...block.matchAll(/--ui-([\w-]+): (#[0-9a-f]{6});/g)].map((m) => [m[1]!, m[2]!]),
  );
}
const channels = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

/** Relative luminance and contrast ratio as WCAG 2.2 defines them. */
const luminance = (hex: string) => {
  const [r = 0, g = 0, b = 0] = channels(hex).map((c) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a: string, b: string) => {
  const [low = 0, high = 0] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
};

it('computes contrast as WCAG does', () => {
  expect(contrast('#ffffff', '#000000')).toBeCloseTo(21, 6);
  expect(contrast('#777777', '#ffffff')).toBeCloseTo(4.48, 2); // the well-known near miss
});

describe.each(["[data-theme='dark']", "[data-theme='light']"])('%s', (selector) => {
  const c = theme(selector);
  const text = [
    ...['stage', 'well', 'bg', 'panel', 'raised', 'chosen']
      .filter((on) => on !== 'stage')
      .map((on) => ['ink', on]),
    ...['well', 'bg', 'panel', 'raised'].map((on) => ['muted', on]),
    ...['bg', 'panel', 'raised'].flatMap((on) => [
      ['caution', on],
      ['bad', on],
    ]),
    ['on-accent', 'accent'],
  ] as [string, string][];
  it.each(text)('text: %s on %s has 4.5 to 1', (a, b) =>
    expect(contrast(c[a]!, c[b]!)).toBeGreaterThanOrEqual(4.5),
  );
  const shapes = ['bg', 'panel', 'raised', 'well'].flatMap((on) =>
    ['accent', 'edge', 'focus'].map((a) => [a, on]),
  ) as [string, string][];
  it.each([...shapes, ['pin-1', 'bg'], ['pin-2', 'bg'], ['pin-3', 'bg']] as [string, string][])(
    'shape: %s on %s has 3 to 1',
    (a, b) => expect(contrast(c[a]!, c[b]!)).toBeGreaterThanOrEqual(3),
  );
  it('tells what is chosen from what is raised', () => {
    // A menu lies on `raised` and marks with `chosen`: they must be seen apart.
    expect(contrast(c['chosen']!, c['raised']!)).toBeGreaterThanOrEqual(1.2);
  });
  it('surrounds pictures with greys that have no tint', () => {
    for (const name of ['stage', 'well', 'bg', 'panel', 'raised', 'chosen', 'line', 'edge'])
      expect(new Set(channels(c[name]!)).size, name).toBe(1);
  });
});

describe.each(['dark', 'light'])('the older pages, %s', (name) => {
  const c = theme(`[data-theme='${name}']`);
  const css = read('../styles.css');
  const start = css.indexOf(`[data-theme='${name}'] {`);
  const block = css.slice(start, css.indexOf('\n}', start));
  const own = Object.fromEntries(
    [...block.matchAll(/--([\w-]+): (#[0-9a-f]{6});/g)].map((m) => [m[1]!, m[2]!]),
  );
  it('take their accent from the tokens', () => {
    expect(block).toContain('--accent: var(--ui-accent);');
    expect(block).toContain('--accent-text: var(--ui-on-accent);');
  });
  it.each(['bg', 'panel', 'raised', 'field'])('can read the accent on %s', (on) =>
    expect(contrast(c['accent']!, own[on]!)).toBeGreaterThanOrEqual(4.5),
  );
});

it('gives both themes the same colours to name', () => {
  expect(Object.keys(theme("[data-theme='light']"))).toEqual(
    Object.keys(theme("[data-theme='dark']")),
  );
});

describe('ui.css', () => {
  const css = read('ui.css').replace(/\/\*[\s\S]*?\*\//g, '');
  it('takes every colour and every time from the tokens, so that themes and calm hold', () => {
    expect(css.match(/#[0-9a-f]{3,8}\b(?!\))|rgba?\(|hsla?\(/gi)).toBeNull();
    expect(css.match(/\b[\d.]+m?s\b/g)).toBeNull();
  });
  it('uses only tokens that exist', () => {
    const defined = new Set([...tokens.matchAll(/(--ui-[\w-]+):/g)].map((m) => m[1]));
    const used = [...css.matchAll(/var\((--ui-[\w-]+)/g)].map((m) => m[1]);
    expect(used.filter((name) => !defined.has(name))).toEqual([]);
  });
  it('writes nothing smaller than 13 px', () => {
    const sizes = [...(css + tokens).matchAll(/(?:font-size|--ui-text[\w-]*): (\d+)px/g)];
    expect(sizes.length).toBeGreaterThan(3);
    expect(Math.min(...sizes.map((m) => Number(m[1])))).toBeGreaterThanOrEqual(13);
  });
});

it('ships the licence of the font beside it', () => {
  const licence = read('fonts/OFL.txt');
  expect(licence).toContain('© 2023 Adobe');
  expect(licence).toContain('SIL OPEN FONT LICENSE Version 1.1');
});
