import { describe, expect, it } from 'vitest';

import { overlap, place, type Box } from './place';

const box = (left: number, top: number, width: number, height: number): Box => ({
  left,
  top,
  right: left + width,
  bottom: top + height,
});
/** A text of a fixed area: the wider the note, the lower. */
const heightAt = (width: number) => 40 + 30_000 / width;

// The workspace of docs/development/design/bench.html: rail, picture, a strip below it, settings on the right.
const layouts = [
  { window: { width: 1440, height: 900 }, picture: box(76, 46, 1048, 686), side: 1124 },
  { window: { width: 1024, height: 768 }, picture: box(74, 46, 664, 566), side: 738 },
];

describe.each(layouts)('a note in a $window.width px window', ({ window, picture, side }) => {
  const right = window.width - side;
  const low = picture.bottom;
  const subjects: [string, Box][] = [
    ['the first setting', box(side, 0, right, 285)],
    ['a middle setting', box(side, 285, right, 95)],
    ['the last setting', box(side, window.height - 120, right, 120)],
    ['a chart below the picture', box(76, low, 500, window.height - low)],
    ['a table below the picture', box(576, low, side - 576, window.height - low)],
  ];
  it.each(subjects)('covers neither the picture nor %s', (_, about) => {
    const mark = box(about.left + 50, about.top + 10, 24, 24);
    const spot = place({ mark, about, pictures: [picture], window, heightAt });
    const note = box(spot.left, spot.top, spot.width, heightAt(spot.width));
    expect(overlap(note, picture)).toBe(0);
    expect(overlap(note, about)).toBe(0);
    expect(overlap(note, box(0, 0, window.width, window.height))).toBeCloseTo(
      spot.width * heightAt(spot.width),
      6,
    );
  });
});

describe('a note where there is little room', () => {
  const window = { width: 700, height: 400 };
  it('covers its subject rather than the picture', () => {
    const picture = box(0, 0, 400, 400);
    const about = box(400, 0, 300, 400);
    const mark = box(420, 10, 24, 24);
    const spot = place({ mark, about, pictures: [picture], window, heightAt });
    expect(overlap(box(spot.left, spot.top, spot.width, heightAt(spot.width)), picture)).toBe(0);
  });
  it('stays in the window even when nothing fits', () => {
    const all = box(0, 0, 700, 400);
    const tall = () => 900;
    const spot = place({ mark: all, about: all, pictures: [all], window, heightAt: tall });
    expect(spot.left).toBeGreaterThanOrEqual(6);
    expect(spot.top).toBeGreaterThanOrEqual(6);
    expect(spot.left + spot.width).toBeLessThanOrEqual(694);
  });
});
