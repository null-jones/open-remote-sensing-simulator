import { describe, expect, it } from 'vitest';

import { cellsOf, drawn } from './Build';
import { duration, span, sunHigh } from './format';
import { captionOf } from './Frames';
import { tileSide } from './tiles';

const chip = (i: number, state = 'made') => ({
  id: String(i).padStart(5, '0'),
  split: 'train',
  recipe: 'car_park',
  state: state as 'made' | 'failed',
  objects: {},
  noise_over_rule: false,
});

describe('cellsOf', () => {
  it('shows made, the one being made and those to come', () => {
    const cells = cellsOf(4, [chip(0), chip(1, 'failed')], true);
    expect(cells.map((c) => c.state)).toEqual(['made', 'failed', 'next', 'to-come']);
  });

  it('has nothing being made in a stopped build', () => {
    expect(cellsOf(2, [chip(0)], false).map((c) => c.state)).toEqual(['made', 'to-come']);
  });

  it('lets one cell stand for several images, never more than 400 cells', () => {
    const cells = cellsOf(
      1000,
      Array.from({ length: 5 }, (_, i) => chip(i)),
      true,
    );
    expect(cells).toHaveLength(334);
    expect([cells[0]!.chip?.id, cells[1]!.chip?.id, cells[2]!.state]).toEqual([
      '00002',
      '00004',
      'to-come',
    ]);
  });
});

describe('drawn', () => {
  it('reads shares in per cent and times to the minute', () => {
    expect(drawn(0.57, 'fraction')).toBe('57 %');
    expect(drawn(36.99, 'deg')).toBe('36.99°');
    expect(drawn('2024-07-21T10:09:24Z', 'UTC')).toBe('2024-07-21 10:09 UTC');
    expect(drawn('continental')).toBe('continental');
  });
});

describe('what is said', () => {
  it('counts long times in days', () => {
    expect(span(550 * 3600, 1232 * 3600)).toBe('23–51 days');
    expect(duration(47 * 3600)).toBe('47 h');
  });

  it('says the height of the sun, not its distance from overhead', () => {
    expect(sunHigh(61)).toBe('29° high');
    const draw = [{ title: 'Sun zenith', value: 61 }];
    expect(captionOf({ draw }, 'train')).toBe('Sun 29° high · Train');
  });
});

describe('the side of a tile', () => {
  it('fills the room with few images and stops where an image has no more to show', () => {
    expect(tileSide(1, 2000, 1200, 8, 104)).toBe(512);
    expect(tileSide(8, 1024, 600, 8, 104)).toBe(250);
  });

  it('shrinks with more images, then keeps its least and lets the room scroll', () => {
    const side = tileSide(40, 1600, 800, 8, 104);
    const across = Math.floor(1608 / (side + 8));
    expect(across * Math.floor(808 / (side + 8))).toBeGreaterThanOrEqual(40);
    expect(side).toBeGreaterThan(150);
    expect(tileSide(400, 700, 300, 2, 48)).toBe(48);
  });
});
