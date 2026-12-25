import { describe, expect, it } from 'vitest';

import { clampBox, cornerTo, keyed, spoken, type Limits } from './box';

const LIMITS: Limits = { data: [-100, -80, 100, 80], min: 100, max: 600 };
const BOX = { east: 0, north: 0, width: 300, height: 300 };

describe('the box on a map', () => {
  it('stays within the sizes and the data', () => {
    expect(clampBox({ east: 500, north: -500, width: 20, height: 900 }, LIMITS)).toEqual({
      east: 100,
      north: -80,
      width: 100,
      height: 600,
    });
  });

  it('keeps the opposite corner while a corner is dragged', () => {
    const next = cornerTo(BOX, [1, 1], [50, 100], LIMITS);
    expect([next.east - next.width / 2, next.north - next.height / 2]).toEqual([-150, -150]);
    expect([next.width, next.height]).toEqual([200, 250]);
  });

  it('moves by arrows and grows by plus and minus', () => {
    expect(keyed(BOX, 'ArrowRight', false, LIMITS)?.east).toBe(10);
    expect(keyed(BOX, 'ArrowDown', true, LIMITS)?.north).toBe(-50);
    expect(keyed(BOX, '-', false, LIMITS)?.width).toBe(290);
    expect(keyed(BOX, '+', true, LIMITS)?.height).toBe(350);
    expect(keyed(BOX, 'Tab', false, LIMITS)).toBeUndefined();
  });

  it('is said with its content', () => {
    expect(spoken({ ...BOX, east: -20 }, { buildings: 6, road_km: 0.2, trees: 4 })).toBe(
      'Box 300 by 300 m, 20 m west, 0 m north of the middle: 6 buildings, 0.2 km of road, 4 trees.',
    );
  });
});
