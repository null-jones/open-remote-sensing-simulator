import { describe, expect, it } from 'vitest';

import { readAngle } from './angle';

const LAT = ['N', 'S'] as const;
const LON = ['E', 'W'] as const;
const value = (text: string, of: typeof LAT | typeof LON, current: number) => {
  const read = readAngle(text, of, of === LAT ? 90 : 180, current);
  return 'value' in read ? read.value : read.problem;
};

describe('a typed latitude or longitude (B4)', () => {
  it('reads all four quadrants by letter, whatever stood there', () => {
    for (const current of [-10, 0, 10]) {
      expect(value('33.87 S', LAT, current)).toBe(-33.87);
      expect(value('51.5n', LAT, current)).toBe(51.5);
      expect(value('151.21 E', LON, current)).toBe(151.21);
      expect(value('W 75°', LON, current)).toBe(-75);
    }
  });

  it('takes a minus as south or west on either side', () => {
    for (const current of [-10, 10]) {
      expect(value('-33.87', LAT, current)).toBe(-33.87);
      expect(value('-75', LON, current)).toBe(-75);
      expect(value('−75', LON, current)).toBe(-75);
    }
  });

  it('keeps the side shown for a bare number', () => {
    expect(value('75', LON, -0.1)).toBe(-75);
    expect(value('151.21', LON, 0.1)).toBe(151.21);
    expect(value('+75', LON, -0.1)).toBe(75);
    expect(value('0', LAT, -5)).toBe(0);
  });

  it('refuses what it cannot mean', () => {
    for (const text of ['', 'x', '91', '-5 N', '10 E', 'N 10 S'])
      expect(typeof value(text, LAT, 1)).toBe('string');
    expect(value('181', LON, 1)).toBe('At most 180');
  });
});
