import { describe, expect, it } from 'vitest';

import { pixelLines } from './geometry';

describe('the pixels on the ground (WP-2.4d)', () => {
  const square = [
    [0, 100],
    [100, 100],
    [100, 0],
    [0, 0],
  ];

  it('draws every edge of a small image', () => {
    const lines = pixelLines(square, 10, 10);
    expect(lines).toHaveLength((11 + 11) * 2);
    expect(lines.slice(0, 2)).toEqual([
      [0, 100],
      [0, 0],
    ]);
  });

  it('draws only the 20 pixels at the middle of a large one', () => {
    const lines = pixelLines(square, 1000, 1000);
    expect(lines).toHaveLength((21 + 21) * 2);
    // Columns 490 to 510 of 1000 over 100 m: 49 to 51 m east.
    expect(lines[0]![0]).toBeCloseTo(49);
    expect(lines[40]![0]).toBeCloseTo(51);
  });
});
