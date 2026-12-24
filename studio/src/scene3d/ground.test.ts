import { describe, expect, it } from 'vitest';

import { between, GroundHeights } from './ground';

describe('the height of the drawn terrain (WP-2.9c-3)', () => {
  // A 20 m square of two triangles, rising 1 m for each 10 m east (x).
  const ground = new GroundHeights([0, 0, 0, 20, 2, 0, 20, 2, 20, 0, 0, 20], [0, 2, 1, 0, 3, 2]);

  it('follows the drawn triangles', () => {
    expect(ground.height(5, 5)).toBeCloseTo(0.5, 9);
    expect(ground.height(15, 18)).toBeCloseTo(1.5, 9);
  });

  it('gives a height off the mesh rather than none', () => {
    expect(ground.height(100, 100)).toBe(2);
  });

  it('is never said to be farther than it is', () => {
    expect(ground.distance(10, 101, 10)).toBeLessThanOrEqual(100);
  });

  it('lays points between two ends', () => {
    expect(between([0, 0], [10, 20], 2)).toEqual([
      [0, 0],
      [5, 10],
      [10, 20],
    ]);
  });
});
