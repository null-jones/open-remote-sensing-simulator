import { describe, expect, it } from 'vitest';

import { lineRuns } from './math';

describe('lineRuns', () => {
  it('breaks at a missing value', () => {
    expect(lineRuns([1, 2, 3, 4], [1, null, 1, 1], false)).toEqual([[0], [2, 3]]);
  });
  it('joins bands up to 150 nm apart, and no further', () => {
    expect(lineRuns([400, 550, 701, 800], [1, 1, 1, 1], true)).toEqual([
      [0, 1],
      [2, 3],
    ]);
    // Band numbers are not wavelengths: there is no gap to speak of.
    expect(lineRuns([0, 500], [1, 1], false)).toEqual([[0, 1]]);
  });
});
