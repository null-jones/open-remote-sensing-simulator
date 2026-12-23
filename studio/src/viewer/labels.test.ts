import { describe, expect, it } from 'vitest';

import { placeLabel, type Box } from './labels';

const mark: Box = { x: 100, y: 100, width: 12, height: 12 };
const meets = (a: Box, b: Box) =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

describe('placeLabel', () => {
  it('stands to the upper right of a mark that is alone', () => {
    expect(placeLabel(mark, 16, 16, [mark])).toEqual({ x: 115, y: 92, width: 16, height: 16 });
  });
  it('moves clear of a mark close by and of its number', () => {
    const near: Box = { x: 116, y: 96, width: 12, height: 12 };
    const first = placeLabel(mark, 16, 16, [mark, near]);
    const second = placeLabel(near, 16, 16, [mark, near, first]);
    for (const box of [first, second]) {
      expect(meets(box, mark)).toBe(false);
      expect(meets(box, near)).toBe(false);
    }
    expect(meets(first, second)).toBe(false);
  });
});
