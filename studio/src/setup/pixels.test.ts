import { describe, expect, it } from 'vitest';

import { averaged, pixelsAcross } from './pixels';

/** A 4 x 2 picture: black and white in alternate columns on the left, grey 100 on the right. */
const picture = {
  width: 4,
  height: 2,
  data: new Uint8ClampedArray(
    [0, 1].flatMap(() => [0, 255, 100, 100].flatMap((v) => [v, v, v, 255])),
  ),
};

describe('a sensor’s pixels over the ground (WP-2.4d)', () => {
  it('averages the light, not the code values', () => {
    const [left, , , alpha, right] = averaged(picture, 2, 1).data;
    // Half of white light is sRGB 188 (IEC 61966-2-1), not 128.
    expect(left).toBe(188);
    expect(alpha).toBe(255);
    expect(right).toBe(100);
  });

  it('gives one even colour when a pixel is larger than the ground shown', () => {
    expect(pixelsAcross(48, 100, 420)).toBe(1);
    expect(averaged(picture, 1, 1).data).toHaveLength(4);
  });

  it('puts the ground size over the pixel size, up to what the picture holds', () => {
    expect(pixelsAcross(48, 10, 420)).toBe(5);
    expect(pixelsAcross(48, 0.01, 420)).toBe(420);
  });
});
