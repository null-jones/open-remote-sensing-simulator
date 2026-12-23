/** What a sensor's pixels make of a picture of the ground: each pixel is the mean of the
 * light over it. */

const linear = Float64Array.from({ length: 256 }, (_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

const srgb = (l: number) =>
  Math.round(255 * (l <= 0.0031308 ? 12.92 * l : 1.055 * l ** (1 / 2.4) - 0.055));

export type Pixels = { width: number; height: number; data: Uint8ClampedArray };

/** How many pixels a sensor puts across `widthM` of ground: at least one, and no more than the
 * picture it is made from has. */
export function pixelsAcross(widthM: number, gsdM: number, limit: number): number {
  return Math.max(1, Math.min(limit, Math.round(widthM / gsdM)));
}

/** RGBA sRGB `picture` averaged, in linear light, into `columns` by `rows` blocks. */
export function averaged(picture: Pixels, columns: number, rows: number): Pixels {
  const { width, height, data } = picture;
  const out = new Uint8ClampedArray(columns * rows * 4);
  for (let row = 0; row < rows; row += 1) {
    const top = Math.floor((row * height) / rows);
    const bottom = Math.max(top + 1, Math.floor(((row + 1) * height) / rows));
    for (let column = 0; column < columns; column += 1) {
      const left = Math.floor((column * width) / columns);
      const right = Math.max(left + 1, Math.floor(((column + 1) * width) / columns));
      const sum = [0, 0, 0];
      for (let y = top; y < bottom; y += 1)
        for (let x = left; x < right; x += 1)
          for (let c = 0; c < 3; c += 1) sum[c]! += linear[data[(y * width + x) * 4 + c]!]!;
      const at = (row * columns + column) * 4;
      const count = (bottom - top) * (right - left);
      for (let c = 0; c < 3; c += 1) out[at + c] = srgb(sum[c]! / count);
      out[at + 3] = 255;
    }
  }
  return { width: columns, height: rows, data: out };
}

/** A picture of `patchM` metres of ground as pixels of `gsdM` metres would hold it. */
export function coarse(source: Parameters<typeof averaged>[0], patchM: number, gsdM: number) {
  const columns = pixelsAcross(patchM, gsdM, source.width);
  const rows = Math.max(1, Math.round((columns * source.height) / source.width));
  return { columns, rows, data: averaged(source, columns, rows).data };
}
