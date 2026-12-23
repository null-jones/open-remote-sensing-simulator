import { describe, expect, it } from 'vitest';

import { toCsv } from './csv';
import { fit, presetsFor, rectFrom, ticks, toPixel, zoomAt, threeDigits } from './math';

describe('view geometry', () => {
  const image = { width: 200, height: 100 };

  it('fits and centres the image', () => {
    const view = fit(image, { width: 432, height: 432 });
    expect(view).toEqual({ scale: 2, x: 16, y: 116 });
  });

  it('zooms about the pointer', () => {
    const before = { scale: 2, x: 10, y: 20 };
    const after = zoomAt(before, 3, 110, 60);
    expect(toPixel(after, 110, 60)).toEqual(toPixel(before, 110, 60));
  });

  it('clips a drag to the image', () => {
    expect(rectFrom({ row: 90, col: 5 }, { row: 130, col: -4 }, image)).toEqual({
      row: 90,
      col: 0,
      rows: 10,
      cols: 6,
    });
  });
});

describe('spectra', () => {
  it('offers only presets the bands reach', () => {
    const vnir = Array.from({ length: 61 }, (_, i) => 400 + 10 * i);
    expect(presetsFor(vnir, [2, 1, 0]).map((p) => p.id)).toEqual(['true', 'cir']);
  });

  it('makes round ticks', () => {
    expect(ticks(400, 2500, 5)).toEqual([500, 1000, 1500, 2000, 2500]);
  });

  it('writes missing values as empty fields', () => {
    const csv = toCsv({ name: 'wavelength_nm', values: [400, 410] }, '1', [
      { name: 'pixel, a', values: [0.5, null] },
    ]);
    expect(csv).toBe('wavelength_nm,"pixel, a [1]"\n400,0.5\n410,\n');
  });
});

describe('threeDigits', () => {
  it('keeps the zeros, so that a column lines up', () => {
    expect([0.047, 0.2, 61, 0, 1234, 0.00001, null].map(threeDigits)).toEqual([
      '0.0470',
      '0.200',
      '61.0',
      '0.00',
      '1234',
      '1.00e-5',
      '—',
    ]);
  });
});
