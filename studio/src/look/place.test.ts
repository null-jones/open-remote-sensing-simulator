import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { gazeOf, placeOf, selectionAt, spotOf, viewOf } from './place';

const product = (
  rows: number,
  cols: number,
  ground?: Schema<'GroundFrame'>,
  sensor = 'Drone',
): Schema<'ProductDetails'> => ({
  product_id: 'p',
  path: 'outputs/p',
  partial: false,
  rows,
  cols,
  layers: [],
  provenance: { extra: { settings: { scene: 'Car park', sensor } } },
  georeference: null,
  ground,
});
// 10 m east of the origin, 1 m pixels from x = 0 eastwards and y = 100 southwards; and the same
// ground with pixels of 4 m.
const fine = placeOf(product(100, 100, { crs: 'scene', transform: [0, 1, 0, 100, 0, -1] }));
const coarse = placeOf(product(25, 25, { crs: 'scene', transform: [0, 4, 0, 100, 0, -4] }));
const pixel = (row: number, col: number, rows = 1, cols = 1, area = false) => ({
  row,
  col,
  rows,
  cols,
  slot: 0,
  area,
});

describe('positions of pictures of one scene', () => {
  it('carries a pixel to the pixel over the same ground', () => {
    expect(coarse.key).toBe(fine.key);
    const spot = spotOf(pixel(41, 9), fine);
    expect(spot.from).toEqual([9.5, 58.5]);
    expect(selectionAt(spot, coarse)).toMatchObject({ row: 10, col: 2, rows: 1, cols: 1 });
    // and back to where it was picked, not to the middle of the coarse pixel
    expect(selectionAt(spot, fine)).toMatchObject({ row: 41, col: 9 });
  });

  it('carries an area, and drops what lies outside', () => {
    const spot = spotOf(pixel(8, 8, 12, 8, true), fine);
    expect(selectionAt(spot, coarse)).toMatchObject({ row: 2, col: 2, rows: 3, cols: 2 });
    const off = spotOf(pixel(0, 0), placeOf(product(100, 100, undefined)));
    expect(selectionAt({ ...off, from: [500, 0], to: [500, 0] }, coarse)).toBeUndefined();
  });

  it('without the ground, shares positions only between pictures of one view', () => {
    const view = {
      view_zenith_deg: 10,
      view_azimuth_deg: 180,
      sensor_altitude_m: 90,
      scene_centre_offset_m: [0, 0],
    };
    const tilted = (change: object = {}, camera: object = { nadir_gsd_m: 0.05 }, id = 'p') =>
      placeOf({
        ...product(64, 64),
        product_id: id,
        provenance: {
          extra: {
            settings: { scene: 'Car park', sensor: 'Drone' },
            camera,
            acquisition: { ...view, ...change },
          },
        },
      });
    const a = tilted();
    expect(tilted({}, undefined, 'q').key).toBe(a.key);
    for (const change of [
      { sensor_altitude_m: 45 },
      { view_zenith_deg: 20 },
      { view_azimuth_deg: 90 },
      { scene_centre_offset_m: [5, 0] },
      { scene_centre_offset_m: [0, 5] },
      { image_top_azimuth_deg: 30 },
    ])
      expect(tilted(change).key, JSON.stringify(change)).not.toBe(a.key);
    expect(tilted({}, { nadir_gsd_m: 0.025 }).key).not.toBe(a.key);
    // what a record leaves out is unknown, not the same as another's
    for (const change of [{ sensor_altitude_m: null }, { view_azimuth_deg: undefined }])
      expect(tilted(change, undefined, 'q').key).not.toBe(tilted(change, undefined, 'r').key);
    expect(tilted({}, {}, 'q').key).not.toBe(tilted({}, {}, 'r').key);
  });

  it('keeps the same ground in view at the same size on screen', () => {
    const stage = { width: 400, height: 200 };
    const gaze = gazeOf({ scale: 8, x: -40, y: -16 }, stage, fine);
    expect(gaze).toEqual({ x: 30, y: 85.5, per: 0.125 });
    expect(viewOf(gaze, stage, fine)).toEqual({ scale: 8, x: -40, y: -16 });
    // the coarse picture draws its larger pixels four times as large
    expect(viewOf(gaze, stage, coarse).scale).toBe(32);
  });
});
