import { describe, expect, it } from 'vitest';

import { fittedOf, inPixels, SENSORS, sensorPatch } from './choices';

const [drone, , sentinel] = SENSORS;

describe('choosing a sensor (WP-2.4d)', () => {
  it('writes the sensor and drops what was fitted to the one before', () => {
    const run = {
      outputs: ['radiance', 'dn'],
      spectral_grid: { start_nm: 400 },
      acquisition: { sensor_altitude_m: 180 },
    };
    expect(sensorPatch(run, sentinel!, false)).toEqual({
      sensor: { preset: 'sentinel2a_msi', path: null },
      spectral_grid: null,
      acquisition: { sensor_altitude_m: null },
      outputs: ['radiance'],
    });
  });

  it('gives a sensor back the view it had when it was left', () => {
    const before = fittedOf({
      outputs: ['radiance', 'dn'],
      acquisition: { sensor_altitude_m: 180, view_zenith_deg: 10 },
    });
    const now = { outputs: ['radiance'], acquisition: { view_zenith_deg: 10 } };
    expect(sensorPatch(now, drone!, true, before)).toEqual({
      sensor: { path: 'sensors/uav_multispectral.yaml', preset: null },
      acquisition: { sensor_altitude_m: 180 },
      outputs: ['radiance', 'dn'],
    });
  });

  it('touches nothing else when there is nothing to drop', () => {
    expect(sensorPatch({ outputs: ['radiance', 'dn'] }, drone!, true)).toEqual({
      sensor: { path: 'sensors/uav_multispectral.yaml', preset: null },
    });
  });
});

describe('the size of a pixel in words (WP-2.4d)', () => {
  it('counts a 4.5 m car where there are vehicles', () => {
    expect(inPixels(0.12, ['building', 'vehicle'])).toBe('1 car = 38 px');
    expect(inPixels(30, ['van'])).toBe('1 car < 1 px');
  });

  it('says the pixel’s size where there are none', () => {
    expect(inPixels(30, ['tree'])).toBe('1 px = 30 m');
    expect(inPixels(0.082, [])).toBe('1 px = 8 cm');
  });
});
