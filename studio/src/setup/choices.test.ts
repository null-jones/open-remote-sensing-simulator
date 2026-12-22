import { describe, expect, it } from 'vitest';

import { dropsView, fittedOf, inPixels, restorable, SENSORS, sensorPatch } from './choices';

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

  it('gives a sensor back its altitude and grid, not what else was on the run', () => {
    const drones = { outputs: ['radiance', 'dn'], acquisition: { sensor_altitude_m: 180 } };
    const left = fittedOf(drones);
    // As the switch to the satellite wrote it, then somebody else's edits of other things.
    const wrote = fittedOf({ outputs: ['radiance'] });
    const now = { outputs: ['class_mask'], acquisition: { view_zenith_deg: 0 } };
    const before = restorable(now, left, wrote);
    expect(sensorPatch(now, drone!, true, before)).toEqual({
      sensor: { path: 'sensors/uav_multispectral.yaml', preset: null },
      acquisition: { sensor_altitude_m: 180 },
    });
  });

  it('gives nothing back over an altitude or grid set since the switch (B5)', () => {
    const left = { sensor_altitude_m: 180 };
    const wrote = fittedOf({});
    expect(restorable({ acquisition: { sensor_altitude_m: 90 } }, left, wrote)).toBeUndefined();
    expect(restorable({ spectral_grid: { start_nm: 1 } }, left, wrote)).toBeUndefined();
    expect(restorable({}, left, undefined)).toBeUndefined();
    expect(restorable({}, left, wrote)).toEqual(left);
  });

  it('takes the tilt away for a satellite, and only for a satellite', () => {
    const run = { acquisition: { view_zenith_deg: 10, view_azimuth_deg: 90 } };
    expect(dropsView(run, sentinel!)).toBe(true);
    expect(sensorPatch(run, sentinel!, false).acquisition).toEqual({
      view_zenith_deg: null,
      view_azimuth_deg: null,
    });
    expect(dropsView(run, drone!)).toBe(false);
    expect(sensorPatch(run, drone!, true).acquisition).toBeUndefined();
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
