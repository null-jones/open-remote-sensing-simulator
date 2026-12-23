import { describe, expect, test } from 'vitest';

import { merged } from './documents';
import { sunOf } from './sun';

const origin = { latitude_deg: 51.5, longitude_deg: -0.1, height_m: 30 };
const angles = { type: 'angles', solar_zenith_deg: 30, solar_azimuth_deg: 180 };

describe('which document holds the sun', () => {
  test('the run’s angles come before its scene’s', () => {
    const sun = sunOf(
      { acquisition: { solar_zenith_deg: 40, solar_azimuth_deg: 90 } },
      { sun: angles },
    );
    expect(sun).toMatchObject({ mode: 'angles', in: 'run', zenith: 40, azimuth: 90 });
  });

  test('the scene’s angles are changed in the scene', () => {
    const sun = sunOf({}, { sun: angles });
    expect(sun.mode === 'angles' && sun.set({ solar_zenith_deg: 10 })).toEqual({
      in: 'scene',
      patch: { sun: { solar_zenith_deg: 10 } },
    });
  });

  test('a run’s time keeps the place with the run, and takes the scene’s until then', () => {
    const sun = sunOf(
      { acquisition: { time_utc: '2024-06-21T10:30:00Z' } },
      { sun: angles, origin },
    );
    expect(sun).toMatchObject({ mode: 'time', in: 'run', place: origin });
    expect(sun.mode === 'time' && sun.setPlace(origin)).toEqual({
      in: 'run',
      patch: { acquisition: { place: origin } },
    });
  });

  test('a scene’s time and place are changed in the scene', () => {
    const sun = sunOf({}, { sun: { type: 'time', time_utc: '2024-06-21T10:30:00Z' }, origin });
    expect(sun.mode === 'time' && sun.setTime('2024-06-21T11:00:00Z')).toEqual({
      in: 'scene',
      patch: { sun: { time_utc: '2024-06-21T11:00:00Z' } },
    });
    expect(sun.mode === 'time' && sun.setPlace(origin)).toMatchObject({ in: 'scene' });
  });
});

test('a change is shown before it is saved, as a merge patch would make it', () => {
  expect(merged({ a: { preset: 'x', n: 1 }, b: 2 }, { a: { path: 'y', preset: null } })).toEqual({
    a: { path: 'y', n: 1 },
    b: 2,
  });
});
