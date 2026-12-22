import { describe, expect, it } from 'vitest';

import {
  dropsView,
  inPixels,
  newMemory,
  remember,
  restorable,
  SENSORS,
  sensorPatch,
  type Memory,
  type SensorChoice,
} from './choices';
import { merged } from './documents';

const [drone, spectrometer, sentinel, landsat] = SENSORS;

describe('choosing a sensor (WP-2.4d)', () => {
  it('writes the sensor and drops what was fitted to the one before', () => {
    const run = {
      outputs: ['radiance', 'dn'],
      spectral_grid: { start_nm: 400 },
      acquisition: { sensor_altitude_m: 180, view_zenith_deg: 10 },
    };
    const patch = sensorPatch(run, sentinel!, false);
    expect(patch).toEqual({
      sensor: { preset: 'sentinel2a_msi', path: null },
      spectral_grid: null,
      acquisition: { sensor_altitude_m: null, view_zenith_deg: null },
      outputs: ['radiance'],
    });
    expect(dropsView(patch)).toBe(true);
    expect(dropsView(sensorPatch(run, spectrometer!, true))).toBe(false);
  });
});

/** A run as a sensor card leaves it, turned as the cards turn it. */
type Run = {
  sensor: { preset?: string; path?: string };
  outputs?: string[];
  spectral_grid?: unknown;
  acquisition?: Record<string, number>;
};

const keyOf = (run: Run) => (run.sensor.preset ?? run.sensor.path)!;
const keyFor = (c: SensorChoice) => ('preset' in c ? c.preset : `sensors/${c.document}.yaml`);
const givesDn = (c: SensorChoice) => !('preset' in c);

function turn(memory: Memory, run: Run, to: SensorChoice): Run {
  const before = restorable(memory, run, keyFor(to));
  const after = merged(run, sensorPatch(run, to, givesDn(to), before)) as Run;
  remember(memory, keyOf(run), run, after);
  return after;
}

/** Everything a switch may change is set, so that everything has something to lose. */
const full = (on: SensorChoice): Run => ({
  sensor: 'preset' in on ? { preset: on.preset } : { path: `sensors/${on.document}.yaml` },
  outputs: givesDn(on) ? ['radiance', 'dn'] : ['radiance'],
  spectral_grid: { start_nm: 400 },
  acquisition: { sensor_altitude_m: 180, view_zenith_deg: 10, view_azimuth_deg: 90 },
});

describe('going back to a sensor (B5)', () => {
  it('gives exactly the first state back, for every pair, when nobody touched anything', () => {
    for (const from of SENSORS)
      for (const to of SENSORS) {
        if (from === to) continue;
        const memory = newMemory();
        const start = full(from);
        expect(turn(memory, turn(memory, start, to), from)).toEqual(start);
      }
  });

  it('gives it back through a third sensor too', () => {
    const memory = newMemory();
    const start = full(drone!);
    const there = turn(memory, turn(memory, start, sentinel!), spectrometer!);
    expect(turn(memory, there, drone!)).toEqual(start);
  });

  it('keeps an edit made in between, and brings the other fields back', () => {
    const memory = newMemory();
    const start = full(drone!);
    const satellite = turn(memory, start, sentinel!);
    const edited = { ...satellite, outputs: ['class_mask'] };
    expect(turn(memory, edited, drone!)).toEqual({ ...start, outputs: ['class_mask'] });
  });

  it('keeps an edit made before a third sensor was chosen', () => {
    const memory = newMemory();
    const start = full(drone!);
    const satellite = turn(memory, start, sentinel!);
    const edited = { ...satellite, acquisition: { view_zenith_deg: 3 } };
    const back = turn(memory, turn(memory, edited, landsat!), drone!);
    expect(back.acquisition).toEqual({ sensor_altitude_m: 180, view_azimuth_deg: 90 });
  });

  it('takes an Undo for no edit', () => {
    const memory = newMemory();
    const start = full(drone!);
    const satellite = turn(memory, start, sentinel!);
    turn(memory, satellite, spectrometer!);
    // Undo of the last switch: the satellite's state is back.
    expect(turn(memory, satellite, drone!)).toEqual(start);
  });

  it('does not put a satellite where a drone was flown', () => {
    const memory = newMemory();
    const satellite = turn(memory, full(drone!), sentinel!);
    const flown = turn(memory, satellite, drone!);
    const lower = { ...flown, acquisition: { sensor_altitude_m: 90, view_zenith_deg: 10 } };
    expect(turn(memory, lower, sentinel!).acquisition).toEqual({});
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
