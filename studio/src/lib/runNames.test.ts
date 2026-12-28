import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { runNames } from './runNames';

const job = (id: string, state: string): Schema<'JobStatus'> =>
  ({
    job_id: id,
    state,
    operation: 'run.execute',
    output_path: `outputs/${id}`,
    submitted_utc: `2026-01-0${id}T00:00:00Z`,
    inputs: [
      { kind: 'scene', name: 'car_park' },
      { kind: 'sensor', name: 'uav_multispectral' },
    ],
  }) as unknown as Schema<'JobStatus'>;

const picture = (id: string, over: object = {}): Schema<'ProductSummary'> => ({
  product_id: id,
  path: `outputs/${id}/cube.zarr`,
  partial: false,
  layers: [],
  scene: 'Car park, measured surroundings',
  sensor: 'Drone camera (5 bands)',
  sun_elevation_deg: 23,
  ...over,
});

describe('names of runs without a picture', () => {
  it("take the scene's title and lengthen no other name", () => {
    const names = runNames([job('1', 'succeeded'), job('2', 'running')], [picture('1')]);
    expect([names.get('1'), names.get('2')]).toEqual(['Drone', 'Drone (2)']);
  });
});
