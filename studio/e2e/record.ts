/** Gives a sample picture the record a run would have made of its camera, so that pictures with
 * the same one can be told to see the same. */
import { spawnSync } from 'node:child_process';
import path from 'node:path';

import { expect } from './server';

const ROOT = path.resolve(import.meta.dirname, '../..');
const PYTHON = path.join(ROOT, '.venv/bin/python');

const SCRIPT = `
import sys
from dataclasses import replace
from orss.io import Product, read_zarr, write_zarr
folder, scene, altitude, zenith = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
with read_zarr(folder + '/cube.zarr') as found:
    product = found.load()
extra = dict(product.provenance.extra) | {
    'settings': {'scene': scene, 'sensor': 'Drone camera', 'air': 'Summer'},
    'camera': {'rows': product.rows, 'columns': product.cols, 'nadir_gsd_m': altitude / 2000},
    'acquisition': {'view_zenith_deg': zenith, 'view_azimuth_deg': 180.0,
                    'sensor_altitude_m': altitude, 'scene_centre_offset_m': [0.0, 0.0],
                    'solar_zenith_deg': 30.0},
}
write_zarr(Product(product.layers, replace(product.provenance, extra=extra)),
           folder, 'cube.zarr', overwrite=True)
`;

export function record(
  workspace: string,
  slug: string,
  name: string,
  view: { scene?: string; altitude?: number; zenith?: number } = {},
) {
  const { scene = 'Car park', altitude = 90, zenith = 10 } = view;
  const folder = path.join(workspace, slug, 'outputs', name);
  const done = spawnSync(PYTHON, ['-c', SCRIPT, folder, scene, `${altitude}`, `${zenith}`], {
    cwd: ROOT,
    encoding: 'utf8',
  });
  expect(done.stderr).toBe('');
}
