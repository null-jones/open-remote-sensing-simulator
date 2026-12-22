import { spawnSync } from 'node:child_process';
import path from 'node:path';

/** Builds the material pack once before any test waits for it (only with a release set). */
export default function warm() {
  if (!process.env['ORSS_OPENSPECLIB_DIR'] || process.env['ORSS_MATERIAL_PACK']) return;
  const root = path.resolve(import.meta.dirname, '../..');
  const done = spawnSync(
    path.join(root, '.venv/bin/python'),
    ['-m', 'orss.services.material_library'],
    { stdio: 'inherit' },
  );
  if (done.status !== 0) throw new Error('the material pack could not be built');
}
