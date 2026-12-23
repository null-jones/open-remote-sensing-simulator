import { execFileSync } from 'node:child_process';
import { realpathSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

import type { Plugin } from 'vite';

const studio = dirname(fileURLToPath(import.meta.url));

/** The package folder a module lies in, or the bundler for the code it adds itself. */
function folderOf(id: string): string | undefined {
  if (id.startsWith('\0vite/')) return realpathSync(join(studio, 'node_modules/vite'));
  if (id.startsWith('\0rolldown/')) {
    const vite = createRequire(join(realpathSync(join(studio, 'node_modules/vite')), 'x.js'));
    return dirname(vite.resolve('rolldown/package.json'));
  }
  const found = /^(.*node_modules\/(?:@[^/]+\/)?[^/]+)\//.exec(id.replace('\0', ''));
  return found?.[1];
}

/**
 * Lists the packages whose code is really in the build, and writes their licence notices beside
 * it (scripts/notices.py, which fails the build for a package that may not be passed on).
 */
export function notices(): Plugin {
  const folders = new Set<string>();
  let out = '';
  return {
    name: 'orss-notices',
    apply: 'build',
    configResolved(config) {
      out = join(config.root, config.build.outDir);
    },
    generateBundle(_options, bundle) {
      for (const chunk of Object.values(bundle)) {
        if (chunk.type !== 'chunk') continue;
        for (const id of chunk.moduleIds) {
          const folder = folderOf(id);
          if (folder) folders.add(relative(studio, folder));
        }
      }
    },
    closeBundle() {
      writeFileSync(
        join(out, 'bundle-packages.json'),
        JSON.stringify([...folders].sort(), null, 1),
      );
      const python = process.platform === 'win32' ? 'python' : 'python3';
      execFileSync(python, [join(studio, '../scripts/notices.py'), 'studio'], { stdio: 'inherit' });
    },
  };
}
