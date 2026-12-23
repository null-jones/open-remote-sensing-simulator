import { readdirSync, readFileSync } from 'node:fs';

import { expect, test } from 'vitest';

test('no two browser journeys make a project of the same name: they may share a server', () => {
  const folder = new URL('../e2e/', import.meta.url);
  const made = readdirSync(folder)
    .filter((file) => file.endsWith('.ts'))
    .flatMap((file) => [
      ...readFileSync(new URL(file, folder), 'utf8').matchAll(
        /\b(?:createProject|project|timed)\(request, '([^']+)'/g,
      ),
    ])
    .map((match) => match[1]);
  expect(made.length).toBeGreaterThan(50);
  expect(made.filter((name, i) => made.indexOf(name) !== i)).toEqual([]);
});
