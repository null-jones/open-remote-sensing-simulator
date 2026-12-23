import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { expect, test } from 'vitest';

/** A user of the Studio gets data with a button: no text tells of a command or a variable. */
const NAMED = [
  /\bORSS_[A-Z0-9]+(_[A-Z0-9]+)*\b/,
  /\bHITRAN_API_KEY\b/,
  /\borss (data|get|fetch|import|doctor)\b/,
  /environment variable/i,
  /\bin a terminal\b/i,
  /\bcommand line\b/i,
];

const sources = (folder: URL): URL[] =>
  readdirSync(folder, { withFileTypes: true }).flatMap((entry) => {
    const at = new URL(entry.name + (entry.isDirectory() ? '/' : ''), folder);
    if (entry.isDirectory()) return sources(at);
    // The generated client repeats the API's descriptions, which nobody is shown.
    return /(?<!\.test)\.tsx?$/.test(entry.name) && entry.name !== 'schema.d.ts' ? [at] : [];
  });

test('no text in the Studio names a command or a variable for data', () => {
  const files = sources(new URL('./', import.meta.url));
  expect(files.length).toBeGreaterThan(80);
  const found = files.flatMap((file) =>
    readFileSync(file, 'utf8')
      .split('\n')
      // The renderer is installed, not fetched: its notice gives the command.
      .filter(() => !file.pathname.endsWith('/RendererNotice.tsx'))
      .filter((line) => NAMED.some((pattern) => pattern.test(line)))
      .map((line) => `${fileURLToPath(file)}: ${line.trim()}`),
  );
  expect(found).toEqual([]);
});
