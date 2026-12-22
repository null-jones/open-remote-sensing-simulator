import os from 'node:os';
import path from 'node:path';

import { defineConfig, devices } from '@playwright/test';

// The servers the tests start inherit this: tests never read or fill the user's cache of
// atmosphere tables.
process.env['ORSS_TABLE_CACHE'] = 'off';
// The material packs are not the atmosphere tables: keep them, or every server builds them
// again (most of a minute of CPU) while a test waits.
process.env['ORSS_PACK_CACHE'] ??= path.join(os.tmpdir(), 'orss-e2e-packs');

// Each worker starts its own real `orss serve` (e2e/server.ts); nothing is mocked.
export default defineConfig({
  testDir: 'e2e',
  globalSetup: './e2e/warm.ts',
  outputDir: 'test-results',
  workers: 2,
  timeout: 120_000,
  expect: { timeout: 30_000 },
  forbidOnly: !!process.env['CI'],
  reporter: [['list']],
  use: {
    ...devices['Desktop Chrome'],
    // The installed Google Chrome, so nothing is downloaded. ORSS_CHROMIUM=bundled uses
    // Playwright's own browser (after `pnpm exec playwright install chromium`).
    channel: process.env['ORSS_CHROMIUM'] === 'bundled' ? undefined : 'chrome',
    viewport: { width: 1440, height: 900 },
    colorScheme: 'dark',
    acceptDownloads: true,
    trace: 'retain-on-failure',
  },
});
