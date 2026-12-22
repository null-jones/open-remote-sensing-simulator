import { defineConfig, devices } from '@playwright/test';

// Each worker starts its own real `orss serve` (e2e/server.ts); nothing is mocked.
export default defineConfig({
  testDir: 'e2e',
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
