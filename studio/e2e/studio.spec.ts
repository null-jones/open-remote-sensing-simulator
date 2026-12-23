// WP-2.14b: Quit and About on the real `orss studio`.
import { spawn, type ChildProcess } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import type { Page } from '@playwright/test';

import { expect, NO_DATA, shot, test } from './server';

const ORSS = path.resolve(import.meta.dirname, '../../.venv/bin/orss');

/** `orss studio` in a home directory of its own, so that no other ORSS is found. */
class Studio {
  readonly home = mkdtempSync(path.join(tmpdir(), 'orss-studio-e2e-'));
  private children: ChildProcess[] = [];
  private exited: Promise<number | null> = Promise.resolve(null);

  /** Start it, or find the running one, and give the address it prints. */
  async start() {
    const env = Object.fromEntries(
      Object.entries(process.env).filter(([name]) => !/^(XDG_|ORSS_WORKSPACE$)/.test(name)),
    );
    const child = spawn(ORSS, ['studio', '--no-browser', '--port', '0', '--test-operations'], {
      env: { ...env, ...NO_DATA, HOME: this.home },
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    this.children.push(child);
    this.exited = new Promise((resolve) => child.once('exit', resolve));
    let said = '';
    return new Promise<string>((resolve, reject) => {
      child.stderr!.on('data', (data: Buffer) => {
        said += String(data);
        const found = /http:\/\/127\.0\.0\.1:\d+\/\?token=\S+/.exec(said);
        if (found) resolve(found[0]);
      });
      child.once('exit', () => reject(new Error(`orss studio ended:\n${said}`)));
    });
  }

  /** The exit code of the server started last. */
  ended() {
    return this.exited;
  }

  async dispose() {
    for (const child of this.children) if (child.exitCode === null) child.kill('SIGKILL');
    rmSync(this.home, { recursive: true, force: true });
  }
}

let studio: Studio;
test.beforeEach(() => {
  studio = new Studio();
});
test.afterEach(() => studio.dispose());

const about = async (page: Page) => {
  await page.getByRole('button', { name: 'About ORSS' }).click();
  return page.getByRole('dialog', { name: 'ORSS Studio' });
};
const quitPage = (page: Page) => page.getByRole('heading', { name: 'ORSS has quit.' });

test('Quit ORSS ends the server and says so', async ({ page }) => {
  await page.goto(await studio.start());
  // The one-time ticket is gone from the address.
  await expect(page).toHaveURL(/^http:\/\/127\.0\.0\.1:\d+\/$/);
  const dialog = await about(page);
  await expect(dialog).toContainText(/Version \d+\.\d+/);
  await expect(dialog.getByRole('link', { name: 'Licences' })).toBeVisible();
  await shot(page, 'studio-about');
  await page.setViewportSize({ width: 320, height: 640 });
  await expect(dialog.getByRole('button', { name: 'Quit ORSS' })).toBeInViewport();
  await shot(page, 'studio-about-narrow');
  await page.setViewportSize({ width: 1440, height: 900 });
  await dialog.getByRole('button', { name: 'Quit ORSS' }).click();
  await expect(quitPage(page)).toBeVisible();
  expect(await studio.ended()).toBe(0);
  await expect(page.getByRole('alert')).toHaveCount(0);
  await shot(page, 'studio-quit');
});

for (const [answer, state] of [
  ['Stop it', 'cancelled'],
  ['Keep it running', 'succeeded'],
] as const) {
  test(`Quit with a job running asks once: ${answer}`, async ({ page }) => {
    // Full addresses: the base address of these tests is an `orss serve`.
    let origin = '';
    const open = async () => {
      const address = await studio.start();
      origin = new URL(address).origin;
      await page.goto(address);
    };
    const get = (url: string) => page.request.get(origin + url);
    await open();
    const post = async (url: string, data: object) => {
      const made = await page.request.post(origin + url, { data });
      expect(made.ok()).toBe(true);
      return made.json();
    };
    await post('/api/v1/projects', { slug: 'a', name: 'A' });
    const job = await post('/api/v1/projects/a/jobs', {
      operation: 'test.sleep_count',
      parameters: { steps: answer === 'Stop it' ? 2000 : 80, step_interval_s: 0.1 },
    });
    await page.goto(`${origin}/p/a/runs`);
    await (await about(page)).getByRole('button', { name: 'Quit ORSS' }).click();
    const question = page.getByRole('dialog', { name: 'Stop the running job too?' });
    await expect(question).toBeVisible();
    await expect(question.getByRole('button', { name: 'Keep it running' })).toBeFocused();
    await shot(page, `studio-quit-question-${state}`);

    // Closing the question quits nothing.
    await question.getByRole('button', { name: 'Close' }).click();
    await expect(quitPage(page)).toHaveCount(0);
    expect((await get('/api/v1/info')).ok()).toBe(true);

    await (await about(page)).getByRole('button', { name: 'Quit ORSS' }).click();
    await question.getByRole('button', { name: answer }).click();
    await expect(quitPage(page)).toBeVisible();
    expect(await studio.ended()).toBe(0);

    await open();
    await expect
      .poll(async () => (await (await get(`/api/v1/jobs/${job.job_id}`)).json()).state)
      .toBe(state);
  });
}
