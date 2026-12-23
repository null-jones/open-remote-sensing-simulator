// WP-2.14b: Quit and About on the real `orss studio`.
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { chromium, type Page } from '@playwright/test';

import { expect, NO_DATA, shot, test, homeEnv } from './server';

const BIN = path.resolve(import.meta.dirname, '../../.venv/bin');
const ORSS = path.join(BIN, 'orss');
const CHANNEL = process.env['ORSS_CHROMIUM'] === 'bundled' ? undefined : 'chrome';

/** `orss studio` in a home directory of its own, so that no other ORSS is found. */
class Studio {
  readonly home = mkdtempSync(path.join(tmpdir(), 'orss-studio-e2e-'));
  private children: ChildProcess[] = [];
  private exited: Promise<number | null> = Promise.resolve(null);

  private environment(extra: Record<string, string> = {}) {
    const env = Object.fromEntries(
      Object.entries(process.env).filter(([name]) => !/^(XDG_|ORSS_WORKSPACE$)/.test(name)),
    );
    return { ...env, ...NO_DATA, ...homeEnv(this.home), ...extra };
  }

  private run(options: string[], env: Record<string, string>) {
    const child = spawn(ORSS, ['studio', '--port', '0', '--test-operations', ...options], {
      env: this.environment(env),
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    this.children.push(child);
    this.exited = new Promise((resolve) => child.once('exit', resolve));
    return child;
  }

  /** Start it, or find the running one, and give the address it prints. */
  async start() {
    const child = this.run(['--no-browser'], {});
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

  /** Start it with `BROWSER` set and give what that program was started with. */
  async startWithBrowser() {
    const given = path.join(this.home, 'given');
    const browser = path.join(this.home, 'browser.py');
    writeFileSync(
      browser,
      `import sys\nopen(${JSON.stringify(given)}, 'w').write('\\n'.join(sys.argv[1:]))\n`,
    );
    const child = this.run([], { BROWSER: `${BIN}/python ${browser} %s` });
    child.stderr!.resume();
    await expect.poll(() => existsSync(given), { timeout: 60_000 }).toBe(true);
    return readFileSync(given, 'utf8');
  }

  /** The files this run left for browsers. */
  forwardingPages() {
    return readdirSync(this.home, { recursive: true, encoding: 'utf8' }).filter((name) =>
      /\.open-.*\.html$/.test(name),
    );
  }

  /** The exit code of the server started last. */
  ended() {
    return this.exited;
  }

  async dispose() {
    for (const child of this.children) if (child.exitCode === null) child.kill('SIGKILL');
    rmSync(this.home, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
}

let studio: Studio;
test.beforeEach(() => {
  studio = new Studio();
});
test.afterEach(() => studio.dispose());

/** The Chrome the tests use (as in playwright.config.ts), to start it as a user would. */
function chromeProgram() {
  if (!CHANNEL) return chromium.executablePath();
  const found = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/opt/google/chrome/chrome',
  ].find((program) => existsSync(program));
  if (!found) throw new Error('Google Chrome is not where it is installed by default');
  return found;
}

const about = async (page: Page) => {
  await page.getByRole('button', { name: 'About ORSS' }).click();
  return page.getByRole('dialog', { name: 'ORSS Studio' });
};
const quitPage = (page: Page) => page.getByRole('heading', { name: 'ORSS has quit.' });

test('a browser started with the file it is handed gets in, and keeps no ticket', async () => {
  const given = await studio.startWithBrowser();
  expect(given).toMatch(/^file:\S+\.html$/);
  expect(given).not.toContain('token');
  expect(studio.forwardingPages()).toHaveLength(1);

  // Chrome started with that argument, as the operating system would start it: Playwright's
  // own launch does not take an address, so it is attached to afterwards.
  const profile = path.join(studio.home, 'chrome');
  const chrome = spawn(
    chromeProgram(),
    [
      '--headless=new',
      '--no-first-run',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      given,
    ],
    { stdio: 'ignore' },
  );
  const portFile = path.join(profile, 'DevToolsActivePort');
  await expect.poll(() => existsSync(portFile), { timeout: 30_000 }).toBe(true);
  const port = readFileSync(portFile, 'utf8').split('\n')[0];
  const browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
  const context = browser.contexts()[0]!;
  try {
    const signedIn = () =>
      context.pages().find((p) => /^http:\/\/127\.0\.0\.1:\d+\/$/.test(p.url()));
    await expect
      .poll(() => signedIn()?.url() ?? context.pages().map((p) => p.url()))
      .toContain('http://127.0.0.1');
    const page = signedIn()!;
    await expect(page.getByRole('button', { name: 'About ORSS' })).toBeVisible();
    await expect(page.getByText('No projects yet')).toBeVisible();
    const devtools = await context.newCDPSession(page);
    const { entries } = await devtools.send('Page.getNavigationHistory');
    expect(entries.map((entry) => entry.url).filter((url) => url.includes('token'))).toEqual([]);
    const cookies = await context.cookies();
    expect(cookies.map((cookie) => cookie.sameSite)).toEqual(['Strict']);
    // The used ticket's page is gone.
    await expect.poll(() => studio.forwardingPages()).toEqual([]);
    await shot(page, 'studio-from-file');
  } finally {
    await browser.close();
    // It goes on writing its profile until it has ended.
    const ended = new Promise((resolve) => chrome.once('exit', resolve));
    chrome.kill();
    if (chrome.exitCode === null && chrome.signalCode === null) await ended;
  }
});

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
