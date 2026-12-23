/** What Set up shows and does, as small functions: one test for each fault a review planted. */
import { describe, expect, it, vi } from 'vitest';

import { api, ApiFailure, Unreachable } from '../api/client';
import type { Report } from '../checks/report';
import { onlyTooSmall } from '../scene3d/geometry';
import { strip } from './Bands';
import { readClock } from './clock';
import { restore, saved, saveFailure, track } from './documents';
import { heightOf } from './Light';
import { coarse } from './pixels';
import { qualityLabel, simulateState } from './quality';

const report = (over: object = {}) =>
  ({
    materials_problem: null,
    problems: [],
    qualities: { preview: { can_run: true }, full: { can_run: true } },
    ...over,
  }) as unknown as Report;

it('gives the sun’s height above the horizon, not its zenith', () => {
  expect(heightOf(33.2)).toBe(57);
  expect(heightOf(103)).toBe(-13);
});

it('puts a band where its wavelength is', () => {
  const { marks, x } = strip([{ id: 'b04', center_nm: 664.6, fwhm_nm: 31 }]);
  // 400 to 2500 nm over 1000: 649.1 nm lies at (649.1 - 400) / 2100.
  expect(marks[0]!.x).toBeCloseTo(118.62, 1);
  expect(marks[0]!.width).toBeCloseTo(14.76, 1);
  expect(x(1000)).toBeCloseTo(285.71, 1);
});

it('says the typical time on the switch', () => {
  const time = { low_s: 10, typical_s: 60, high_s: 300 };
  expect(qualityLabel('Full', time)).toBe('Full · 60 s');
});

describe('whether Simulate is on', () => {
  const state = (r: Report | undefined, error = false, blocked = false) =>
    simulateState(r, 'quick', error, blocked);

  it('is off while the documents have errors, and says so', () => {
    expect(state(report(), true)).toEqual({ off: true, why: 'The documents have errors.' });
  });

  it('is off at night, and says so (B3)', () => {
    const night = report({ problems: [{ code: 'sun_below_horizon' }] });
    expect(state(night)).toEqual({ off: true, why: 'The sun is down at this time' });
    expect(state(report({ problems: [{ code: 'out_of_view' }] })).off).toBe(false);
  });

  it('is off without materials, without a check, at a refused quality and over a draft', () => {
    expect(state(report({ materials_problem: { code: 'x' } })).off).toBe(true);
    expect(state(undefined).off).toBe(true);
    const large = report({ qualities: { preview: { can_run: false }, full: { can_run: true } } });
    expect(state(large).off).toBe(true);
    expect(state(report(), false, true).off).toBe(true);
    expect(state(report()).off).toBe(false);
  });
});

describe('a save that does not arrive', () => {
  const failure = (status: number, code: string) =>
    new ApiFailure(status, { code, message: 'why' } as never);

  it('says something for every kind of failure', () => {
    expect(saveFailure(failure(500, 'internal_error'))).toBe('Not saved: why');
    expect(saveFailure(failure(409, 'revision_conflict'))).toBe('Changed elsewhere: reloaded');
    expect(saveFailure(failure(409, 'document_edited'))).toBe('Edited on disk: not saved');
    expect(saveFailure(new Unreachable())).toBe('Save not confirmed: check the value');
  });

  it('is waited for before a simulation, and said to have failed (B1)', async () => {
    let arrive: (ok: boolean) => void = () => {};
    track('p', new Promise<boolean>((resolve) => (arrive = resolve)));
    let answer: boolean | undefined;
    const asked = saved('p').then((all) => (answer = all));
    await Promise.resolve();
    expect(answer).toBeUndefined();
    arrive(false);
    await asked;
    expect(answer).toBe(false);
    expect(await saved('p')).toBe(true);
  });

  it('is taken back only against the revision it made, never over a later change', async () => {
    const post = vi.spyOn(api, 'POST').mockResolvedValue({
      data: {},
      response: new Response(),
    } as never);
    await restore({ slug: 'p', kind: 'run', name: 'r' }, 'before', 'after');
    expect(post.mock.calls[0]![1]).toMatchObject({
      body: { revision: 'before', base_revision: 'after' },
    });
    post.mockRestore();
  });
});

it('takes a typed time or date, and refuses a year of two digits', () => {
  expect(readClock('9:05', 'time')).toBe('09:05');
  expect(readClock('1430', 'time')).toBe('14:30');
  expect(readClock('24:00', 'time')).toBeUndefined();
  expect(readClock('2024-06-21', 'date')).toBe('2024-06-21');
  expect(readClock('0024-06-21', 'date')).toBeUndefined();
});

it('keeps the colours of the scene on a sensor’s card', () => {
  const width = 4;
  const data = new Uint8ClampedArray(width * 2 * 4);
  for (let at = 0; at < data.length; at += 4) data.set([200, 40, 10, 255], at);
  const small = coarse({ width, height: 2, data } as ImageData, 40, 20);
  expect([...small.data.slice(0, 4)]).toEqual([200, 40, 10, 255]);
});

it('counts an object only too small for the pixels as no fault', () => {
  expect(onlyTooSmall(['is smaller than a pixel'])).toBe(true);
  expect(onlyTooSmall(['is smaller than a pixel', 'floats'])).toBe(false);
  expect(onlyTooSmall([])).toBe(false);
});
