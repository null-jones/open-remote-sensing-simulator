import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { apart, settingsLine, settingsOf, stateWord, sunText } from './runs';

type Job = Schema<'JobStatus'>;

const job = (scene: string, sensor: string, state: Job['state'] = 'succeeded') =>
  ({
    state,
    inputs: [
      { kind: 'run', name: 'main' },
      { kind: 'scene', name: scene },
      { kind: 'sensor', name: sensor },
      { kind: 'atmosphere', name: 'clear' },
    ],
  }) as Job;

const product = (extra: object) => ({ provenance: { extra } }) as never;

describe('settingsOf', () => {
  it('takes the names from the job and quality and time from the product', () => {
    const got = settingsOf(
      job('yard', 'rgb'),
      product({ preview: true, acquisition: { time_utc: '2026-05-01T09:05:00Z' } }),
    );
    expect(got).toEqual({
      quick: true,
      scene: 'yard',
      sensor: 'rgb',
      air: 'clear',
      sun: '1 May 09:05 UTC',
    });
    expect(settingsLine(got)).toEqual(['yard', 'rgb', '1 May 09:05 UTC', 'clear']);
  });

  it('takes the names the product says over the documents, so a preset has one too', () => {
    const named = product({ settings: { scene: 'Car park', air: 'Summer, clear' } });
    expect(settingsLine(settingsOf(job('yard', 'rgb'), named))).toEqual([
      'Car park',
      'rgb',
      'Summer, clear',
    ]);
  });

  it('leaves out what is not known', () => {
    expect(settingsLine(settingsOf(job('yard', 'rgb')))).toEqual(['yard', 'rgb', 'clear']);
    expect(sunText(undefined)).toBeUndefined();
    expect(sunText({ time_utc: 'no' })).toBeUndefined();
    expect(sunText({ solar_zenith_deg: 30 })).toBe('Sun 60° high');
  });
});

describe('apart', () => {
  it('says only what differs, and always that a run was quick', () => {
    const same = { scene: 'yard', air: 'clear' };
    expect(
      apart([
        { ...same, sensor: 'rgb', quick: true },
        { ...same, sensor: 'nir', quick: false },
        { ...same, quick: false },
      ]),
    ).toEqual([['Quick', 'rgb'], ['nir'], []]);
    expect(apart([{ scene: 'yard', quick: true }])).toEqual([['Quick']]);
    expect(apart([{ scene: 'yard' }, { scene: 'yard' }])).toEqual([[], []]);
  });
});

describe('stateWord', () => {
  it('stands in for a picture except where there is one', () => {
    expect(stateWord(job('a', 'b'))).toBeUndefined();
    expect(stateWord(job('a', 'b', 'cancelled'))).toBe('Stopped');
    expect(stateWord(job('a', 'b', 'failed'))).toBe('Failed');
  });
});
