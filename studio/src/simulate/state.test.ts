import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import {
  chooseJob,
  factsOf,
  failureText,
  phaseOf,
  queueText,
  shorten,
  timeLeft,
  timeRange,
} from './state';

type Job = Schema<'JobStatus'>;

const job = (id: string, state: Job['state'], submitted: number, finished?: number) =>
  ({
    job_id: id,
    state,
    submitted_utc: new Date(submitted * 1000).toISOString(),
    finished_utc: finished === undefined ? null : new Date(finished * 1000).toISOString(),
    cancel_requested: false,
  }) as Job;

const live = (over: Partial<Schema<'LiveState'>> = {}) =>
  ({
    image_width: 100,
    image_height: 50,
    samples_per_pixel: 64,
    samples_done: 0,
    samples_total: 100 * 50 * 64,
    noise: null,
    seconds_left: null,
    ...over,
  }) as Schema<'LiveState'>;

describe('phaseOf', () => {
  it('names each state of a job', () => {
    expect(phaseOf(job('a', 'queued', 0))).toBe('queued');
    expect(phaseOf(job('a', 'starting', 0))).toBe('starting');
    expect(phaseOf(job('a', 'running', 0))).toBe('running');
    expect(phaseOf(job('a', 'succeeded', 0))).toBe('done');
    expect(phaseOf(job('a', 'cancelled', 0))).toBe('stopped');
    expect(phaseOf(job('a', 'failed', 0))).toBe('failed');
  });

  it('says stopping as soon as Stop was used, but not once the job has ended', () => {
    expect(phaseOf(job('a', 'running', 0), true)).toBe('stopping');
    expect(phaseOf({ ...job('a', 'queued', 0), cancel_requested: true })).toBe('stopping');
    // The job finished before the stop arrived: it did finish.
    expect(phaseOf(job('a', 'succeeded', 0), true)).toBe('done');
  });
});

describe('chooseJob', () => {
  it('takes the one in the address', () => {
    expect(chooseJob([job('b', 'running', 2)], 'a', 'b')).toBe('a');
  });

  it('starts with the one being simulated, else the oldest queued, else the newest', () => {
    const queued = [job('c', 'queued', 3), job('b', 'queued', 2)];
    expect(chooseJob([...queued, job('a', 'running', 1)])).toBe('a');
    expect(chooseJob([...queued, job('a', 'succeeded', 1, 2)])).toBe('b');
    expect(chooseJob([job('z', 'failed', 5, 6), job('a', 'succeeded', 1, 2)])).toBe('z');
    expect(chooseJob([])).toBeUndefined();
  });

  it('keeps showing a run while it works and after it ends', () => {
    const jobs = [job('b', 'queued', 2), job('a', 'running', 1)];
    expect(chooseJob(jobs, undefined, 'a')).toBe('a');
    // b was submitted before a ended: the finished picture stays.
    const ended = [job('b', 'running', 2), job('a', 'succeeded', 1, 10)];
    expect(chooseJob(ended, undefined, 'a')).toBe('a');
  });

  it('moves on to a run submitted after the shown one ended, as in a second tab', () => {
    const jobs = [job('b', 'running', 20), job('a', 'succeeded', 1, 10)];
    expect(chooseJob(jobs, undefined, 'a')).toBe('b');
  });

  it('moves on to the run at work, not merely the newest of those submitted since', () => {
    const jobs = [job('c', 'queued', 22), job('b', 'running', 20), job('a', 'succeeded', 1, 10)];
    expect(chooseJob(jobs, undefined, 'a')).toBe('b');
  });

  it('chooses again when the shown run is gone', () => {
    expect(chooseJob([job('b', 'succeeded', 2, 3)], undefined, 'a')).toBe('b');
  });
});

describe('the facts', () => {
  it('shows no estimate where the service gives none', () => {
    expect(timeLeft(null)).toBeUndefined();
    expect(timeLeft(undefined)).toBeUndefined();
    expect(timeLeft(Number.NaN)).toBeUndefined();
    expect(timeLeft(-1)).toBeUndefined();
    expect(factsOf(live())).toEqual({ left: undefined, paths: undefined, noise: undefined });
    expect(factsOf(null)).toEqual({});
  });

  it('rounds the time left', () => {
    expect(timeLeft(0.2)).toEqual({ value: '1', unit: 's' });
    expect(timeLeft(89)).toEqual({ value: '89', unit: 's' });
    expect(timeLeft(150)).toEqual({ value: '3', unit: 'min' });
    expect(timeLeft(4200)).toEqual({ value: '1 h 10', unit: 'min' });
  });

  it('counts light paths as the mean over the whole picture', () => {
    // 5000 pixels; 1250 of them finished with 64 paths.
    expect(factsOf(live({ samples_done: 1250 * 64 })).paths).toEqual({ done: 16, total: 64 });
  });

  it('gives the noise in percent with its wavelength', () => {
    const noise = { wavelength_nm: 550, relative_standard_error: 0.036 };
    const got = factsOf(live({ noise })).noise!;
    expect(got.percent).toBeCloseTo(3.6, 10);
    expect(got.wavelength_nm).toBe(550);
  });
});

describe('what a failure says', () => {
  const error = (over: object) => ({ code: 'operation_failed', message: 'x', ...over }) as never;

  it('keeps the first sentence and ends it', () => {
    expect(failureText(error({ message: 'At 0.5 nm. Two.' })).what).toBe('At 0.5 nm.');
    expect(failureText(error({ message: 'no table' })).what).toBe('No table.');
    expect(failureText(error({ message: 'RuntimeError: no table' })).what).toBe('No table.');
    expect(shorten('word '.repeat(100), 20)).toBe('word word word word…');
  });

  const inputs = [{ kind: 'scene', name: 'yard' }] as Job['inputs'];
  const issue = (path: string, code: string, message = 'there is no file x.obj') =>
    error({
      message: 'SpecValidationError: 1 problem found:\n  - ...',
      field_errors: [{ path, code, message }],
    });

  it('opens the document where something it names is missing', () => {
    for (const code of ['reference_not_found', 'unknown_reference']) {
      const found = failureText(issue('scene:/materials', code), inputs);
      expect(found.what).toBe('There is no file x.obj.');
      expect(found.mend).toEqual(inputs[0]);
      expect(found.todo).toBe('Mend it in the scene file.');
    }
  });

  it('sends anything else to Set up, and a missing thing with no such document too', () => {
    expect(failureText(issue('scene:/x', 'out_of_range'), inputs).mend).toBeUndefined();
    expect(failureText(issue('run:/x', 'reference_not_found'), inputs).mend).toBeUndefined();
    expect(failureText(issue('run:/x', 'out_of_range'), inputs).todo).toContain('Set up');
    for (const code of ['missing_spectra', 'missing_dependency']) {
      const lacking = failureText(issue('scene:/materials', code), inputs);
      expect([lacking.mend, lacking.todo]).toEqual([undefined, 'Then try again from Set up.']);
    }
    // Field errors without a code are of the job's parameters, not of a document.
    const parameters = error({ message: 'bad.', field_errors: [{ path: 'steps', message: 'no' }] });
    expect(failureText(parameters, inputs).what).toBe('Bad.');
  });

  it('says what to do', () => {
    expect(failureText(error({ exception_type: 'RunResourceError' })).todo).toBe(
      'Choose a smaller picture in Set up.',
    );
    expect(failureText(error({ code: 'worker_crashed', message: 'exit -9' })).what).toBe(
      'The simulation process stopped unexpectedly.',
    );
    expect(failureText(null).todo).toBe('Try again from Set up.');
  });
});

describe('timeRange', () => {
  it('gives the range in the unit of its upper end', () => {
    expect(timeRange(15.2, 75)).toBe('15 to 75 s');
    expect(timeRange(110, 560)).toBe('2 to 9 min');
    expect(timeRange(4000, 17000)).toBe('1.1 to 4.7 h');
    expect(timeRange(0.2, 0.4)).toBe('about 1 s');
  });
});

describe('a full disk', () => {
  it('says so, and does not send a person to change the documents', () => {
    const error = { code: 'disk_full', message: 'OSError: [Errno 28] No space', field_errors: [] };
    expect(failureText(error as never)).toEqual({
      what: 'The disk is full.',
      todo: 'Free some space, then try again from Set up.',
    });
  });
});

describe('queueText', () => {
  it('says the place, if it is known', () => {
    expect(queueText(1)).toBe('next in line');
    expect(queueText(3)).toBe('number 3 in line');
    expect(queueText(null)).toBe('');
  });
});
