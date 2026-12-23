import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { parseRoute } from '../lib/router';
import { defaultSource } from '../lib/sources';
import { stageHref, stageOf } from './stages';
import {
  changedSince,
  endedSince,
  hashAt,
  HISTORY_PAGES,
  news,
  railStates,
  runHref,
  shownJob,
  stateOfWork,
} from './work';

type Job = Schema<'JobStatus'>;

const job = (id: string, state: Job['state'], more: Partial<Job> = {}) =>
  ({
    job_id: id,
    state,
    output_path: `outputs/${id}`,
    inputs: [{ kind: 'run', name: 'r', revision_id: 'a1' }],
    progress: { fraction: 0.4, stage: 'x' },
    ...more,
  }) as unknown as Job;
const product = (id: string, problem: string | null = null) =>
  ({ product_id: id, path: `outputs/${id}/cube.zarr`, problem }) as Schema<'ProductSummary'>;
const document = (revision: string, content = `c-${revision}`) =>
  ({
    kind: 'run',
    name: 'r',
    current: { revision_id: revision, content_hash: content },
  }) as unknown as Schema<'DocumentSummary'>;

describe('the state of the work', () => {
  it('says nothing about a project with nothing in it', () => {
    expect(stateOfWork([], [], [])).toEqual({
      hasRun: false,
      running: undefined,
      failed: false,
      hasImage: false,
      moved: [],
      lost: false,
    });
  });

  it('names what runs, and fails only while nothing newer runs or ends well', () => {
    const running = job('2', 'running');
    expect(stateOfWork([running, job('1', 'failed')], [], []).running).toBe(running);
    expect(stateOfWork([running, job('1', 'failed')], [], []).failed).toBe(false);
    expect(stateOfWork([job('2', 'failed'), job('1', 'succeeded')], [], []).failed).toBe(true);
    expect(stateOfWork([job('2', 'succeeded'), job('1', 'failed')], [], []).failed).toBe(false);
    expect(stateOfWork([job('2', 'queued')], [], []).running?.job_id).toBe('2');
  });

  it('has an image only if one can be read', () => {
    expect(stateOfWork([], [product('1', 'broken')], []).hasImage).toBe(false);
    expect(stateOfWork([], [product('1')], []).hasImage).toBe(true);
  });

  it('takes the revisions of the newest picture, not of a newer run without one', () => {
    const jobs = [
      job('3', 'failed', { inputs: [{ kind: 'run', name: 'r', revision_id: 'a3' }] }),
      job('2', 'succeeded', { inputs: [{ kind: 'run', name: 'r', revision_id: 'a2' }] }),
      job('1', 'succeeded'),
    ];
    const products = [product('2'), product('1')];
    expect(stateOfWork(jobs, products, [document('a2')]).moved).toEqual([]);
    expect(stateOfWork(jobs, products, [document('a3')]).moved).toEqual([
      { pin: jobs[1]!.inputs[0], now: 'c-a3' },
    ]);
  });

  it('counts a removed document as moved, and nothing while documents are unknown', () => {
    const jobs = [job('1', 'succeeded')];
    expect(stateOfWork(jobs, [product('1')], []).moved).toEqual([
      { pin: jobs[0]!.inputs[0], now: undefined },
    ]);
    expect(stateOfWork(jobs, [product('1')], undefined).moved).toEqual([]);
  });
});

describe('addresses', () => {
  it.each([
    ['/p/a', 'documents'],
    ['/p/a/documents/run/r', 'documents'],
    ['/p/a/runs/job-1', 'simulate'],
    ['/p/a/images/x', 'look'],
    ['/p/a/view3d/scene/s', 'setup'],
    ['/', undefined],
    ['/p/a/nothing', undefined],
  ])('opens %s in its stage', (address, stage) => {
    expect(stageOf(parseRoute(address))).toBe(stage);
  });

  it('gives each stage the address that leads back to it', () => {
    for (const stage of ['setup', 'simulate', 'look', 'documents'] as const)
      expect(stageOf(parseRoute(stageHref('a b', stage)))).toBe(stage);
  });

  it('shows the first run on Set up, else the first scene', () => {
    const scene = { kind: 'scene', name: 's' };
    const run = { kind: 'run', name: 'r' };
    expect(defaultSource([scene, run])).toBe(run);
    expect(defaultSource([{ kind: 'sensor', name: 'x' }, scene])).toBe(scene);
    expect(defaultSource([])).toBeUndefined();
  });
});

describe('the job the rail speaks of', () => {
  it('runs rather than starts or waits, and is the oldest of those', () => {
    const jobs = [
      job('4', 'queued'),
      job('3', 'running'),
      job('2', 'running'),
      job('1', 'starting'),
    ];
    expect(shownJob(jobs)?.job_id).toBe('2');
    expect(shownJob([job('2', 'queued'), job('1', 'starting')])?.job_id).toBe('1');
    expect(shownJob([job('3', 'queued'), job('2', 'queued'), job('1', 'succeeded')])?.job_id).toBe(
      '2',
    );
    expect(shownJob([job('1', 'failed')])).toBeUndefined();
  });
});

const history = (ids: string[], next_cursor: string | null) =>
  ({
    revisions: ids.map((id) => ({ revision_id: id, content_hash: `c-${id}` })),
    next_cursor,
  }) as unknown as Schema<'HistoryResult'>;

describe('what a pinned revision said', () => {
  it('is found on an older page', async () => {
    const asked: (string | undefined)[] = [];
    const found = await hashAt('a1', async (cursor) => {
      asked.push(cursor);
      return cursor ? history(['a1'], null) : history(['a3', 'a2'], 'more');
    });
    expect(found).toBe('c-a1');
    expect(asked).toEqual([undefined, 'more']);
  });

  it('is unknown past the last page, and past the bound', async () => {
    expect(await hashAt('a1', async () => history(['a2'], null))).toBeNull();
    let pages = 0;
    expect(await hashAt('a1', async () => (pages++, history(['a2'], 'more')))).toBeNull();
    expect(pages).toBe(HISTORY_PAGES);
  });
});

describe('whether the documents have changed', () => {
  const pin = { kind: 'run', name: 'r', revision_id: 'a1' } as const;
  const moved = [{ pin, now: 'new' }];

  it('compares what was said, and counts a removed document', () => {
    expect(changedSince({ moved: [], lost: false }, [])).toBe(false);
    expect(changedSince({ moved, lost: false }, ['new'])).toBe(false);
    expect(changedSince({ moved, lost: false }, ['old'])).toBe(true);
    expect(changedSince({ moved: [{ pin, now: undefined }], lost: false }, [undefined])).toBe(true);
  });

  it('says neither when it does not know', () => {
    expect(changedSince({ moved, lost: false }, [undefined])).toBeUndefined();
    expect(changedSince({ moved, lost: false }, [null])).toBeUndefined();
    expect(changedSince({ moved: [], lost: true }, [])).toBeUndefined();
  });

  it('does not know when the picture is older than the jobs listed', () => {
    const jobs = [job('9', 'succeeded')];
    const only = [product('1')];
    expect(stateOfWork(jobs, only, [], true).lost).toBe(true);
    expect(stateOfWork(jobs, only, [], false).lost).toBe(false);
    expect(stateOfWork(jobs, [product('9')], [], true).lost).toBe(false);
    expect(stateOfWork(jobs, [], [], true).lost).toBe(false);
  });
});

describe('what the rail says', () => {
  const idle = { ...stateOfWork([], [], []), hasRun: true, changed: false };

  it('names a waiting and a starting run in words', () => {
    const waiting = job('1', 'queued', {
      queue_position: 1,
      progress: { fraction: 0, stage: '' },
    } as Partial<Job>);
    expect(railStates({ ...idle, running: waiting }).simulate).toMatchObject({
      mark: 'queued',
      says: 'waiting in the queue',
    });
    const starting = job('1', 'starting', { progress: { fraction: 0, stage: '' } } as Partial<Job>);
    expect(railStates({ ...idle, running: starting }).simulate.says).toBe('starting');
  });

  it('reads out done for a stage that is, and only then', () => {
    expect(railStates({ ...idle, hasImage: true }).simulate.says).toBe('done');
    expect(railStates(idle).simulate.says).toBeUndefined();
    expect(railStates(idle).setup.says).toBe('done');
    expect(railStates({ ...idle, changed: undefined }).setup).toEqual({
      mark: undefined,
      says: undefined,
    });
  });
});

describe('the end of a run', () => {
  const at = (id: string, state: Job['state']) =>
    job(id, state, { submitted_utc: `2026-01-0${id}T00:00:00Z`, label: `job ${id}` });

  it('is told once: for one that was under way, or that came and went', () => {
    const before = [at('2', 'running'), at('1', 'succeeded')];
    expect(endedSince(before, before)).toBeUndefined();
    const done = [at('2', 'succeeded'), at('1', 'succeeded')];
    expect(news(endedSince(before, done)!)).toBe('job 2: finished');
    expect(endedSince(done, done)).toBeUndefined();
    expect(news(endedSince(done, [at('3', 'failed'), ...done])!)).toBe('job 3: failed');
    // An older job that only now enters the listing is not news; nor is a cancelled one.
    expect(endedSince([at('2', 'succeeded')], done)).toBeUndefined();
    expect(endedSince(before, [at('2', 'cancelled')])).toBeUndefined();
  });
});

describe('an earlier run', () => {
  it('leads to its picture if it has one, else to the run', () => {
    expect(runHref('p', job('1', 'succeeded'), [product('1')])).toBe('/p/p/images/1');
    expect(runHref('p', job('2', 'succeeded'), [product('1')])).toBe('/p/p/runs/2');
    expect(runHref('p', job('1', 'failed'), [product('1')])).toBe('/p/p/runs/1');
  });
});
