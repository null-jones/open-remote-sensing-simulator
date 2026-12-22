import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { parseRoute } from '../lib/router';
import { defaultSource } from '../lib/sources';
import { stageHref, stageOf } from './stages';
import { stateOfWork } from './work';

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
    });
  });

  it('names what runs, and fails only while nothing newer runs or ends well', () => {
    const running = job('2', 'running');
    expect(stateOfWork([running, job('1', 'failed')], [], []).running).toBe(running);
    expect(stateOfWork([running, job('1', 'failed')], [], []).failed).toBe(false);
    expect(stateOfWork([job('2', 'failed'), job('1', 'succeeded')], [], []).failed).toBe(true);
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
