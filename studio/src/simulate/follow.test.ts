import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { Follower, type Picture } from './follow';

type Status = Schema<'PreviewStatus'>;

const status = (picture: Status['picture'], version?: number) =>
  ({ picture, live: version === undefined ? null : { version } }) as Status;

/** A server whose answers are queued; counts what was asked. */
function server(answers: Status[]) {
  const asked = { status: 0, image: 0 };
  let images = 0;
  return {
    asked,
    source: {
      status: async () => {
        asked.status += 1;
        return answers.length > 1 ? answers.shift()! : answers[0]!;
      },
      image: async () => {
        asked.image += 1;
        return (images += 1);
      },
    },
  };
}

const settle = () => new Promise((r) => setTimeout(r, 0));

function follow(source: Parameters<typeof server>[0]) {
  const made = server(source);
  const told: Picture<number>[] = [];
  const follower = new Follower<number>(made.source, {}, (p) => told.push(p));
  return { ...made, told, follower };
}

describe('Follower', () => {
  it('fetches the picture only when the version changes', async () => {
    const run = follow([status('live', 1), status('live', 1), status('live', 2)]);
    for (let i = 0; i < 3; i += 1) {
      run.follower.poke();
      await settle();
    }
    expect(run.asked).toEqual({ status: 3, image: 2 });
    expect(run.told.map((p) => [p.key, p.image])).toEqual([
      ['1', 1],
      ['1', 1],
      ['2', 2],
    ]);
  });

  it('keeps the last picture when the server has none any more', async () => {
    const run = follow([status('live', 4), status('none')]);
    run.follower.poke();
    await settle();
    run.follower.poke();
    await settle();
    expect(run.told.at(-1)).toMatchObject({ image: 1, key: '4' });
    expect(run.told.at(-1)!.status!.picture).toBe('none');
  });

  it('takes the finished picture once', async () => {
    const run = follow([status('live', 4), status('final')]);
    for (let i = 0; i < 3; i += 1) {
      run.follower.poke();
      await settle();
    }
    expect(run.asked.image).toBe(2);
    expect(run.told.at(-1)).toMatchObject({ key: 'final', image: 2 });
  });

  it('asks once more for any number of changes that arrive during a request', async () => {
    const run = follow([status('live', 1)]);
    run.follower.poke();
    run.follower.poke();
    run.follower.poke();
    await settle();
    expect(run.asked).toEqual({ status: 2, image: 1 });
  });

  it('asks again at the next beat after a failure, not otherwise, and not once stopped', async () => {
    let fail = true;
    let asked = 0;
    const told: Picture<number>[] = [];
    const follower = new Follower<number>(
      {
        status: async () => {
          asked += 1;
          if (fail) throw new Error('down');
          return status('live', 1);
        },
        image: async () => 1,
      },
      {},
      (p) => told.push(p),
    );
    follower.poke();
    await settle();
    expect(told).toEqual([{ broken: true }]);
    fail = false;
    await settle();
    expect(asked).toBe(1); // nothing of its own asks again
    follower.beat();
    await settle();
    expect(told).toHaveLength(2);
    expect(told.at(-1)).toMatchObject({ image: 1 });
    expect(told.at(-1)!.broken).toBeFalsy();
    follower.beat(); // nothing had failed: a beat asks nothing
    await settle();
    expect(asked).toBe(2);
    fail = true;
    follower.poke();
    await settle();
    follower.stop();
    fail = false;
    follower.beat();
    await settle();
    expect(told).toHaveLength(3); // the failure, and nothing after it was stopped
  });

  it('tells nothing once stopped, whatever was on its way', async () => {
    let answer: (value: Status) => void = () => {};
    let deliver: (value: number) => void = () => {};
    for (const stopAt of ['status', 'image'] as const) {
      const told: Picture<number>[] = [];
      const follower = new Follower<number>(
        {
          status: () => new Promise((resolve) => (answer = resolve)),
          image: () => new Promise((resolve) => (deliver = resolve)),
        },
        {},
        (p) => told.push(p),
      );
      follower.poke();
      await settle();
      if (stopAt === 'status') follower.stop();
      answer(status('live', 1));
      await settle();
      follower.stop();
      deliver(7);
      await settle();
      expect(told, stopAt).toEqual([]);
    }
  });

  it('takes a picture away that a running job no longer has, and takes a new one', async () => {
    const gone = { ...status('none'), job_state: 'running' } as Status;
    const quick = { picture: 'live', live: { version: 2, quick: true } } as Status;
    const run = follow([quick, gone, status('live', 3)]);
    run.follower.poke();
    await settle();
    run.follower.poke();
    await settle();
    expect(run.told.at(-1)).toMatchObject({ lost: true, quick: true });
    expect(run.told.at(-1)!.image).toBeUndefined();
    run.follower.poke();
    await settle();
    expect(run.told.at(-1)).toMatchObject({ image: 2, key: '3', quick: true });
    expect(run.told.at(-1)!.lost).toBeUndefined();
  });

  it('keeps the picture of a job that has ended', async () => {
    const ended = { ...status('none'), job_state: 'cancelled' } as Status;
    const run = follow([status('live', 1), ended]);
    for (let i = 0; i < 2; i += 1) {
      run.follower.poke();
      await settle();
    }
    expect(run.told.at(-1)).toMatchObject({ image: 1, key: '1' });
  });
});
