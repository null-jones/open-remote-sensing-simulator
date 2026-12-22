import { afterEach, describe, expect, it, vi } from 'vitest';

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

function follow(source: Parameters<typeof server>[0], retry = 5) {
  const made = server(source);
  const told: Picture<number>[] = [];
  const follower = new Follower<number>(made.source, {}, (p) => told.push(p), retry);
  return { ...made, told, follower };
}

afterEach(() => void vi.useRealTimers());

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

  it('asks again after a failure, and not after it was stopped', async () => {
    vi.useFakeTimers();
    let fail = true;
    const told: Picture<number>[] = [];
    const follower = new Follower<number>(
      {
        status: async () => {
          if (fail) throw new Error('down');
          return status('live', 1);
        },
        image: async () => 1,
      },
      {},
      (p) => told.push(p),
      1000,
    );
    follower.poke();
    await vi.advanceTimersByTimeAsync(10);
    expect(told).toEqual([]);
    fail = false;
    await vi.advanceTimersByTimeAsync(1000);
    expect(told).toHaveLength(1);
    fail = true;
    follower.poke();
    await vi.advanceTimersByTimeAsync(10);
    follower.stop();
    fail = false;
    await vi.advanceTimersByTimeAsync(5000);
    expect(told).toHaveLength(1);
  });
});
