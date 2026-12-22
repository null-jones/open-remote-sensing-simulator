import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiFailure } from '../api/client';
import { BUSY_MS, FOLLOW, IDLE_MS, POLL, startPolling } from './poll';

describe('the page’s one poll loop', () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const page = { hidden: false };
  let stop = () => {};
  const off: (() => void)[] = [];

  /** A query on screen; the result counts how often the server was asked. */
  async function watch(key: string[], data: unknown, meta?: { poll: string }) {
    const ask = vi.fn(async () => data);
    off.push(new QueryObserver(client, { queryKey: key, queryFn: ask, meta }).subscribe(() => {}));
    await vi.advanceTimersByTimeAsync(0);
    ask.mockClear();
    return ask;
  }

  beforeEach(() => {
    vi.useFakeTimers();
    page.hidden = false;
    stop = startPolling(client, page);
  });
  afterEach(() => {
    stop();
    off.splice(0).forEach((f) => f());
    client.clear();
    vi.useRealTimers();
  });

  it('asks every ten seconds when nothing runs, and only those that joined', async () => {
    const joined = await watch(['project', 'p'], {}, POLL);
    const other = await watch(['documents', 'p'], {});
    await vi.advanceTimersByTimeAsync(6 * IDLE_MS);
    expect(joined).toHaveBeenCalledTimes(6);
    expect(other).not.toHaveBeenCalled();
  });

  it('keeps asking for what one joined, whoever else reads it, and stops at a final answer', async () => {
    await watch(['documents', 'p'], {}, POLL);
    // The last to show it did not join: the query now holds its options.
    const ask = await watch(['documents', 'p'], {});
    const gone = vi.fn(async () => {
      throw new ApiFailure(422, { message: 'no' } as never);
    });
    const meta = { ...POLL, final: 422 };
    off.push(
      new QueryObserver(client, { queryKey: ['project', 'a b'], queryFn: gone, meta }).subscribe(
        () => {},
      ),
    );
    await vi.advanceTimersByTimeAsync(0);
    ask.mockClear();
    gone.mockClear();
    await vi.advanceTimersByTimeAsync(2 * IDLE_MS);
    expect(ask).toHaveBeenCalledTimes(2);
    expect(gone).not.toHaveBeenCalled();
  });

  it('follows a job at work every two seconds, and the rest no faster', async () => {
    const jobs = await watch(['jobs', 'p'], { jobs: [{ state: 'running' }] }, FOLLOW);
    const project = await watch(['project', 'p'], {}, POLL);
    await vi.advanceTimersByTimeAsync(10 * BUSY_MS);
    expect(jobs).toHaveBeenCalledTimes(10);
    expect(project).toHaveBeenCalledTimes(2);
  });

  it('does not ask for what a live stream has just delivered', async () => {
    const running = { jobs: [{ state: 'running' }] };
    const jobs = await watch(['jobs', 'p'], running, FOLLOW);
    for (let i = 0; i < 8; i += 1) {
      await vi.advanceTimersByTimeAsync(1_000);
      client.setQueryData(['jobs', 'p'], { ...running, beat: i });
    }
    expect(jobs).not.toHaveBeenCalled();
  });

  it('asks nothing while the tab is hidden', async () => {
    const jobs = await watch(['jobs', 'p'], { jobs: [{ state: 'running' }] }, FOLLOW);
    page.hidden = true;
    await vi.advanceTimersByTimeAsync(5 * IDLE_MS);
    expect(jobs).not.toHaveBeenCalled();
    page.hidden = false;
    await vi.advanceTimersByTimeAsync(BUSY_MS);
    expect(jobs).toHaveBeenCalledTimes(1);
  });

  it('leaves a log that has been read to its end', async () => {
    const open = await watch(['log', 'a'], { complete: false }, FOLLOW);
    const ended = await watch(['log', 'b'], { complete: true }, FOLLOW);
    await vi.advanceTimersByTimeAsync(IDLE_MS);
    expect(open).toHaveBeenCalledTimes(1);
    expect(ended).not.toHaveBeenCalled();
  });
});
