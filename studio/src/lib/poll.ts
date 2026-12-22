/**
 * One loop asks the server again for everything on the page that can change under it, so that a
 * page has one rhythm and not one timer for each query. A query joins with `meta: POLL`, asked
 * every 10 s; one about work in progress (the jobs, a log) with `meta: FOLLOW`, asked every 2 s
 * while a job on the page is at work, unless a live stream has just delivered it. A hidden tab
 * asks nothing (React Query asks again when the tab comes back). A query is asked for if any of
 * those who show it has joined: another that only reads it does not take it out of the loop. With
 * `final`, an answer of that status ends the asking.
 */
import { type Query, type QueryClient } from '@tanstack/react-query';

import { ApiFailure } from '../api/client';

export const BUSY_MS = 2_000;
export const IDLE_MS = 10_000;
export const POLL = { poll: 'steady' } as const;
export const FOLLOW = { poll: 'work' } as const;

const AT_WORK = new Set(['queued', 'starting', 'running']);

const shown = (query: Query) => query.getObserversCount() > 0;

const atWork = (client: QueryClient) =>
  client
    .getQueryCache()
    .findAll({ queryKey: ['jobs'], predicate: shown })
    .some((query) =>
      (query.state.data as { jobs?: { state: string }[] } | undefined)?.jobs?.some((j) =>
        AT_WORK.has(j.state),
      ),
    );

/** A log read to its end does not change any more. */
const ended = (query: Query) => !!(query.state.data as { complete?: boolean })?.complete;

/** Delivered within this beat, by a stream or another question: no need to ask. */
const fresh = (query: Query) => Date.now() - query.state.dataUpdatedAt < BUSY_MS - BUSY_MS / 4;

/** How the query has joined the loop, over all who show it. */
const joined = (query: Query) => query.observers.map((o) => o.options.meta?.['poll']);

const final = (query: Query) =>
  query.state.error instanceof ApiFailure && query.state.error.status === query.meta?.['final'];

/** Start the loop; the result stops it. */
export function startPolling(client: QueryClient, page: { hidden: boolean } = document) {
  let last = Date.now();
  const timer = setInterval(() => {
    if (page.hidden) return;
    // Timers come a little early or late: half a beat of slack.
    const steady = Date.now() - last >= IDLE_MS - BUSY_MS / 2;
    if (!steady && !atWork(client)) return;
    if (steady) last = Date.now();
    void client.refetchQueries(
      {
        type: 'active',
        predicate: (q) =>
          !ended(q) &&
          !final(q) &&
          (steady ? joined(q).some(Boolean) : joined(q).includes('work') && !fresh(q)),
      },
      { cancelRefetch: false },
    );
  }, BUSY_MS);
  return () => clearInterval(timer);
}
