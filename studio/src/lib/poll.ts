/**
 * One loop asks the server again for everything on the page that can change under it, so that a
 * page has one rhythm and not one timer for each query. A query joins with `meta: POLL`, asked
 * every 10 s; one about work in progress (the jobs, a log) with `meta: FOLLOW`, asked every 2 s
 * while a job on the page is at work, unless a live stream has just delivered it. A hidden tab
 * asks nothing (React Query asks again when the tab comes back).
 */
import { type Query, type QueryClient } from '@tanstack/react-query';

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
          !ended(q) && (steady ? !!q.meta?.['poll'] : q.meta?.['poll'] === 'work' && !fresh(q)),
      },
      { cancelRefetch: false },
    );
  }, BUSY_MS);
  return () => clearInterval(timer);
}
