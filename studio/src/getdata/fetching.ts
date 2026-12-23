/**
 * The one fetch of the server: its progress, its outcome and starting or stopping it. The plan of
 * a fetch (which sets, how big) is kept in the browser, so that a reload and other tabs can say
 * how much of how much.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { api, ApiFailure, unwrap, type Schema } from '../api/client';
import { ACTIVE } from '../lib/states';
import { dataQuery, sentence, total, type Item, type Listing, type Reason } from './data';

type Job = Schema<'JobStatus'>;

export interface Plan {
  job_id: string;
  names: string[];
  bytes: number;
}

const KEY = 'orss.data';
const DONE_MS = 5_000;

function stored(): Plan | undefined {
  try {
    return (JSON.parse(localStorage.getItem(KEY) ?? 'null') as Plan | null) ?? undefined;
  } catch {
    return undefined;
  }
}

function keep(plan: Plan | undefined) {
  try {
    if (plan) localStorage.setItem(KEY, JSON.stringify(plan));
    else localStorage.removeItem(KEY);
  } catch {
    // A browser that keeps nothing shows the share done, not the amount.
  }
}

export interface Fetching {
  items: readonly Item[];
  /** The fetch at work, with its plan if this browser started it. */
  job?: Job;
  plan?: Plan;
  /** Why the last fetch failed, or null. */
  failure: string | null;
  /** True for a moment after a fetch got everything. */
  done: boolean;
  starting: boolean;
  start: (items: readonly Item[]) => void;
  retry: () => void;
  cancel: () => void;
  stopping: boolean;
}

export function useFetching(): Fetching {
  const client = useQueryClient();
  const listing = useQuery(dataQuery).data;
  const running = listing?.job ?? undefined;
  // The job that was watched: it has ended when the listing no longer names it.
  const [watched, setWatched] = useState(() => stored()?.job_id);
  const [plan, setPlan] = useState(stored);
  const [failure, setFailure] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  if (running && running.job_id !== watched) {
    setWatched(running.job_id);
    setFailure(null);
    setDone(false);
  }

  // Another tab started or ended a fetch.
  useEffect(() => {
    const changed = (event: StorageEvent) => {
      if (event.key !== KEY) return;
      setPlan(stored());
      void client.invalidateQueries({ queryKey: ['data'] });
    };
    window.addEventListener('storage', changed);
    return () => window.removeEventListener('storage', changed);
  }, [client]);

  // What arrived is used at once: ask for everything again when a set's state changes.
  const states = listing?.items.map((i) => `${i.name}:${i.state}`).join();
  const seen = useRef<string>(undefined);
  useEffect(() => {
    if (states === undefined) return;
    if (seen.current !== undefined && seen.current !== states)
      void client.invalidateQueries({ predicate: (q) => q.queryKey[0] !== 'data' });
    seen.current = states;
  }, [states, client]);

  const ended = !!listing && !running && watched !== undefined;
  useEffect(() => {
    if (!ended) return;
    let gone = false;
    const finish = (said: string | null, complete: boolean) => {
      if (gone) return;
      setWatched(undefined);
      setFailure(said);
      setDone(complete);
      if (complete || said === null) {
        keep(undefined);
        setPlan(undefined);
      }
      void client.invalidateQueries();
    };
    let again: ReturnType<typeof setTimeout>;
    const look = async () => {
      const path = { job_id: watched! };
      const job = await unwrap(api.GET('/api/v1/jobs/{job_id}', { params: { path } }));
      // The listing can be behind: a fetch just started is not in it yet.
      if (ACTIVE.has(job.state)) return later();
      if (job.state === 'cancelled') return finish(null, false);
      if (job.state !== 'succeeded') return finish('The download did not work.', false);
      const result = await unwrap(api.GET('/api/v1/jobs/{job_id}/result', { params: { path } }));
      const { items, complete } = result.result as {
        complete: boolean;
        items: { outcome: string; reason: Reason | null }[];
      };
      if (complete) return finish(null, true);
      const failed = items.find((i) => i.outcome === 'failed');
      finish(sentence(failed?.reason), false);
    };
    const later = () => {
      if (!gone) again = setTimeout(ask, 1_000);
    };
    const ask = () =>
      void look().catch((error: unknown) => {
        // A job the server no longer knows says nothing; anything else is asked again.
        if (error instanceof ApiFailure && error.status === 404) finish(null, false);
        else later();
      });
    ask();
    return () => {
      gone = true;
      clearTimeout(again);
    };
  }, [ended, watched, client]);

  useEffect(() => {
    if (!done) return;
    const timer = setTimeout(() => setDone(false), DONE_MS);
    return () => clearTimeout(timer);
  }, [done]);

  const start = useMutation({
    mutationFn: (items: readonly Item[]) =>
      unwrap(api.POST('/api/v1/data/fetch', { body: { names: items.map((i) => i.name) } })),
    onSuccess: (job, items) => {
      const made = { job_id: job.job_id, names: items.map((i) => i.name), bytes: total(items) };
      keep(made);
      setPlan(made);
      setWatched(job.job_id);
      setFailure(null);
      setDone(false);
    },
    onError: (error) => {
      // Busy: someone else started it, and the listing will show it.
      if (!(error instanceof ApiFailure && error.status === 409))
        setFailure('The download did not start.');
    },
    onSettled: () => client.invalidateQueries({ queryKey: ['data'] }),
  });
  const cancel = useMutation({
    mutationFn: (id: string) =>
      unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path: { job_id: id } } })),
    onSettled: () => client.invalidateQueries({ queryKey: ['data'] }),
  });

  const items = listing?.items ?? [];
  const begin = (chosen: readonly Item[]) => {
    if (!start.isPending && !running && chosen.length) start.mutate(chosen);
  };
  return {
    items,
    job: running,
    plan: plan && running && plan.job_id === running.job_id ? plan : undefined,
    // Nothing left to get (it came another way): nothing to say.
    failure: running || (listing && !items.some((i) => i.needed)) ? null : failure,
    done: done && !running,
    starting: start.isPending,
    start: begin,
    // What the failed fetch asked for and is still missing; all of it goes on where it stopped.
    retry: () => {
      const again = items.filter((i) => i.needed && (plan?.names.includes(i.name) ?? true));
      begin(again.length ? again : items.filter((i) => i.needed));
    },
    cancel: () => running && cancel.mutate(running.job_id),
    stopping: cancel.isPending || !!running?.cancel_requested,
  };
}
export type { Listing };
