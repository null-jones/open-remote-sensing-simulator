/**
 * The downloads of the server, seen as one: the fetch of data and the fetch of 3D models, their
 * progress together, how each ended and starting or stopping them. The plan of a fetch (which
 * jobs, how big) is kept in the browser, so that a reload and other tabs can say how much of how
 * much.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';

import { api, ApiFailure, unwrap, type Schema } from '../api/client';
import { ACTIVE } from '../lib/states';
import { dataQuery, sentence, total, type Item, type Listing, type Reason } from './data';

type Job = Schema<'JobStatus'>;

interface Part {
  job_id: string;
  bytes: number;
  /** Everything it asked for has arrived; the other part has not ended well yet. */
  got?: boolean;
}
export interface Plan {
  data?: Part & { names: string[] };
  models?: Part & { project: string; scene: string };
}
type Kind = keyof Plan;

/** The models a scene lacks, to fetch with the data. */
export interface SceneFetch {
  project: string;
  scene: string;
  bytes: number;
}

const KEY = 'orss.data';
const DONE_MS = 5_000;

function stored(): Plan {
  try {
    return (JSON.parse(localStorage.getItem(KEY) ?? 'null') as Plan | null) ?? {};
  } catch {
    return {};
  }
}

function keep(plan: Plan) {
  try {
    if (plan.data || plan.models) localStorage.setItem(KEY, JSON.stringify(plan));
    else localStorage.removeItem(KEY);
  } catch {
    // A browser that keeps nothing shows the share done, not the amount.
  }
}

const jobPath = (id: string) => ({ params: { path: { job_id: id } } });
const getJob = (id: string) => unwrap(api.GET('/api/v1/jobs/{job_id}', jobPath(id)));

/** How an ended job went: what to say about it, or null, and whether everything arrived. */
async function outcome(job: Job): Promise<{ said: string | null; complete: boolean }> {
  if (job.state === 'cancelled') return { said: null, complete: false };
  if (job.state !== 'succeeded') {
    const reason = job.error?.details?.['reason'] as Reason | undefined;
    return { said: sentence(reason), complete: false };
  }
  if (job.operation !== 'data.fetch') return { said: null, complete: true };
  const result = await unwrap(api.GET('/api/v1/jobs/{job_id}/result', jobPath(job.job_id)));
  const { items, complete } = result.result as {
    complete: boolean;
    items: { outcome: string; reason: Reason | null }[];
  };
  if (complete) return { said: null, complete };
  return { said: sentence(items.find((i) => i.outcome === 'failed')?.reason), complete };
}

/** One kind of fetch: the job watched, and how it ended. `running` is the job at work as far as
 * anything knows; `known` is false until it could be said that there is none. */
function useWatch(
  initial: string | undefined,
  running: Job | undefined,
  known: boolean,
  settled: (complete: boolean, said: string | null) => void,
) {
  // The job that was watched: it has ended when nothing names it as running any more.
  const [watched, setWatched] = useState(initial);
  const [failure, setFailure] = useState<string | null>(null);
  if (running && running.job_id !== watched) {
    setWatched(running.job_id);
    setFailure(null);
  }
  const said = useRef(settled);
  said.current = settled;

  const ended = known && !running && watched !== undefined;
  useEffect(() => {
    if (!ended) return;
    let gone = false;
    let again: ReturnType<typeof setTimeout>;
    const finish = (words: string | null, complete: boolean) => {
      if (gone) return;
      setWatched(undefined);
      setFailure(words);
      said.current(complete, words);
    };
    const later = () => {
      if (!gone) again = setTimeout(ask, 1_000);
    };
    const look = async () => {
      const job = await getJob(watched!);
      // The listing can be behind: a fetch just started is not in it yet.
      if (ACTIVE.has(job.state)) return later();
      const found = await outcome(job);
      finish(found.said, found.complete);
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
  }, [ended, watched]);

  return {
    watched,
    failure,
    watch: (id: string) => {
      setWatched(id);
      setFailure(null);
    },
    fail: setFailure,
  };
}

/** A scene written with simple shapes instead of models that could not be got. */
export interface Simplified {
  project: string;
  scene: string;
  revision: number;
  previous: number;
}
const UNDO_MS = 20_000;

export interface Fetching {
  items: readonly Item[];
  /** What is being fetched now, or nothing. */
  busy?: 'data' | 'models';
  /** A key of the jobs at work, their share done and the bytes of all of them together. */
  key?: string;
  fraction?: number;
  bytes?: number;
  /** Why the last fetch failed, or null. */
  failure: string | null;
  /** True for a moment after a fetch got everything; says what that was. */
  done: 'data' | 'models' | false;
  starting: boolean;
  start: (items: readonly Item[], scene?: SceneFetch) => void;
  /** The job that fetches models, as the server names it for a scene. */
  adopt: (job: Job) => void;
  retry: () => void;
  /** The scene whose models could not be got because the site cannot be reached. */
  offline?: { project: string; scene: string };
  simplify: (at: { project: string; scene: string }) => void;
  /** What `simplify` wrote, while it can still be undone here. */
  simplified: Simplified | null;
  undo: () => void;
  /** Why using simple shapes, or undoing it, did not work. */
  shapesFailure: string | null;
  cancel: () => void;
  stopping: boolean;
}

export function useFetching(): Fetching {
  const client = useQueryClient();
  const listing = useQuery(dataQuery).data;
  const [plan, setPlan] = useState(stored);
  const [done, setDone] = useState<Fetching['done']>(false);
  const current = useRef(plan);
  current.current = plan;
  const write = useCallback((next: Plan) => {
    current.current = next;
    keep(next);
    setPlan(next);
  }, []);

  // The server lists the fetch of data; that of models is asked for by its id.
  const [modelsId, setModelsId] = useState(() => {
    const part = stored().models;
    return part?.got ? undefined : part?.job_id;
  });

  // Another tab started or ended a fetch.
  useEffect(() => {
    const changed = (event: StorageEvent) => {
      if (event.key !== KEY) return;
      const next = stored();
      setPlan(next);
      if (next.models) setModelsId(next.models.job_id);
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

  const modelJob = useQuery({
    queryKey: ['models-job', modelsId],
    enabled: !!modelsId,
    retry: false,
    queryFn: () => getJob(modelsId!),
    refetchInterval: (query) =>
      query.state.error || (query.state.data && !ACTIVE.has(query.state.data.state))
        ? false
        : 1_000,
  });
  const runningData = listing?.job ?? undefined;
  const runningModels =
    modelJob.data && ACTIVE.has(modelJob.data.state) ? modelJob.data : undefined;

  const settled = (kind: Kind, complete: boolean, words: string | null) => {
    void client.invalidateQueries({ predicate: (q) => q.queryKey[0] !== 'models-job' });
    // What failed stays in the plan for trying again.
    if (words !== null) return;
    const next = { ...current.current };
    const part = next[kind];
    if (complete && part) next[kind] = { ...part, got: true } as never;
    else delete next[kind];
    const left = [next.data, next.models].filter((p) => p && !p.got);
    if (left.length) return write(next);
    // Another tab may have closed the plan already: what ended here still has its name.
    if (complete) setDone(kind === 'data' || next.data ? 'data' : 'models');
    write({});
  };
  const at = (part: Part | undefined) => (part?.got ? undefined : part?.job_id);
  const data = useWatch(at(plan.data), runningData, !!listing, (c, w) => settled('data', c, w));
  const models = useWatch(
    at(plan.models),
    runningModels,
    !!modelJob.data || modelJob.isError,
    (c, w) => settled('models', c, w),
  );

  useEffect(() => {
    if (!done) return;
    const timer = setTimeout(() => setDone(false), DONE_MS);
    return () => clearTimeout(timer);
  }, [done]);

  const startData = useMutation({
    mutationFn: (items: readonly Item[]) =>
      unwrap(api.POST('/api/v1/data/fetch', { body: { names: items.map((i) => i.name) } })),
    onSuccess: (job, items) => {
      const names = items.map((i) => i.name);
      write({ ...current.current, data: { job_id: job.job_id, names, bytes: total(items) } });
      data.watch(job.job_id);
    },
    onError: (error) => {
      // Busy: someone else started it, and the listing will show it.
      if (!(error instanceof ApiFailure && error.status === 409))
        data.fail('The download did not start.');
    },
    onSettled: () => client.invalidateQueries({ queryKey: ['data'] }),
  });
  const startModels = useMutation({
    mutationFn: ({ project, scene }: SceneFetch) =>
      unwrap(api.POST('/api/v1/models/fetch', { body: { project, scene, fine: false } })),
    onSuccess: (job, { project, scene, bytes }) => {
      const part = { job_id: job.job_id, project, scene, bytes };
      write({ ...current.current, models: part });
      client.setQueryData(['models-job', job.job_id], job);
      setModelsId(job.job_id);
      models.watch(job.job_id);
    },
    onError: (error) => {
      if (!(error instanceof ApiFailure && error.status === 409))
        models.fail('The download did not start.');
    },
    // Busy: the scene's list of needed models names the job that is at work.
    onSettled: () => client.invalidateQueries({ queryKey: ['models-needed'] }),
  });
  const cancel = useMutation({
    mutationFn: (ids: string[]) =>
      Promise.all(ids.map((id) => unwrap(api.POST('/api/v1/jobs/{job_id}/cancel', jobPath(id))))),
    onSettled: () => {
      void client.invalidateQueries({ queryKey: ['data'] });
      void client.invalidateQueries({ queryKey: ['models-job'] });
    },
  });

  const [simplified, setSimplified] = useState<Simplified | null>(null);
  const [shapesFailure, setShapesFailure] = useState<string | null>(null);
  useEffect(() => {
    if (!simplified && !shapesFailure) return;
    const timer = setTimeout(() => {
      setSimplified(null);
      setShapesFailure(null);
    }, UNDO_MS);
    return () => clearTimeout(timer);
  }, [simplified, shapesFailure]);
  const simplify = useMutation({
    mutationFn: ({ project, scene }: { project: string; scene: string }) =>
      unwrap(api.POST('/api/v1/models/simple-shapes', { body: { project, scene } })),
    onSuccess: (done, at) => {
      // There is nothing left to try again.
      models.fail(null);
      const next = { ...current.current };
      delete next.models;
      write(next);
      setSimplified({ ...at, ...done });
    },
    onError: () => setShapesFailure('The scene was not changed.'),
    // Not waited for: the mutation must not stay pending while everything is read again.
    onSettled: () => void client.invalidateQueries(),
  });
  const undo = useMutation({
    mutationFn: ({ project, scene, revision, previous }: Simplified) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/documents/{kind}/{name}/restore', {
          params: { path: { slug: project, kind: 'scene', name: scene } },
          body: { revision: previous, base_revision: revision, author: 'studio', message: '' },
        }),
      ),
    onError: () => setShapesFailure('The scene has changed since; it was not undone.'),
    onSettled: () => {
      setSimplified(null);
      void client.invalidateQueries();
    },
  });

  const adopt = useCallback(
    (job: Job) => {
      if (!ACTIVE.has(job.state)) return;
      // What a list says after the job was seen to end is old news.
      const known = client.getQueryData<Job>(['models-job', job.job_id]);
      if (!known || ACTIVE.has(known.state)) setModelsId(job.job_id);
    },
    [client],
  );

  const items = listing?.items ?? [];
  const running = [runningData, runningModels].filter((j): j is Job => !!j);
  const starting = startData.isPending || startModels.isPending;
  const begin: Fetching['start'] = (chosen, scene) => {
    if (starting || running.length || !(chosen.length || scene)) return;
    setDone(false);
    setSimplified(null);
    setShapesFailure(null);
    write({});
    data.fail(null);
    models.fail(null);
    if (chosen.length) startData.mutate(chosen);
    if (scene) startModels.mutate(scene);
  };

  // A part of this fetch that has ended counts as done in the share of all of it.
  const jobs = [plan.data?.job_id, plan.models?.job_id];
  const known = running.length > 0 && running.every((j) => jobs.includes(j.job_id));
  const parts = (
    [
      [runningData, plan.data],
      [runningModels, plan.models],
    ] as const
  ).map(([job, part]) => ({
    bytes: part?.bytes ?? 0,
    done: job ? (job.progress.fraction ?? 0) : 1,
  }));
  const bytes = known ? parts.reduce((sum, p) => sum + p.bytes, 0) : 0;
  const fraction = !running.length
    ? undefined
    : bytes
      ? parts.reduce((sum, p) => sum + p.done * p.bytes, 0) / bytes
      : (running[0]!.progress.fraction ?? undefined);

  // Nothing left to get (it came another way): nothing to say of the data.
  const nothingLeft = !!listing && !items.some((i) => i.needed);
  const dataFailure = runningData || nothingLeft ? null : data.failure;
  const modelsFailure = runningModels ? null : models.failure;
  return {
    items,
    busy: !running.length ? undefined : runningData || plan.data ? 'data' : 'models',
    key: running.map((j) => j.job_id).join() || undefined,
    fraction,
    bytes: bytes || undefined,
    failure: dataFailure ?? modelsFailure,
    done: running.length ? false : done,
    starting,
    start: begin,
    adopt,
    // Only what failed, and it goes on where it stopped.
    retry: () => {
      if (starting) return;
      // The bar is of what is asked for again.
      const left = { ...plan };
      if (left.data?.got) delete left.data;
      if (left.models?.got) delete left.models;
      write(left);
      if (dataFailure !== null) {
        const again = items.filter((i) => i.needed && (plan.data?.names.includes(i.name) ?? true));
        const chosen = again.length ? again : items.filter((i) => i.needed);
        data.fail(null);
        if (chosen.length) startData.mutate(chosen);
      }
      if (modelsFailure !== null && plan.models) {
        models.fail(null);
        startModels.mutate(plan.models);
      }
    },
    offline:
      modelsFailure === sentence('unreachable') && plan.models
        ? { project: plan.models.project, scene: plan.models.scene }
        : undefined,
    simplify: (at) => {
      if (!simplify.isPending) simplify.mutate(at);
    },
    simplified,
    undo: () => {
      if (simplified && !undo.isPending) undo.mutate(simplified);
    },
    shapesFailure,
    cancel: () => running.length && cancel.mutate(running.map((j) => j.job_id)),
    stopping: cancel.isPending || running.some((j) => j.cancel_requested),
  };
}
export type { Listing };
