/** What the Datasets page asks the server. */
import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query';

import { api, unwrap, type Schema } from '../api/client';
import { POLL } from '../lib/poll';
import { ACTIVE } from '../lib/states';

const AT_WORK_MS = 1_000;

const readKinds = () => unwrap(api.GET('/api/v1/dataset-kinds'));

/** A kind as the server answers it. */
export type Kind = Awaited<ReturnType<typeof readKinds>>[number];

export const kindsQuery = { queryKey: ['dataset-kinds'], staleTime: Infinity, queryFn: readKinds };

export const listKey = (slug: string) => ['datasets', slug];

export const useSets = (slug: string) =>
  useQuery({
    queryKey: listKey(slug),
    meta: POLL,
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}/datasets', { params: { path: { slug } } })),
    refetchInterval: (query) =>
      query.state.data?.datasets.some(
        (s) => s.state === 'queued' || s.state === 'running' || s.preview_left_s != null,
      )
        ? AT_WORK_MS
        : false,
  });

export const usePlan = (slug: string, name: string | undefined, stamp: string) =>
  useQuery({
    queryKey: ['dataset-plan', slug, name, stamp],
    enabled: !!name && !!stamp,
    meta: POLL,
    placeholderData: keepPreviousData,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/datasets/{name}/plan', {
          params: { path: { slug, name: name! } },
        }),
      ),
  });

export const useObjects = (slug: string, name: string | undefined, revision: string | undefined) =>
  useQuery({
    queryKey: ['dataset-objects', slug, name, revision],
    enabled: !!name && !!revision,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/datasets/{name}/objects', {
          params: { path: { slug, name: name! } },
        }),
      ),
  });

/** A job, asked for again while it is at work. */
export const useJob = (id: string | null | undefined) =>
  useQuery({
    queryKey: ['dataset-job', id],
    enabled: !!id,
    queryFn: () => unwrap(api.GET('/api/v1/jobs/{job_id}', { params: { path: { job_id: id! } } })),
    refetchInterval: (query) =>
      query.state.data && !ACTIVE.has(query.state.data.state) ? false : AT_WORK_MS,
  });

/** The images of a preview so far; `beat` changes while the job does. */
export const useChips = (job: string | null | undefined, beat: string) =>
  useQuery({
    queryKey: ['dataset-chips', job, beat],
    enabled: !!job,
    placeholderData: (before, query) => (query?.queryKey[1] === job ? before : undefined),
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/jobs/{job_id}/dataset/chips', { params: { path: { job_id: job! } } }),
      ),
  });

type Chip = Schema<'ChipSummary'>;

const PAGE = 500;

async function chipsFrom(job: string, after: string | undefined) {
  const found: Chip[] = [];
  let cursor: string | undefined;
  do {
    const page = await unwrap(
      api.GET('/api/v1/jobs/{job_id}/dataset/chips', {
        params: { path: { job_id: job }, query: { limit: PAGE, after, cursor } },
      }),
    );
    found.push(...(page.chips ?? []));
    cursor = page.next_cursor ?? undefined;
  } while (cursor);
  return found;
}

/** Images are made in the order of their numbers, so only those above the last are asked for;
 * all again where one is missing below it, which a resumed build may still make. */
const inOrder = (chips: readonly Chip[]) =>
  chips.every((c, i) => Number(c.id) === i && c.state !== 'failed');

/** Every image of a build, kept up to date while it works; `state` asks again when it changes. */
export function useBuildChips(job: string | undefined, state: string, working: boolean) {
  const client = useQueryClient();
  const key = ['dataset-build-chips', job];
  return useQuery({
    queryKey: [...key, state],
    enabled: !!job,
    placeholderData: (before, query) => (query?.queryKey[1] === job ? before : undefined),
    refetchInterval: working ? AT_WORK_MS : false,
    queryFn: async () => {
      const known = client
        .getQueriesData<readonly Chip[]>({ queryKey: key })
        .map(([, data]) => data ?? [])
        .sort((a, b) => b.length - a.length)[0];
      if (!working || !known?.length || !inOrder(known)) return chipsFrom(job!, undefined);
      const more = await chipsFrom(job!, known.at(-1)!.id);
      return more.length ? [...known, ...more] : known;
    },
  });
}

/** The counts of a build so far. */
export const useReport = (job: string | undefined, state: string, working: boolean) =>
  useQuery({
    queryKey: ['dataset-report', job, state],
    enabled: !!job,
    placeholderData: (before, query) => (query?.queryKey[1] === job ? before : undefined),
    refetchInterval: working ? 3 * AT_WORK_MS : false,
    queryFn: () =>
      unwrap(api.GET('/api/v1/jobs/{job_id}/dataset', { params: { path: { job_id: job! } } })),
  });

/** What a new set of a kind lacks, before one is written; `changes` asks again when the data
 * on the computer does. */
export const useKindNeeds = (kind: string, enabled: boolean, changes: string) =>
  useQuery({
    queryKey: ['dataset-kind-needs', kind, changes],
    enabled,
    placeholderData: keepPreviousData,
    queryFn: () =>
      unwrap(api.GET('/api/v1/dataset-kinds/{kind}/needs', { params: { path: { kind } } })),
  });
