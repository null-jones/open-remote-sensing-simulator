/** What the Datasets page asks the server. */
import { keepPreviousData, useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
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
      query.state.data?.datasets.some((s) => s.state === 'queued' || s.state === 'running')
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
