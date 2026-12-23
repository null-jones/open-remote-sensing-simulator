/** The 3D models a scene names and lacks. */
import { useQuery } from '@tanstack/react-query';
import { useEffect } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { POLL } from '../lib/poll';
import { useStored } from '../setup/documents';
import { fileStem } from '../setup/names';
import { useData } from './DataContext';
import type { SceneFetch } from './fetching';

export type Model = Schema<'ModelNeeded'>;

/** What a scene lacks: the models, and what to ask to get them. */
export interface Lacking {
  models: readonly Model[];
  fetch: SceneFetch;
}

/** Nothing until the scene is known to lack a model. */
export function useLacking(slug: string, scene: string | undefined): Lacking | undefined {
  const { adopt } = useData();
  const found = useQuery({
    queryKey: ['models-needed', slug, scene],
    enabled: !!scene,
    meta: POLL,
    retry: false,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/models/needed', {
          params: { query: { project: slug, scene: scene! } },
        }),
      ),
  }).data;
  const job = found?.job ?? undefined;
  useEffect(() => {
    if (job) adopt(job);
  }, [job, adopt]);
  if (!scene || !found?.models.length) return undefined;
  return {
    models: found.models,
    fetch: { project: slug, scene, bytes: found.total_bytes },
  };
}

/** The scene a run is of, as its file says. */
export function useRunScene(slug: string, run: string | undefined): string | undefined {
  const data = useStored(slug, 'run', run).data?.data as { scene?: { path?: string } } | undefined;
  const path = data?.scene?.path;
  return path ? fileStem(path) : undefined;
}
