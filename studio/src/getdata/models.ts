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

export interface Needed {
  /** Models that can be fetched, if any are lacking. */
  lacking?: Lacking;
  /** Files of the scene that are not there and that no fetch brings. */
  unknown: readonly string[];
  /** The scene can be written again with simple shapes. */
  simple: boolean;
  /** Not yet known which models are lacking. */
  pending: boolean;
}

export function useNeeded(slug: string, scene: string | undefined): Needed {
  const { adopt, key } = useData();
  const { data: found, isPending } = useQuery({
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
  });
  const job = found?.job ?? undefined;
  useEffect(() => {
    if (job) adopt(job);
  }, [job, adopt]);
  // A list read while a fetch was at work is old once it has ended: the next one is on its way,
  // and the sizes left over from the middle of the fetch are not to be offered.
  const old = !!job && !key?.split(',').includes(job.job_id);
  return {
    lacking:
      scene && !old && found?.models.length
        ? { models: found.models, fetch: { project: slug, scene, bytes: found.total_bytes } }
        : undefined,
    unknown: (scene && found?.unknown_paths) || [],
    simple: !!scene && !!found?.simple_shapes,
    pending: !scene || isPending || old,
  };
}

/** The scene a run is of, as its file says. */
export function useRunScene(slug: string, run: string | undefined): string | undefined {
  const data = useStored(slug, 'run', run).data?.data as { scene?: { path?: string } } | undefined;
  const path = data?.scene?.path;
  return path ? fileStem(path) : undefined;
}
