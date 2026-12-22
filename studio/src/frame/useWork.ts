import { useQueries, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';

import { api, unwrap } from '../api/client';
import { jobsQuery } from '../lib/jobs';
import { ACTIVE, stateOfWork } from './work';

/** The work of a project, asked for now and then; more often while something runs. */
export function useWork(slug: string) {
  const client = useQueryClient();
  const jobs = useQuery({
    ...jobsQuery(slug),
    refetchInterval: (query) =>
      query.state.data?.jobs.some((j) => ACTIVE.has(j.state)) ? 2_000 : 5_000,
  });
  const documents = useQuery({
    queryKey: ['documents', slug],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/documents', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
    refetchInterval: 5_000,
  });
  const products = useQuery({
    queryKey: ['products', slug],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
    refetchInterval: 15_000,
  });
  // A run that ended may have written an image: ask at once.
  const ended = jobs.data?.jobs.filter((j) => !ACTIVE.has(j.state)).length;
  useEffect(() => {
    if (ended !== undefined) void client.invalidateQueries({ queryKey: ['products', slug] });
  }, [ended, slug, client]);

  const work = stateOfWork(
    jobs.data?.jobs ?? [],
    products.data?.products ?? [],
    documents.data?.documents,
  );
  // A new revision that says the same (a comment, the layout) changes no picture.
  const histories = useQueries({
    queries: work.moved.map(({ pin, now }) => ({
      queryKey: ['history', slug, pin.kind, pin.name, pin.revision_id, now],
      staleTime: Infinity,
      queryFn: () =>
        unwrap(
          api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}/history', {
            params: { path: { slug, kind: pin.kind, name: pin.name } },
          }),
        ),
    })),
  });
  const changed = work.moved.some(({ pin, now }, i) => {
    if (now === undefined) return true; // The document is gone.
    const history = histories[i]?.data;
    if (!history) return false; // Not known yet.
    const then = history.revisions.find((r) => r.revision_id === pin.revision_id);
    return then?.content_hash !== now;
  });
  return { ...work, changed, jobs: jobs.data?.jobs ?? [], products: products.data?.products ?? [] };
}
