import { useQueries, useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';

import { api, unwrap } from '../api/client';
import { documentsQuery } from '../lib/documents';
import { jobsQuery } from '../lib/jobs';
import { ACTIVE, changedSince, hashAt, stateOfWork } from './work';

/** A run that ended may have written an image: ask at once. */
export function askForImages(
  client: Pick<QueryClient, 'invalidateQueries'>,
  slug: string,
  ended: number | undefined,
) {
  if (ended !== undefined) void client.invalidateQueries({ queryKey: ['products', slug] });
}

/** The work of a project, asked for now and then; more often while something runs. */
export function useWork(slug: string) {
  const client = useQueryClient();
  const jobs = useQuery({
    ...jobsQuery(slug),
    refetchInterval: (query) =>
      query.state.data?.jobs.some((j) => ACTIVE.has(j.state)) ? 2_000 : 5_000,
  });
  const documents = useQuery({ ...documentsQuery(slug), refetchInterval: 5_000 });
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
  const ended = jobs.data?.jobs.filter((j) => !ACTIVE.has(j.state)).length;
  useEffect(() => askForImages(client, slug, ended), [ended, slug, client]);

  const work = stateOfWork(
    jobs.data?.jobs ?? [],
    products.data?.products ?? [],
    documents.data?.documents,
    jobs.data?.has_more,
  );
  // A new revision that says the same (a comment, the layout) changes no picture.
  const histories = useQueries({
    queries: work.moved.map(({ pin, now }) => ({
      queryKey: ['history', slug, pin.kind, pin.name, pin.revision_id, now],
      enabled: now !== undefined,
      staleTime: Infinity,
      queryFn: () =>
        hashAt(pin.revision_id, (cursor) =>
          unwrap(
            api.GET('/api/v1/projects/{slug}/documents/{kind}/{name}/history', {
              params: {
                path: { slug, kind: pin.kind, name: pin.name },
                // The pinned revision is nearly always among the newest.
                query: { limit: cursor ? 1000 : 50, cursor },
              },
            }),
          ),
        ),
    })),
  });
  const known = jobs.data && products.data && documents.data;
  return {
    ...work,
    changed: known
      ? changedSince(
          work,
          histories.map((h) => h.data),
        )
      : undefined,
    jobs: jobs.data?.jobs ?? [],
    /** Undefined until the first answer, so that "new since then" means something. */
    listed: jobs.data?.jobs,
    products: products.data?.products ?? [],
  };
}
