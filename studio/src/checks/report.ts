import { keepPreviousData, useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';

const fetchReport = (slug: string, name: string) =>
  unwrap(
    api.GET('/api/v1/projects/{slug}/runs/{name}/check', { params: { path: { slug, name } } }),
  );
export type Report = Awaited<ReturnType<typeof fetchReport>>;

/** What the saved run will see; asked again when `stamp` says a document changed. */
export const useRunReport = (slug: string, name: string, stamp: string, enabled = true) =>
  useQuery({
    queryKey: ['run-check', slug, name, stamp],
    enabled,
    placeholderData: keepPreviousData,
    queryFn: () => fetchReport(slug, name),
  });
