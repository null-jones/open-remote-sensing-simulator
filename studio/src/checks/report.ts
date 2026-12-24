import { keepPreviousData, useQuery } from '@tanstack/react-query';

import { api, ApiFailure, unwrap } from '../api/client';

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

/** Whether a run was refused only because 3D models of its scene are not here: the notice that
 * offers them says that. */
export const onlyModels = (error: unknown) =>
  error instanceof ApiFailure &&
  error.info.issues.length > 0 &&
  error.info.issues.every((i) => i.code === 'missing_models');
