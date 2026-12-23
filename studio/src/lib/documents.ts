/** A project's documents, asked for in one way by everything that shows them. */
import { api, unwrap } from '../api/client';

export const documentsQuery = (slug: string) => ({
  queryKey: ['documents', slug],
  queryFn: () =>
    unwrap(
      api.GET('/api/v1/projects/{slug}/documents', {
        params: { path: { slug }, query: { limit: 1000 } },
      }),
    ),
});
