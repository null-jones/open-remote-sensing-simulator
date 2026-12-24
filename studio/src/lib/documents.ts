/** A project's documents, asked for in one way by everything that shows them. */
import { api, unwrap } from '../api/client';

/** Every document: what is decided by a name being there must not stop at one page. */
export async function allDocuments(slug: string) {
  const page = (cursor?: string) =>
    unwrap(
      api.GET('/api/v1/projects/{slug}/documents', {
        params: { path: { slug }, query: { limit: 1000, cursor } },
      }),
    );
  let listed = await page();
  while (listed.next_cursor) {
    const next = await page(listed.next_cursor);
    listed = { ...next, documents: [...listed.documents, ...next.documents] };
  }
  return listed;
}

export const documentsQuery = (slug: string) => ({
  queryKey: ['documents', slug],
  queryFn: () => allDocuments(slug),
});
