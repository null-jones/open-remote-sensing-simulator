import { api, unwrap } from '../api/client';

/** A finished picture's record never changes. */
export const productQuery = (slug: string, id: string) => ({
  queryKey: ['product', slug, id],
  staleTime: Infinity,
  queryFn: () =>
    unwrap(
      api.GET('/api/v1/projects/{slug}/products/{product_id}', {
        params: { path: { slug, product_id: id } },
      }),
    ),
});
