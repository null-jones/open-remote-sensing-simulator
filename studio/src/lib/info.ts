/** What the server says about itself: its spectra, and whether it can simulate. */
import { useQuery } from '@tanstack/react-query';

import { api, unwrap, type Schema } from '../api/client';

export type Renderer = Schema<'RendererInfo'>;

/** While the server is still trying its renderer the answer is soon there. */
export const askAgain = (info: Schema<'Info'> | undefined) =>
  info?.renderer.can_simulate === null ? 1_000 : false;

export const infoQuery = {
  queryKey: ['info'],
  queryFn: () => unwrap(api.GET('/api/v1/info')),
  refetchInterval: (query: { state: { data?: Schema<'Info'> } }) => askAgain(query.state.data),
};

/** The renderer's state where it cannot simulate; while that is not known nothing is claimed. */
export const missing = (renderer: Renderer | undefined) =>
  renderer?.can_simulate === false ? renderer : undefined;

export const useMissingRenderer = (enabled = true) =>
  missing(useQuery({ ...infoQuery, enabled }).data?.renderer);
