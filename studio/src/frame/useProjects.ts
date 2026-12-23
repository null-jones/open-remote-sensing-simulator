import { useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { POLL } from '../lib/poll';

export const useProjects = (enabled = true) =>
  useQuery({
    queryKey: ['projects'],
    enabled,
    queryFn: () => unwrap(api.GET('/api/v1/projects', { params: { query: { limit: 1000 } } })),
    meta: POLL,
  });
