import { useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';

export const useProjects = (enabled = true) =>
  useQuery({
    queryKey: ['projects'],
    enabled,
    queryFn: () => unwrap(api.GET('/api/v1/projects', { params: { query: { limit: 1000 } } })),
    refetchInterval: 5_000,
  });
