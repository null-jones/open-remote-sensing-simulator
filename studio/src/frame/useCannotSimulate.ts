/** Why no simulation can be started here, whatever the run: for every button that starts one. */
import { useQuery } from '@tanstack/react-query';
import { useSyncExternalStore } from 'react';

import { api, connection, unwrap, type Schema } from '../api/client';

/** The reason to show, or nothing. While the operations are not known nothing is claimed. */
export const noRenderer = (operations: readonly Schema<'OperationInfo'>[] | undefined) =>
  operations && !operations.some((o) => o.name === 'render.run')
    ? 'This server has no renderer.'
    : undefined;

export function useCannotSimulate(enabled = true) {
  // The server's absence is already said by the line under the top bar.
  const offline = useSyncExternalStore(connection.subscribe, () => !connection.reachable);
  const operations = useQuery({
    queryKey: ['operations'],
    enabled,
    queryFn: () => unwrap(api.GET('/api/v1/operations')),
  });
  return { offline, reason: noRenderer(operations.data) };
}
