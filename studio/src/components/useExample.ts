import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { createExample, EXAMPLES } from '../lib/example';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { projectHref } from './ui';

export type ExampleName = keyof typeof EXAMPLES;

/** Creates an example project and opens its run document. */
export function useExample(taken: string[] = []) {
  const client = useQueryClient();
  const once = useOnce();
  const create = useMutation({
    mutationFn: (which: ExampleName) => createExample(EXAMPLES[which], taken),
    onSuccess: (slug, which) => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      navigate(projectHref(slug, 'documents', 'run', EXAMPLES[which].run));
    },
    onSettled: once.done,
  });
  return { ...create, start: (which: ExampleName) => once.start(() => create.mutate(which)) };
}

/** Why the server can use no material spectra, or null. */
export const useServerMaterials = () =>
  useQuery({ queryKey: ['info'], queryFn: () => unwrap(api.GET('/api/v1/info')) }).data
    ?.materials_problem ?? null;
