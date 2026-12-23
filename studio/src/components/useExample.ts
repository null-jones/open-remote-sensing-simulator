import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { createExample, EXAMPLES } from '../lib/example';
import { infoQuery } from '../lib/info';
import { useOnce } from '../lib/once';
import { navigate } from '../lib/router';
import { projectHref } from './ui';

export type ExampleName = keyof typeof EXAMPLES;

/** Creates an example project and opens Set up on its run. */
export function useExample(taken: string[] = []) {
  const client = useQueryClient();
  const once = useOnce();
  const create = useMutation({
    mutationFn: (which: ExampleName) => createExample(EXAMPLES[which], taken),
    onSuccess: (slug, which) => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      navigate(projectHref(slug, 'view3d', 'run', EXAMPLES[which].run));
    },
    onSettled: once.done,
  });
  return { ...create, start: (which: ExampleName) => once.start(() => create.mutate(which)) };
}

/** Why the server can use no material spectra, or null. */
export const useServerMaterials = () => useQuery(infoQuery).data?.materials_problem ?? null;
