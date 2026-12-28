/** "A place" on the start page: a new project that opens on the choice of a map file. */
import { useMutation, useQueryClient } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { Failure, projectHref } from '../components/ui';
import { freeSlug } from '../lib/example';
import { navigate } from '../lib/router';
import { Button } from '../ui';

export function NewPlace({ taken }: { taken: string[] }) {
  const client = useQueryClient();
  const create = useMutation({
    mutationFn: async () => {
      const slug = freeSlug('place', taken);
      await unwrap(
        api.POST('/api/v1/projects', {
          body: { slug, name: 'A place', description: '', distinct_name: true },
        }),
      );
      return slug;
    },
    onSuccess: (slug) => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      navigate(projectHref(slug, 'place'));
    },
  });
  return (
    <>
      <Button disabled={create.isPending} onClick={() => create.mutate()}>
        A place
      </Button>
      {create.error && <Failure title="Not created." error={create.error} />}
    </>
  );
}
