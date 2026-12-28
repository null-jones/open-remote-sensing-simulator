/** One press from the start page to a training set: makes a project and opens Datasets. */
import { useMutation, useQueryClient } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { Failure } from '../components/ui';
import { freeSlug } from '../lib/example';
import { navigate } from '../lib/router';
import { Button } from '../ui';
import { stageHref } from './stages';

export function NewDataset({ taken }: { taken: string[] }) {
  const client = useQueryClient();
  const create = useMutation({
    mutationFn: async () => {
      const slug = freeSlug('training-images', taken);
      await unwrap(
        api.POST('/api/v1/projects', {
          body: { slug, name: 'Training images', description: '', distinct_name: true },
        }),
      );
      return slug;
    },
    onSuccess: (slug) => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      navigate(stageHref(slug, 'datasets'));
    },
  });
  return (
    <>
      <Button onClick={() => create.mutate()} disabled={create.isPending}>
        New dataset
      </Button>
      {create.error && <Failure error={create.error} />}
    </>
  );
}
