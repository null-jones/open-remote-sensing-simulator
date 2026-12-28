/** Rename a project, or delete it with everything in it. */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';

import { api, ApiFailure, unwrap, type Schema } from '../api/client';
import { Failure, Loading } from '../components/ui';
import { forget } from '../look/place';
import { Button, Dialog } from '../ui';

type Project = Schema<'ProjectSummary'>;

export function Rename({ project, onClose }: { project: Project; onClose: () => void }) {
  const [name, setName] = useState(project.name);
  const client = useQueryClient();
  const slug = project.slug!;
  const rename = useMutation({
    mutationFn: () =>
      unwrap(api.PATCH('/api/v1/projects/{slug}', { params: { path: { slug } }, body: { name } })),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: ['projects'] });
      void client.invalidateQueries({ queryKey: ['project', slug] });
      onClose();
    },
  });
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (name.trim()) rename.mutate();
  };
  return (
    <Dialog title="Rename project" onClose={onClose}>
      <form onSubmit={submit} className="frame-form">
        <label>
          <span className="ui-label">Name</span>
          <input value={name} onChange={(e) => setName(e.target.value)} required data-autofocus />
        </label>
        {rename.error && <Failure error={rename.error} />}
        <footer>
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="main" submit disabled={rename.isPending || !name.trim()}>
            Rename
          </Button>
        </footer>
      </form>
    </Dialog>
  );
}

export const sizeText = (bytes: number) =>
  bytes < 1e6
    ? `${Math.max(1, Math.round(bytes / 1e3))} kB`
    : bytes < 1e9
      ? `${Math.round(bytes / 1e6)} MB`
      : `${(bytes / 1e9).toFixed(1)} GB`;

const count = (n: number, one: string) => `${n} ${one}${n === 1 ? '' : 's'}`;

export function Delete({ project, onClose }: { project: Project; onClose: () => void }) {
  const client = useQueryClient();
  const slug = project.slug!;
  // Asked again each time: a run may have written since.
  const footprint = useQuery({
    queryKey: ['footprint', slug],
    gcTime: 0,
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}/footprint', { params: { path: { slug } } })),
  });
  const [busy, setBusy] = useState(false);
  const remove = useMutation({
    mutationFn: (stop_jobs: boolean) =>
      unwrap(
        api.DELETE('/api/v1/projects/{slug}', {
          params: { path: { slug }, query: { force: true, stop_jobs } },
        }),
      ),
    onError: (error) => {
      if (error instanceof ApiFailure && error.info.code === 'project_busy') setBusy(true);
    },
    onSuccess: async () => {
      // A new project may get the same folder name: nothing of this one is carried to it.
      forget(slug);
      await client.invalidateQueries({ queryKey: ['projects'] });
      onClose();
      // The button that opened this went with the project.
      requestAnimationFrame(() =>
        document.querySelector<HTMLElement>('[data-stage-heading]')?.focus(),
      );
    },
  });
  const found = footprint.data;
  return (
    <Dialog
      title={`Delete “${project.name}”?`}
      onClose={onClose}
      actions={
        <>
          <Button data-autofocus onClick={onClose}>
            Keep it
          </Button>
          <Button disabled={!found || remove.isPending} onClick={() => remove.mutate(busy)}>
            {busy ? 'Stop runs and delete' : 'Delete'}
          </Button>
        </>
      }
    >
      {footprint.isPending && <Loading what="its size" />}
      {footprint.error && <Failure error={footprint.error} />}
      {found && (
        <p>
          {count(found.documents, 'document')}, {count(found.outputs, 'result')},{' '}
          {sizeText(found.bytes)}. This cannot be undone.
        </p>
      )}
      {busy && <p role="alert">A run is going on in it.</p>}
      {remove.error && !busy && <Failure title="Not deleted." error={remove.error} />}
    </Dialog>
  );
}
