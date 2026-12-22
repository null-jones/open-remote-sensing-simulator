import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';

import { api, unwrap } from '../api/client';
import { Dialog, Empty, Failure, Link, Loading, projectHref, when } from '../components/ui';
import { createExample, EXAMPLES, freeSlug, slugify } from '../lib/example';
import { navigate } from '../lib/router';

export function Projects() {
  const client = useQueryClient();
  const [creating, setCreating] = useState(false);
  const [filter, setFilter] = useState('');
  const projects = useQuery({
    queryKey: ['projects'],
    queryFn: () => unwrap(api.GET('/api/v1/projects', { params: { query: { limit: 1000 } } })),
    refetchInterval: 5_000,
  });
  const example = useMutation({
    mutationFn: async (which: keyof typeof EXAMPLES) =>
      createExample(
        freeSlug('example', projects.data?.projects.map((p) => p.slug) ?? []),
        EXAMPLES[which],
      ),
    onSuccess: (slug, which) => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      navigate(projectHref(slug, 'documents', 'run', EXAMPLES[which].run));
    },
  });
  const all = projects.data?.projects ?? [];
  const needle = filter.trim().toLowerCase();
  const shown = all.filter((p) => `${p.name} ${p.slug}`.toLowerCase().includes(needle));
  const exampleButtons = (
    <>
      <button type="button" disabled={example.isPending} onClick={() => example.mutate('carPark')}>
        {example.isPending ? 'Creating the example…' : 'Create an example project'}
      </button>
      <button
        type="button"
        disabled={example.isPending}
        onClick={() => example.mutate('flatSite')}
        title={EXAMPLES.flatSite.description}
      >
        Flat site example
      </button>
    </>
  );
  return (
    <div className="page">
      <div className="page-head">
        <h1>Projects</h1>
        {all.length > 8 && (
          <input
            type="search"
            aria-label="Filter projects"
            placeholder="Filter…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        )}
        <span className="spacer" />
        {all.length > 0 && exampleButtons}
        <button type="button" className="primary" onClick={() => setCreating(true)}>
          New project
        </button>
      </div>
      {example.error && <Failure title="The example was not created." error={example.error} />}
      {projects.isPending && <Loading what="projects" />}
      {projects.error && !projects.data && (
        <Failure error={projects.error} retry={() => void projects.refetch()} />
      )}
      {projects.data && all.length === 0 && (
        <Empty title="No projects yet">
          <p>
            A project holds the scene, sensor, atmosphere and run documents of one piece of work,
            every saved version of them, and the images that runs produce.
          </p>
          <p className="row">
            {exampleButtons}
            <span className="muted">{EXAMPLES.carPark.description}</span>
          </p>
        </Empty>
      )}
      {all.length > 0 && (
        <table className="list">
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">Folder</th>
              <th scope="col">Created</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((p) => (
              <tr key={p.slug}>
                <td>
                  <Link to={projectHref(p.slug ?? '')} className="stretch">
                    {p.name}
                  </Link>
                </td>
                <td className="mono muted">{p.slug}</td>
                <td className="muted">{when(p.created_utc)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {all.length > 0 && shown.length === 0 && <p className="muted">No project matches.</p>}
      {creating && (
        <NewProject taken={all.map((p) => p.slug ?? '')} onClose={() => setCreating(false)} />
      )}
    </div>
  );
}

function NewProject({ taken, onClose }: { taken: string[]; onClose: () => void }) {
  const [name, setName] = useState('');
  const [slug, setSlug] = useState<string>();
  const [description, setDescription] = useState('');
  const client = useQueryClient();
  const folder = slug ?? (name ? freeSlug(slugify(name), taken) : '');
  const create = useMutation({
    mutationFn: () =>
      unwrap(api.POST('/api/v1/projects', { body: { slug: folder, name, description } })),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      navigate(projectHref(folder));
    },
  });
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (name.trim() && folder) create.mutate();
  };
  return (
    <Dialog title="New project" onClose={onClose}>
      <form onSubmit={submit}>
        <label className="field">
          Name
          <input value={name} onChange={(e) => setName(e.target.value)} required data-autofocus />
        </label>
        <label className="field">
          Folder name
          <input
            className="mono"
            value={folder}
            onChange={(e) => setSlug(e.target.value)}
            pattern="[a-z0-9][a-z0-9_\-]{0,63}"
            title="Lowercase letters, digits, - and _, starting with a letter or digit"
            required
          />
          <small>Lowercase letters, digits, - and _. It appears in addresses.</small>
        </label>
        <label className="field">
          <span>
            Description <span className="muted">(optional)</span>
          </span>
          <textarea value={description} onChange={(e) => setDescription(e.target.value)} />
        </label>
        {create.error && <Failure error={create.error} />}
        <footer>
          <button type="button" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="primary" disabled={create.isPending}>
            Create project
          </button>
        </footer>
      </form>
    </Dialog>
  );
}
