import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';

import { POLL } from '../lib/poll';
import { api, unwrap } from '../api/client';
import { Dialog, Empty, Failure, Link, Loading, projectHref, when } from '../components/ui';
import { useExample, useServerMaterials, type ExampleName } from '../components/useExample';
import { EXAMPLES, freeSlug, slugify } from '../lib/example';
import { navigate } from '../lib/router';
import { Button, Info } from '../ui';

export function Projects() {
  const [creating, setCreating] = useState(false);
  const [filter, setFilter] = useState('');
  const projects = useQuery({
    queryKey: ['projects'],
    queryFn: () => unwrap(api.GET('/api/v1/projects', { params: { query: { limit: 1000 } } })),
    meta: POLL,
  });
  const all = projects.data?.projects ?? [];
  const needle = filter.trim().toLowerCase();
  const shown = all.filter((p) => `${p.name} ${p.slug}`.toLowerCase().includes(needle));
  const example = useExample(all.map((p) => p.slug ?? ''));
  // The car park takes spectra from a material pack: without one the flat site comes first.
  const withoutSpectra = !!useServerMaterials();
  const order: ExampleName[] = withoutSpectra ? ['flatSite', 'carPark'] : ['carPark', 'flatSite'];
  const exampleButtons = (main: boolean) => (
    <span className="ui ui-row">
      {order.map((which, i) => (
        <Button
          key={which}
          kind={main && i === 0 ? 'main' : 'plain'}
          disabled={example.isPending}
          onClick={() => example.start(which)}
          title={EXAMPLES[which].description}
        >
          {which === 'carPark' ? 'Car park example' : 'Flat site example'}
        </Button>
      ))}
    </span>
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
        {all.length > 0 && exampleButtons(false)}
        <button
          type="button"
          className={all.length > 0 ? 'primary' : ''}
          onClick={() => setCreating(true)}
        >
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
          <p className="row">
            Start with an example.
            <span className="ui">
              <Info title="Examples">
                <p>
                  A project holds the scene, sensor, atmosphere and run documents of one piece of
                  work, every saved version of them, and the images that runs produce.
                </p>
                <p>Car park: {EXAMPLES.carPark.description}</p>
                <p>Flat site: {EXAMPLES.flatSite.description}</p>
              </Info>
            </span>
          </p>
          <p className="row">{exampleButtons(true)}</p>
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
