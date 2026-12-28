import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';

import { api, unwrap } from '../api/client';
import { Failure } from '../components/ui';
import { freeSlug, slugify } from '../lib/example';
import { navigate } from '../lib/router';
import { stageHref } from './stages';
import { Button, Dialog, Info } from '../ui';

/** Asks for a name, makes the project and opens Set up, which offers the scenes. */
export function NewProject({ taken, onClose }: { taken: string[]; onClose: () => void }) {
  const [name, setName] = useState('');
  const [slug, setSlug] = useState<string>();
  const [description, setDescription] = useState('');
  const client = useQueryClient();
  const folder = slug ?? (name.trim() ? freeSlug(slugify(name), taken) : '');
  const create = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/projects', {
          body: { slug: folder, name, description, distinct_name: true },
        }),
      ),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['projects'] });
      onClose();
      navigate(stageHref(folder, 'setup'));
    },
  });
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (name.trim() && folder) create.mutate();
  };
  return (
    <Dialog title="New project" onClose={onClose}>
      <form onSubmit={submit} className="frame-form">
        <label>
          <span className="ui-label">Name</span>
          <input
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              // Spaces alone pass `required`: the browser says so in its own way.
              e.target.setCustomValidity(
                e.target.value && !e.target.value.trim() ? 'A name needs more than spaces.' : '',
              );
            }}
            required
            data-autofocus
          />
        </label>
        <div>
          <span className="ui-row">
            <label className="ui-label" htmlFor="frame-folder">
              Folder name
            </label>
            <Info title="The folder">
              <p>Lowercase letters, digits, - and _. It appears in addresses.</p>
            </Info>
          </span>
          <input
            id="frame-folder"
            value={folder}
            onChange={(e) => setSlug(e.target.value)}
            pattern="[a-z0-9][a-z0-9_\-]{0,63}"
            title="Lowercase letters, digits, - and _, starting with a letter or digit"
            required
          />
        </div>
        <label>
          <span className="ui-label">Description (optional)</span>
          <textarea value={description} onChange={(e) => setDescription(e.target.value)} />
        </label>
        {create.error && <Failure error={create.error} />}
        <footer>
          <Button onClick={onClose}>Cancel</Button>
          <Button kind="main" submit disabled={create.isPending}>
            Create project
          </Button>
        </footer>
      </form>
    </Dialog>
  );
}
