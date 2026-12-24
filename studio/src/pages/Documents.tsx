import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';

import { documentsQuery } from '../lib/documents';
import { POLL } from '../lib/poll';
import { api, KINDS, unwrap, type Kind } from '../api/client';
import { Dialog, Empty, Failure, Link, Loading, projectHref } from '../components/ui';
import { drafts, useDraftList } from '../editor/drafts';
import { DocumentEditor } from '../editor/DocumentEditor';
import { navigate } from '../lib/router';

const PLURAL: Record<Kind, string> = {
  scene: 'Scenes',
  sensor: 'Sensors',
  atmosphere: 'Atmospheres',
  run: 'Runs',
  dataset: 'Datasets',
};

/** `watch` joins the list to the poll loop (lib/poll.ts), as the rail of a project also does. */
export function useDocuments(slug: string, watch = false) {
  return useQuery({ ...documentsQuery(slug), meta: watch ? POLL : undefined });
}

export function Documents(props: {
  slug: string;
  project: string;
  kind?: string;
  name?: string;
  /** A line of the open document to go to. */
  line?: number;
}) {
  const { slug, project, kind, name } = props;
  const documents = useDocuments(slug, true);
  const unsaved = useDraftList(project);
  const [creating, setCreating] = useState<Kind>();
  const [filter, setFilter] = useState('');
  const current = KINDS.includes(kind as Kind) && name ? { kind: kind as Kind, name } : undefined;
  const saved = documents.data?.documents ?? [];

  if (documents.error && !documents.data)
    return (
      <div className="page">
        <Failure error={documents.error} retry={() => void documents.refetch()} />
        <p>
          <Link to="/">All projects</Link>
        </p>
      </div>
    );

  return (
    <div className="split">
      <aside className="sidebar" aria-label="Documents">
        {saved.length > 12 && (
          <input
            type="search"
            aria-label="Filter documents"
            placeholder="Filter…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        )}
        {documents.isPending && <Loading what="documents" />}
        {KINDS.map((group) => {
          const names = new Set([
            ...saved.filter((d) => d.kind === group).map((d) => d.name),
            ...unsaved.filter((u) => u.startsWith(`${group}/`)).map((u) => u.split('/')[1]!),
          ]);
          return (
            <section key={group}>
              <header>
                <h2>{PLURAL[group]}</h2>
                <button
                  type="button"
                  className="ghost small"
                  onClick={() =>
                    // A set is made from a kind of scene, not written from nothing.
                    group === 'dataset'
                      ? navigate(projectHref(slug, 'datasets'))
                      : setCreating(group)
                  }
                  aria-label={`New ${group}`}
                >
                  + New
                </button>
              </header>
              <ul>
                {[...names]
                  .sort()
                  .filter((n) => n.includes(filter.toLowerCase()))
                  .map((n) => {
                    const summary = saved.find((d) => d.kind === group && d.name === n);
                    const dirty = unsaved.includes(`${group}/${n}`);
                    return (
                      <li key={n}>
                        <Link
                          to={projectHref(slug, 'documents', group, n)}
                          current={current?.kind === group && current.name === n}
                        >
                          <span className="ellipsis">{n}</span>
                          {dirty && (
                            <span className="dot" title="Unsaved changes">
                              ● <span className="sr">unsaved</span>
                            </span>
                          )}
                          {summary?.problem && (
                            <span className="bad" title={summary.problem}>
                              damaged
                            </span>
                          )}
                        </Link>
                      </li>
                    );
                  })}
              </ul>
            </section>
          );
        })}
      </aside>
      {current ? (
        <DocumentEditor
          key={`${current.kind}/${current.name}`}
          slug={slug}
          project={project}
          {...current}
          documents={saved}
          line={props.line}
        />
      ) : (
        <div className="page">
          <Empty title={saved.length ? 'Choose a document' : 'This project is empty'}>
            <p>
              A <b>run</b> names one <b>scene</b>, one <b>sensor</b> and one <b>atmosphere</b>.
              Start with a scene; sensors and atmospheres can also come from the built-in presets.
            </p>
            <p className="row">
              <button type="button" className="primary" onClick={() => setCreating('scene')}>
                New scene
              </button>
              <button type="button" onClick={() => setCreating('run')}>
                New run
              </button>
            </p>
          </Empty>
        </div>
      )}
      {creating && (
        <NewDocument
          slug={slug}
          project={project}
          kind={creating}
          taken={[
            ...saved.filter((d) => d.kind === creating).map((d) => d.name),
            ...unsaved.filter((u) => u.startsWith(`${creating}/`)).map((u) => u.split('/')[1]!),
          ]}
          onClose={() => setCreating(undefined)}
        />
      )}
    </div>
  );
}

function NewDocument(props: {
  slug: string;
  project: string;
  kind: Kind;
  taken: string[];
  onClose: () => void;
}) {
  const { slug, project, kind } = props;
  const client = useQueryClient();
  const [name, setName] = useState('');
  const [start, setStart] = useState('');
  const [error, setError] = useState<unknown>();
  const examples = useQuery({
    queryKey: ['examples'],
    queryFn: () => unwrap(api.GET('/api/v1/examples')),
  });
  const presets = useQuery({
    queryKey: ['presets'],
    queryFn: () => unwrap(api.GET('/api/v1/presets')),
  });
  const options = [
    ...(examples.data ?? [])
      .filter((e) => e.kind === kind)
      .map((e) => ({ value: `example:${e.name}`, label: `Example: ${e.name}` })),
    ...(presets.data ?? [])
      .filter((p) => p.kind === kind)
      .map((p) => ({ value: `preset:${p.id}`, label: `Preset: ${p.id}` })),
  ];
  const chosen = start || options[0]?.value || '';
  const taken = props.taken.includes(name);

  const create = async (event: FormEvent) => {
    event.preventDefault();
    if (taken) return;
    try {
      const [source, id = ''] = chosen.split(':');
      let text = `kind: ${kind}\nschema_version: 0\n`;
      if (source === 'example') {
        const found = await client.fetchQuery({
          queryKey: ['example', kind, id],
          queryFn: () =>
            unwrap(
              api.GET('/api/v1/examples/{kind}/{name}', { params: { path: { kind, name: id } } }),
            ),
        });
        text = found.text;
      } else if (source === 'preset') {
        const found = await unwrap(
          api.GET('/api/v1/presets/{kind}/{preset_id}', {
            params: { path: { kind: kind as 'sensor' | 'atmosphere', preset_id: id } },
          }),
        );
        text = found.text;
      }
      drafts.write({ project, kind, name }, { text, base: null });
      props.onClose();
      navigate(projectHref(slug, 'documents', kind, name));
    } catch (e) {
      setError(e);
    }
  };
  return (
    <Dialog title={`New ${kind}`} onClose={props.onClose}>
      <form onSubmit={(e) => void create(e)}>
        <label className="field">
          Name
          <input
            className="mono"
            value={name}
            onChange={(e) => setName(e.target.value.toLowerCase())}
            pattern="[a-z0-9][a-z0-9_\-]{0,63}"
            title="Lowercase letters, digits, - and _, starting with a letter or digit"
            required
            data-autofocus
          />
          <small>
            {taken ? `There is already a ${kind} with this name.` : 'For example: flat_site'}
          </small>
        </label>
        <label className="field">
          Start from
          <select value={chosen} onChange={(e) => setStart(e.target.value)}>
            {options.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
            <option value="blank:">Blank</option>
          </select>
        </label>
        {error !== undefined && <Failure error={error} />}
        <footer>
          <button type="button" onClick={props.onClose}>
            Cancel
          </button>
          <button
            type="submit"
            className="primary"
            // The offered starting point must have arrived, or the choice is not the one shown.
            disabled={taken || examples.isPending || presets.isPending}
          >
            Create
          </button>
        </footer>
        <p className="muted small">Nothing is written to the project until you save.</p>
      </form>
    </Dialog>
  );
}
