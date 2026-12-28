/** The sets of a project: a row each, to open, copy or remove. */
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, projectHref } from '../components/ui';
import { navigate } from '../lib/router';
import { Button, Dialog, IconButton, Toasts, toasts } from '../ui';
import { size } from './format';
import { pictureOf, pictureUrl } from './Frames';
import { listKey } from './queries';

type Summary = Schema<'DatasetSummary'>;

const icon = (path: string) => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
    <path d={path} stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
  </svg>
);
const COPY = 'M5.5 5.5h8v8h-8zM10.5 3V2.5h-8v8H3';
const REMOVE = 'M3 4.5h10M6.5 4V2.5h3V4M4.5 4.5l.7 9h5.6l.7-9';

function stateOf(set: Summary) {
  if (set.state === 'running') return `Making ${Math.floor((100 * set.made) / (set.count || 1))} %`;
  return {
    draft: 'Not made',
    queued: 'Waiting',
    paused: 'Paused',
    failed: 'Failed',
    ready: 'Ready',
  }[set.state];
}

export function Sets(props: { slug: string; sets: readonly Summary[] }) {
  const { slug } = props;
  const client = useQueryClient();
  const [removing, setRemoving] = useState<Summary>();
  /** Where the focus goes once the list has changed: a row, or the button for a new set. */
  const [focus, setFocus] = useState<{ name?: string; gone?: string }>();
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!focus || props.sets.some((s) => s.name === focus.gone)) return;
    if (focus.name && !props.sets.some((s) => s.name === focus.name)) return;
    root.current
      ?.querySelector<HTMLElement>(focus.name ? `a[data-set="${focus.name}"]` : '[data-new]')
      ?.focus();
    setFocus(undefined);
  }, [focus, props.sets]);
  const refresh = () => {
    void client.invalidateQueries({ queryKey: listKey(slug) });
    void client.invalidateQueries({ queryKey: ['documents', slug] });
  };
  const copy = useMutation({
    mutationFn: (name: string) =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/datasets', {
          params: { path: { slug } },
          body: { copy_of: name },
        }),
      ),
    onSuccess: (copied) => {
      toasts.show(`Copied as ${copied.title}`);
      setFocus({ name: copied.name });
      refresh();
    },
  });
  const remove = useMutation({
    mutationFn: (name: string) =>
      unwrap(
        api.DELETE('/api/v1/projects/{slug}/datasets/{name}', {
          params: { path: { slug, name } },
        }),
      ),
    onSuccess: (_, name) => {
      const at = props.sets.findIndex((s) => s.name === name);
      toasts.show(`Removed ${props.sets[at]?.title ?? name}`);
      setFocus({ name: (props.sets[at + 1] ?? props.sets[at - 1])?.name, gone: name });
      refresh();
    },
  });
  const failed = copy.error ?? remove.error;
  return (
    <div className="ui datasets-sets" ref={root}>
      {failed && <Failure error={failed} />}
      <ul aria-label="Datasets">
        {props.sets.map((set) => {
          const pictured = set.job_id && set.cover?.length ? set.job_id : undefined;
          const busy = set.state === 'queued' || set.state === 'running';
          return (
            <li key={set.name} aria-label={set.title}>
              <a href={projectHref(slug, 'datasets', set.name)} data-set={set.name}>
                <span className="datasets-cover" aria-hidden="true">
                  {pictured ? (
                    set.cover!.map((chip) => (
                      <img key={chip} src={pictureUrl(pictured, chip, 'none', 64)} alt="" />
                    ))
                  ) : (
                    <img className="datasets-ghost" src={pictureOf(set.kind)} alt="" />
                  )}
                </span>
                <span className="datasets-name">{set.title}</span>
                <span>{set.count} images</span>
                <span className="datasets-state" data-state={set.state}>
                  {stateOf(set)}
                </span>
                <span className="datasets-bytes">
                  {(set.disk_bytes ?? 0) > 0 && size(set.disk_bytes!)}
                </span>
              </a>
              <IconButton
                label={`Duplicate ${set.title}`}
                icon={icon(COPY)}
                disabled={copy.isPending}
                onClick={() => copy.mutate(set.name)}
              />
              <IconButton
                label={`Remove ${set.title}`}
                icon={icon(REMOVE)}
                disabled={busy}
                onClick={() => setRemoving(set)}
              />
            </li>
          );
        })}
      </ul>
      <Button kind="main" data-new onClick={() => navigate(`${projectHref(slug, 'datasets')}?new`)}>
        New
      </Button>
      {removing && (
        <Dialog
          title={`Remove ${removing.title}?`}
          onClose={() => setRemoving(undefined)}
          actions={
            <>
              <Button data-autofocus onClick={() => setRemoving(undefined)}>
                Keep
              </Button>
              <Button
                onClick={() => {
                  remove.mutate(removing.name);
                  setRemoving(undefined);
                }}
              >
                Remove
              </Button>
            </>
          }
        >
          <p>
            {(removing.disk_bytes ?? 0) > 0
              ? `Deletes the set, its ${removing.made} images, previews and builds: ${size(removing.disk_bytes!)}, for good.`
              : 'It has no images yet.'}
          </p>
        </Dialog>
      )}
      <Toasts />
    </div>
  );
}
