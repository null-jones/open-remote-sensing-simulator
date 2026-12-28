import { useId, useRef, useState } from 'react';

import { Link, projectHref, when } from '../components/ui';
import { useExamples } from '../lib/example';
import { runNames } from '../lib/runNames';
import { Button, icons, Info } from '../ui';
import { Examples } from './Examples';
import { NewProject } from './NewProject';
import { stageHref } from './stages';
import { useProjects } from './useProjects';
import { useWork } from './useWork';
import { runHref } from './work';

const EARLIER = 6;

/** The open project at the top left: switch, new, the examples and earlier runs. */
export function ProjectMenu({ slug, name }: { slug: string; name: string }) {
  const id = useId();
  const popup = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const taken = useProjects(open || creating).data?.projects.map((p) => p.slug ?? '') ?? [];
  const close = () => popup.current?.hidePopover();
  return (
    <>
      <button
        type="button"
        className="ui-button frame-project"
        data-kind="quiet"
        popoverTarget={id}
        aria-label={`Project ${name}`}
      >
        <span>{name}</span>
        <icons.DownIcon />
      </button>
      <div
        ref={popup}
        id={id}
        popover="auto"
        className="frame-menu"
        role="group"
        aria-label="Project menu"
        onToggle={(e) => setOpen(e.newState === 'open')}
        // Going somewhere from the menu closes it.
        onClick={(e) => (e.target as Element).closest('a') && close()}
      >
        {open && <Contents slug={slug} onNew={() => (close(), setCreating(true))} />}
      </div>
      {creating && <NewProject taken={taken} onClose={() => setCreating(false)} />}
    </>
  );
}

function Contents({ slug, onNew }: { slug: string; onNew: () => void }) {
  const examples = useExamples();
  const [filter, setFilter] = useState('');
  const all = useProjects().data?.projects ?? [];
  const needle = filter.trim().toLowerCase();
  const { jobs, products } = useWork(slug);
  const names = runNames(jobs, products);
  return (
    <>
      {jobs.length > 0 && (
        <section aria-label="Earlier runs">
          <h2>Earlier runs</h2>
          <ul>
            {jobs.slice(0, EARLIER).map((job) => (
              <li key={job.job_id}>
                <Link to={runHref(slug, job, products)}>
                  <span>{names.get(job.job_id)}</span>
                  <span className="ui-label">
                    {job.state === 'succeeded' ? when(job.submitted_utc) : job.state}
                  </span>
                </Link>
              </li>
            ))}
          </ul>
          {jobs.length > EARLIER && <Link to={stageHref(slug, 'simulate')}>All runs</Link>}
        </section>
      )}
      <section aria-label="New" data-ui-about>
        <div className="ui-row frame-head">
          <h2>New</h2>
          <Info title="Examples">
            {examples?.examples.map((e) => (
              <p key={e.key}>
                {e.name}: {e.description}
              </p>
            ))}
          </Info>
        </div>
        <div className="frame-new">
          <Button onClick={onNew} icon={<icons.PlusIcon />}>
            New project
          </Button>
          <Examples taken={all.map((p) => p.slug ?? '')} />
        </div>
      </section>
      <section aria-label="Projects">
        <h2>Projects</h2>
        {all.length > 8 && (
          <input
            type="search"
            aria-label="Filter projects"
            placeholder="Filter…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        )}
        <ul>
          {[...all]
            // The open one first, as what the others are chosen against; then the newest.
            .sort(
              (a, b) =>
                Number(b.slug === slug) - Number(a.slug === slug) ||
                b.created_utc.localeCompare(a.created_utc),
            )
            .filter((p) => `${p.name} ${p.slug}`.toLowerCase().includes(needle))
            .map((p) => (
              <li key={p.slug}>
                <Link to={projectHref(p.slug ?? '')} current={p.slug === slug}>
                  <span>{p.name}</span>
                  <span className="ui-label">{p.slug}</span>
                </Link>
              </li>
            ))}
        </ul>
        <Link to="/">All projects</Link>
      </section>
    </>
  );
}
