/** What one sees without a project: what there is to open, and the two ways to start. */
import { useState } from 'react';

import { Failure, Link, Loading, projectHref, when } from '../components/ui';
import { Choice, Examples } from '../frame/Examples';
import { Delete, Rename } from '../frame/Manage';
import { NewDataset } from '../frame/NewDataset';
import { NewPlace } from '../frame/NewPlace';
import { NewProject } from '../frame/NewProject';
import { useProjects } from '../frame/useProjects';
import { StartData } from '../getdata/GetData';
import { useExamples } from '../lib/example';
import { namesOf } from '../lib/names';
import { Button, IconButton, Info, Logo, icons } from '../ui';

export function Projects() {
  const examples = useExamples();
  const [creating, setCreating] = useState(false);
  const [filter, setFilter] = useState('');
  const projects = useProjects();
  // Newest first.
  const all = [...(projects.data?.projects ?? [])].sort((a, b) =>
    b.created_utc.localeCompare(a.created_utc),
  );
  const newest = all[0]?.slug;
  const needle = filter.trim().toLowerCase();
  const shown = all.filter((p) => `${p.name} ${p.slug}`.toLowerCase().includes(needle));
  const taken = all.map((p) => p.slug ?? '');
  // Projects made before names were kept apart may share one: they are numbered.
  const shownAs = namesOf(
    all.map((p) => ({ key: p.slug ?? '', at: p.created_utc, label: p.name })),
  );
  const [managing, setManaging] = useState<{ slug: string; how: 'rename' | 'delete' }>();
  const managed = all.find((p) => p.slug === managing?.slug);
  const empty = !!projects.data && all.length === 0;
  return (
    <div className="ui start">
      <Logo stacked />
      <p className="start-what">
        ORSS makes simulated drone and satellite images of a scene, with exact labels.
      </p>
      <div className="start-head">
        <h1 data-stage-heading tabIndex={-1}>
          {empty ? 'No projects yet' : 'Projects'}
        </h1>
        <Info title="Projects">
          <p>
            A project holds the scene, sensor, atmosphere and run documents of one piece of work,
            every saved version of them, and the images that runs produce.
          </p>
          {examples?.examples.map((e) => (
            <p key={e.key}>
              {e.name}: {e.description}
            </p>
          ))}
        </Info>
      </div>
      <StartData />
      <div className="start-actions">
        {projects.data && <Examples taken={taken} main={empty} said />}
        {projects.data && (
          <Choice line="A real place, from a map file">
            <NewPlace taken={taken} />
          </Choice>
        )}
        <Choice line="An empty project">
          <Button onClick={() => setCreating(true)}>New project</Button>
        </Choice>
        <Choice line="Many labelled images, for training">
          <NewDataset taken={taken} />
        </Choice>
      </div>
      {projects.isPending && <Loading what="projects" />}
      {projects.error && !projects.data && (
        <Failure error={projects.error} retry={() => void projects.refetch()} />
      )}
      {all.length > 8 && (
        <input
          type="search"
          aria-label="Filter projects"
          placeholder="Filter…"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
      )}
      {shown.length > 0 && (
        <ul className="start-list">
          {shown.map((p) => {
            const name = shownAs.get(p.slug ?? '') ?? p.name;
            return (
              <li key={p.slug} className="start-row">
                <Link to={projectHref(p.slug ?? '')} label={name} newest={p.slug === newest}>
                  <span>{name}</span>
                  <span className="ui-label">{when(p.created_utc)}</span>
                </Link>
                <IconButton
                  label={`Rename ${name}`}
                  icon={<icons.RenameIcon />}
                  onClick={() => setManaging({ slug: p.slug!, how: 'rename' })}
                />
                <IconButton
                  label={`Delete ${name}`}
                  icon={<icons.DeleteIcon />}
                  onClick={() => setManaging({ slug: p.slug!, how: 'delete' })}
                />
              </li>
            );
          })}
        </ul>
      )}
      {all.length > 0 && shown.length === 0 && <p className="ui-label">No project matches.</p>}
      {creating && <NewProject taken={taken} onClose={() => setCreating(false)} />}
      {managed && managing!.how === 'rename' && (
        <Rename project={managed} onClose={() => setManaging(undefined)} />
      )}
      {managed && managing!.how === 'delete' && (
        <Delete project={managed} onClose={() => setManaging(undefined)} />
      )}
    </div>
  );
}
