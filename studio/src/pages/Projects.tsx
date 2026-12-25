/** What one sees without a project: what there is to open, and the two ways to start. */
import { useState } from 'react';

import { Failure, Link, Loading, projectHref, when } from '../components/ui';
import { Examples } from '../frame/Examples';
import { NewDataset } from '../frame/NewDataset';
import { NewPlace } from '../frame/NewPlace';
import { NewProject } from '../frame/NewProject';
import { useProjects } from '../frame/useProjects';
import { StartData } from '../getdata/GetData';
import { EXAMPLES } from '../lib/example';
import { Button, Info, Logo } from '../ui';

export function Projects() {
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
  const empty = !!projects.data && all.length === 0;
  return (
    <div className="ui start">
      <Logo stacked />
      <div className="start-head">
        <h1 data-stage-heading tabIndex={-1}>
          {empty ? 'No projects yet' : 'Projects'}
        </h1>
        <Info title="Projects">
          <p>
            A project holds the scene, sensor, atmosphere and run documents of one piece of work,
            every saved version of them, and the images that runs produce.
          </p>
          <p>Car park: {EXAMPLES.carPark.description}</p>
          <p>Flat site: {EXAMPLES.flatSite.description}</p>
        </Info>
      </div>
      <StartData />
      <div className="start-actions">
        {projects.data && <Examples taken={taken} main={empty} />}
        {projects.data && <NewPlace taken={taken} />}
        <Button onClick={() => setCreating(true)}>New project</Button>
        <NewDataset taken={taken} />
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
          {shown.map((p) => (
            <li key={p.slug}>
              <Link to={projectHref(p.slug ?? '')} label={p.name} newest={p.slug === newest}>
                <span>{p.name}</span>
                <span className="ui-label">{when(p.created_utc)}</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
      {all.length > 0 && shown.length === 0 && <p className="ui-label">No project matches.</p>}
      {creating && <NewProject taken={taken} onClose={() => setCreating(false)} />}
    </div>
  );
}
