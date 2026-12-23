import { useState } from 'react';

import type { Schema } from '../api/client';
import { Link } from '../components/ui';
import { navigate } from '../lib/router';
import { icons, Mark, StageRail, Wordmark, type Stage } from '../ui';
import { stageHref, STAGE_NAMES, type StageId } from './stages';
import { useWork } from './useWork';
import { endedSince, news, railStates } from './work';

type Job = Schema<'JobStatus'>;

/** Says once that a run has finished or failed, wherever in the project one is. */
function News({ jobs }: { jobs: Job[] | undefined }) {
  const [seen, setSeen] = useState<{ jobs?: Job[]; ended?: Job }>({ jobs });
  if (jobs && jobs !== seen.jobs)
    setSeen({ jobs, ended: (seen.jobs && endedSince(seen.jobs, jobs)) ?? seen.ended });
  return (
    <div className="ui-sr" aria-live="polite">
      {seen.ended && <span key={seen.ended.job_id}>{news(seen.ended)}</span>}
    </div>
  );
}

export function Rail({ slug, current }: { slug: string; current?: StageId }) {
  const work = useWork(slug);
  const states = railStates(work);
  const stage = (id: StageId, more: Omit<Stage<StageId>, 'id' | 'label' | 'href'>) => ({
    id,
    label: STAGE_NAMES[id],
    href: stageHref(slug, id),
    ...more,
  });
  const stages: Stage<StageId>[] = [
    stage('setup', { icon: <icons.SetUpIcon />, ...states.setup }),
    stage('simulate', { icon: <icons.SimulateIcon />, ...states.simulate }),
    stage('look', { icon: <icons.LookIcon />, ...states.look }),
  ];
  return (
    <div className="ui frame-rail">
      <StageRail
        stages={stages}
        current={current}
        onGo={(id) => navigate(stageHref(slug, id))}
        top={
          <Link to="/" className="frame-home" label="ORSS Studio, all projects">
            <Mark />
            <Wordmark />
          </Link>
        }
      >
        <Link
          to={stageHref(slug, 'documents')}
          className="frame-documents"
          current={current === 'documents'}
        >
          <icons.DocumentsIcon />
          <span>{STAGE_NAMES.documents}</span>
        </Link>
        {/* written by the build (scripts/notices.py); not a page of the app */}
        <a
          className="frame-licences"
          href="/THIRD-PARTY-NOTICES.txt"
          target="_blank"
          rel="noreferrer"
          aria-label="Licences of third-party software"
          title="Licences"
        >
          <icons.LicenceIcon />
        </a>
      </StageRail>
      <News key={slug} jobs={work.listed} />
    </div>
  );
}
