import { Link } from '../components/ui';
import { navigate } from '../lib/router';
import { icons, Mark, StageRail, Wordmark, type Stage } from '../ui';
import { stageHref, STAGE_NAMES, type StageId } from './stages';
import { useWork } from './useWork';

export function Rail({ slug, current }: { slug: string; current?: StageId }) {
  const work = useWork(slug);
  const running = work.running;
  const percent = running && Math.round(running.progress.fraction * 100);
  // Until there is a figure, a word: "0 %" for long looks stuck.
  const early = !running ? undefined : running.queue_position ? 'queued' : !percent && 'starting';
  const simulating = running ? early || `${percent} %` : undefined;
  const stage = (id: StageId, more: Omit<Stage<StageId>, 'id' | 'label' | 'href'>) => ({
    id,
    label: STAGE_NAMES[id],
    href: stageHref(slug, id),
    ...more,
  });
  const stages: Stage<StageId>[] = [
    stage('setup', {
      icon: <icons.SetUpIcon />,
      mark: work.changed ? 'changed' : undefined,
      says: work.changed ? 'changed since the last picture' : work.hasRun ? 'done' : undefined,
    }),
    stage('simulate', {
      icon: <icons.SimulateIcon />,
      reached: work.hasRun ? 1 : 0,
      mark: simulating ?? (work.failed ? 'failed' : undefined),
      calm: !!running,
      says: running
        ? early === 'queued'
          ? 'waiting in the queue'
          : early || `running, ${percent} %`
        : work.failed
          ? 'the last run failed'
          : work.hasImage
            ? 'done'
            : undefined,
    }),
    stage('look', {
      icon: <icons.LookIcon />,
      reached: running ? running.progress.fraction : work.hasImage ? 1 : 0,
      says: work.hasImage ? 'has an image' : undefined,
    }),
  ];
  return (
    <div className="ui frame-rail">
      <StageRail
        stages={stages}
        current={current!}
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
      </StageRail>
    </div>
  );
}
