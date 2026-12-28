/** A set that is being built, was stopped or is done: its images, a line on where it stands and
 * what can be done about it. */
import { useQuery } from '@tanstack/react-query';
import { useEffect, useRef, useState, type KeyboardEvent } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { describe } from '../components/ui';
import { Button, Dialog, Info, Progress, Segmented } from '../ui';
import { duration, size, sunHigh, why } from './format';
import { pictureUrl } from './Frames';
import { Legend } from './Legend';
import { useBuildChips, useReport, type Kind } from './queries';
import { askFor, useTiles } from './tiles';

type Summary = Schema<'DatasetSummary'>;
type Chip = Schema<'ChipSummary'>;

/** More pictures than these would slow the page: a cell then stands for several images. */
const MOST_CELLS = 400;

const sum = (counts: Record<string, number> | null | undefined) =>
  Object.values(counts ?? {}).reduce((a, b) => a + b, 0);

type Cell = {
  from: number;
  to: number;
  chip?: Chip;
  state: 'made' | 'failed' | 'next' | 'to-come';
};

export function cellsOf(count: number, chips: readonly Chip[], working: boolean): Cell[] {
  const each = Math.max(1, Math.ceil(count / MOST_CELLS));
  const found = new Map(chips.map((c) => [Number(c.id), c]));
  let next = 0;
  while (found.has(next)) next += 1;
  const cells: Cell[] = [];
  for (let from = 0; from < count; from += each) {
    const to = Math.min(count, from + each) - 1;
    let latest: Chip | undefined;
    let failed: Chip | undefined;
    for (let i = to; i >= from && !latest; i -= 1) {
      const chip = found.get(i);
      if (chip?.state === 'failed') failed = chip;
      else latest = chip;
    }
    const state = latest
      ? 'made'
      : failed
        ? 'failed'
        : working && next >= from && next <= to
          ? 'next'
          : 'to-come';
    cells.push({ from, to, chip: latest ?? failed, state });
  }
  return cells;
}

const SAID = { made: '', failed: ', failed', next: ', being made', 'to-come': ', to come' };

function Grid(props: {
  job: string;
  cells: readonly Cell[];
  layer: string;
  onOpen: (chip: Chip) => void;
}) {
  const { cells } = props;
  const ref = useRef<HTMLUListElement>(null);
  const [at, setAt] = useState(0);
  const focused = Math.min(at, cells.length - 1);
  const many = cells.length > 100;
  const side = useTiles(ref, cells.length, many ? 2 : 8, 48);
  const onKey = (e: KeyboardEvent) => {
    const list = ref.current!;
    const columns = getComputedStyle(list).gridTemplateColumns.split(' ').length;
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns }[e.key];
    const to =
      e.key === 'Home'
        ? 0
        : e.key === 'End'
          ? cells.length - 1
          : step === undefined
            ? undefined
            : focused + step;
    if (to === undefined) return;
    e.preventDefault();
    if (to < 0 || to >= cells.length) return;
    setAt(to);
    list.querySelectorAll('button')[to]?.focus();
  };
  return (
    <ul
      className="datasets-grid"
      ref={ref}
      aria-label="Images"
      data-many={many || undefined}
      style={{ gridTemplateColumns: `repeat(auto-fill, ${side}px)` }}
      onKeyDown={onKey}
    >
      {cells.map((cell, i) => {
        const name =
          cell.from === cell.to
            ? `Image ${cell.from + 1}`
            : `Images ${cell.from + 1} to ${cell.to + 1}`;
        return (
          <li key={cell.from}>
            <button
              type="button"
              data-state={cell.state}
              aria-label={name + SAID[cell.state]}
              aria-disabled={!cell.chip || undefined}
              tabIndex={i === focused ? 0 : -1}
              onFocus={() => setAt(i)}
              onClick={() => cell.chip && props.onOpen(cell.chip)}
            >
              {cell.state === 'made' && (
                <img
                  src={pictureUrl(props.job, cell.chip!.id, props.layer, askFor(side))}
                  alt=""
                  loading="lazy"
                  decoding="async"
                />
              )}
              {cell.state === 'failed' && <span aria-hidden="true">!</span>}
            </button>
          </li>
        );
      })}
    </ul>
  );
}

const times = (factor: number) => (factor < 10 ? Math.round(factor * 10) / 10 : Math.round(factor));

/** A drawn value as it is read: shares in per cent, times to the minute. */
export function drawn(value: unknown, unit?: string | null) {
  if (typeof value === 'number') {
    if (unit === 'fraction') return `${Math.round(100 * value)} %`;
    return `${Number(value.toFixed(2))}${unit === 'deg' ? '°' : unit ? ` ${unit}` : ''}`;
  }
  const time = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d)/.exec(String(value));
  return time ? `${time[1]} ${time[2]}${unit ? ` ${unit}` : ''}` : String(value);
}

/** One image, large, with what was drawn for it. */
function Image(props: { job: string; chip: Chip; layer: string; onClose: () => void }) {
  const { job, chip } = props;
  const detail = useQuery({
    queryKey: ['dataset-chip', job, chip.id],
    staleTime: Infinity,
    enabled: chip.state !== 'failed',
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/jobs/{job_id}/dataset/chips/{chip}', {
          params: { path: { job_id: job, chip: chip.id } },
        }),
      ),
  });
  const objects = sum(chip.objects);
  return (
    <Dialog title={`Image ${Number(chip.id) + 1}`} onClose={props.onClose}>
      {chip.state === 'failed' ? (
        <p className="datasets-problem">{why(chip.error ?? '')}</p>
      ) : (
        <div className="datasets-large">
          <img src={pictureUrl(job, chip.id, props.layer, askFor(512))} alt="" />
          <dl>
            <div>
              <dt>Objects</dt>
              <dd>{objects}</dd>
            </div>
            {detail.data?.draw?.map((d) => {
              const sun = d.title === 'Sun zenith' && typeof d.value === 'number';
              return (
                <div key={d.title}>
                  <dt>{sun ? 'Sun' : d.title}</dt>
                  <dd>{sun ? sunHigh(d.value as number) : drawn(d.value, d.unit)}</dd>
                </div>
              );
            })}
          </dl>
        </div>
      )}
    </Dialog>
  );
}

/** What a check of the finished set found, in a line; the reasons behind it under the mark. */
function Checked(props: { check?: Schema<'DatasetCheck'>; error: unknown }) {
  const { check, error } = props;
  if (error)
    return (
      <p className="datasets-problem" role="alert">
        {describe(error)}
      </p>
    );
  if (!check) return null;
  const said = check.failed_checks
    ? `${check.failed_checks} problem${check.failed_checks === 1 ? '' : 's'} found`
    : !check.complete
      ? 'Incomplete'
      : check.for_release
        ? 'Complete, fit to release'
        : 'Complete, not for release';
  const reasons = [
    ...check.first_failed_checks,
    ...check.warnings,
    ...(check.over_noise_rule
      ? [`${check.over_noise_rule} images are noisier than the release rule allows.`]
      : []),
  ];
  return (
    <p className="datasets-checked" role="status">
      <strong>Checked: {said}</strong>
      {reasons.length > 0 && (
        <Info title="What was found" severity={check.failed_checks ? 'caution' : 'note'}>
          {reasons.map((r) => (
            <p key={r}>{r}</p>
          ))}
        </Info>
      )}
    </p>
  );
}

export function Build(props: {
  set: Summary;
  kind: Kind;
  /** The button that gets missing data, shown in place of going on. */
  data?: React.ReactNode;
  busy: boolean;
  problem?: React.ReactNode;
  waitsFor?: string;
  /** Said with a full disk: what is needed and what is free. */
  disk?: string;
  /** A press that has not taken hold yet. */
  pausing?: boolean;
  starting?: boolean;
  /** The samples of this set, to say what more of them cost. */
  samples?: number;
  onDocument: () => void;
  /** Choose full quality, for a set made to try. */
  onFull: () => void;
  onPause: () => void;
  onResume: () => void;
  onFinish: () => void;
  onChoices: () => void;
  onSets?: () => void;
}) {
  const { set, kind } = props;
  const job = set.job_id!;
  const working = set.state === 'queued' || set.state === 'running';
  const chips = useBuildChips(job, set.state, working);
  const report = useReport(job, set.state, working);
  const [layer, setLayer] = useState('none');
  const [open, setOpen] = useState<Chip>();
  const cells = cellsOf(set.count, chips.data ?? [], set.state === 'running');
  // said on the button itself: a message over the page would lie on what is beside it
  const [copied, setCopied] = useState<boolean>();
  const copy = () =>
    void navigator.clipboard.writeText(set.folder!).then(
      () => setCopied(true),
      () => setCopied(false),
    );
  useEffect(() => {
    if (copied === undefined) return;
    const back = setTimeout(() => setCopied(undefined), 2000);
    return () => clearTimeout(back);
  }, [copied]);

  // Asked for by the button only: it reads every file of the set.
  const check = useQuery({
    queryKey: ['dataset-check', job],
    enabled: false,
    queryFn: () =>
      unwrap(api.GET('/api/v1/jobs/{job_id}/dataset/check', { params: { path: { job_id: job } } })),
  });
  const main = kind.classes.find((c) => c.id === kind.main_class);
  const found = report.data?.classes?.find((c) => c.id === main?.id);
  const objects = found ? sum(found.objects) : undefined;
  const failed = report.data?.failed ?? set.problem?.failed ?? 0;
  const stopped = set.state === 'paused' || set.state === 'failed';
  const finish = stopped && set.finishable > 0 && set.finishable < set.count;
  const cause = set.problem?.cause;
  const said = {
    draft: '',
    queued: 'Waiting',
    running: 'Making',
    paused: 'Paused',
    failed: 'The build stopped',
    ready: 'Ready',
  }[set.state];
  const noisy = (chips.data ?? []).filter((c) => c.noise_over_rule);
  const needed = Math.max(0, ...noisy.map((c) => c.samples_needed ?? 0));

  return (
    <div className="ui datasets-build">
      <div className="datasets-bar">
        {props.onSets && (
          <Button kind="quiet" onClick={props.onSets}>
            Sets
          </Button>
        )}
        <h2>{set.title}</h2>
        {set.state === 'ready' && (
          <Segmented
            label="Labels shown"
            value={layer}
            onChange={setLayer}
            options={[{ id: 'none', title: 'None' }, ...kind.layers].map((l) => ({
              value: l.id,
              label: l.title,
            }))}
          />
        )}
        {layer === 'objects' && <Legend grouped={kind.id === 'terminals'} />}
      </div>
      <div className="datasets-field">
        <Grid job={job} cells={cells} layer={layer} onOpen={setOpen} />
      </div>
      <div className="datasets-strip">
        <span className="ui-sr" role="status">
          {copied ? 'Path copied' : said}
        </span>
        <div className="datasets-line-of">
          {set.state === 'failed' ? (
            <span className="datasets-cause">
              <strong>
                {cause === 'disk_full'
                  ? 'Disk full'
                  : cause === 'images_failed'
                    ? `${failed} image${failed === 1 ? '' : 's'} failed`
                    : 'The build failed'}
              </strong>
              <Info title="The cause" severity="caution">
                {cause === 'disk_full' ? (
                  <p>
                    Free some space, then resume. {props.disk} Images already made are kept and not
                    made again.
                  </p>
                ) : (
                  <p>{why(set.problem?.detail ?? '')}</p>
                )}
              </Info>
            </span>
          ) : (
            <strong>
              {set.state === 'queued'
                ? 'Waiting'
                : set.state === 'paused'
                  ? 'Paused'
                  : set.state === 'ready'
                    ? 'Ready'
                    : set.left_s != null
                      ? `${duration(set.left_s)} left`
                      : 'Making'}
            </strong>
          )}
          {set.state === 'queued' && props.waitsFor && <span>after {props.waitsFor}</span>}
          <span className="datasets-made">
            {set.state === 'ready' ? (
              `${set.made} images`
            ) : (
              <>
                {set.made} of {set.count}
              </>
            )}
          </span>
          {objects !== undefined && main && set.state !== 'failed' && (
            <span>
              {objects} {main.title.toLowerCase()}
              {objects === 1 ? '' : 's'}
            </span>
          )}
          {failed > 0 && cause !== 'images_failed' && <span>{failed} failed</span>}
          {(set.disk_bytes ?? 0) > 0 && <span>{size(set.disk_bytes!)}</span>}
          {set.state === 'ready' && set.quality === 'quick' && (
            <strong className="datasets-changed">Quick: for trying, not for release</strong>
          )}
          {set.state === 'ready' && set.quality !== 'quick' && noisy.length > 0 && (
            <span className="datasets-noisy">
              <strong>
                {noisy.length} of {set.made} noisy
              </strong>
              <Info title="Noisy images" severity="caution">
                <p>
                  Not for release: their render noise is above the rule.
                  {needed > 0 && props.samples
                    ? ` About ${needed} samples per pixel would meet it (now ${props.samples}), in about ${times(needed / props.samples)} times the time.`
                    : ' More samples per pixel lower it.'}{' '}
                  {set.quality === 'full'
                    ? 'Set samples_per_pixel in the dataset document, then make it again.'
                    : 'Full quality has more; or set samples_per_pixel in the dataset document.'}
                </p>
                <Button onClick={props.onDocument}>Open the document</Button>
              </Info>
            </span>
          )}
          {set.changed && <strong className="datasets-changed">changed</strong>}
        </div>
        {set.state !== 'ready' && (
          <div className="datasets-bar-progress datasets-progress">
            <Progress
              label="Images made"
              stages={['Images']}
              stage={0}
              done={set.count ? set.made / set.count : 0}
            />
            <span className="ui-sr">
              {set.made} of {set.count}
            </span>
          </div>
        )}
        {set.state === 'ready' && set.folder && (
          <div className="datasets-folder">
            <span className="datasets-path" title={set.folder}>
              <bdi>{set.folder}</bdi>
            </span>
            <span className="ui-label">Images, masks and COCO boxes</span>
            <Info title="Next step">
              <p>Check reads every file again and says whether the set may be released.</p>
              <p>
                To see the labels in a labelling tool, load annotations/train.json as COCO; its
                image names are relative to this folder.
              </p>
            </Info>
          </div>
        )}
        <div className="datasets-actions">
          <Button kind="quiet" onClick={props.onChoices}>
            Choices
          </Button>
          {set.state === 'ready' && set.folder && (
            <Button disabled={check.isFetching} onClick={() => void check.refetch()}>
              {check.isFetching ? 'Checking…' : 'Check'}
            </Button>
          )}
          {set.state === 'ready' && set.quality === 'quick' && (
            <Button onClick={props.onFull}>Use Full</Button>
          )}
          {set.state === 'ready' && set.folder && (
            <Button kind="main" onClick={copy}>
              {copied ? 'Copied' : copied === false ? 'Not copied' : 'Copy folder path'}
            </Button>
          )}
          {finish && (
            <Button disabled={props.busy} onClick={props.onFinish}>
              Finish with {set.finishable}
            </Button>
          )}
          {working && (
            <Button disabled={props.busy || props.pausing} onClick={props.onPause}>
              {props.pausing ? 'Pausing…' : 'Pause'}
            </Button>
          )}
          {stopped &&
            (props.data ?? (
              <Button kind="main" disabled={props.busy || props.starting} onClick={props.onResume}>
                {props.starting ? 'Starting…' : 'Resume'}
              </Button>
            ))}
        </div>
        {set.state === 'ready' && <Checked check={check.data} error={check.error} />}
        {props.problem}
      </div>
      {open && <Image job={job} chip={open} layer={layer} onClose={() => setOpen(undefined)} />}
    </div>
  );
}
