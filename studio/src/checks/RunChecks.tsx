/** What a saved run will see: summary, geometry checks and the plan, before anything renders. */
import { ApiFailure } from '../api/client';
import { SimpleShapesNotice } from '../components/SimpleShapesNotice';
import { Failure, Link, Loading, projectHref } from '../components/ui';
import { useNeeded, useRunScene } from '../getdata/models';
import { SceneNotice } from '../getdata/SceneNotice';
import { PlanView } from './PlanView';
import { onlyModels, useRunReport, type Report } from './report';

const metres = (v: number) => `${Number(v.toPrecision(3))} m`;

export function RunChecks(props: {
  slug: string;
  name: string;
  /** Changes whenever any document of the project does. */
  stamp: string;
  dirty: boolean;
}) {
  const { slug, name } = props;
  const report = useRunReport(slug, name, props.stamp);
  const refused = report.error instanceof ApiFailure ? report.error.info.issues : [];
  // ``null`` once the check says there is no problem; ``undefined`` if it could not be made
  const problem = report.data && (report.data.materials_problem ?? null);
  const needed = useNeeded(slug, useRunScene(slug, name));
  const lacking = needed.lacking;

  return (
    <aside className="checks" aria-label="Run check">
      <div className="plan-tools">
        <h2>Before rendering</h2>
        <span className="spacer" />
        <button type="button" className="small" onClick={() => void report.refetch()}>
          Check again
        </button>
      </div>
      <SceneNotice
        problem={problem}
        checking={report.isPending || report.isPlaceholderData}
        needed={needed}
      />
      {report.data?.simple_shapes && <SimpleShapesNotice />}
      {!problem && !lacking && report.data && <CannotRun qualities={report.data.qualities} />}
      <p className="muted" role="status">
        {report.isFetching ? 'Checking…' : ''}
        {props.dirty && ' Unsaved edits are not checked: save to check them.'}
      </p>
      {report.isPending && <Loading what="the check" />}
      {report.error && !(lacking && onlyModels(report.error)) && (
        <>
          <Failure title="This run cannot be checked." error={report.error} />
          {refused.length > 0 && (
            <ul>
              {refused.map((i, n) => (
                <li key={n}>
                  <code>
                    {i.document} {i.path}
                  </code>{' '}
                  {i.message}
                </li>
              ))}
            </ul>
          )}
        </>
      )}
      {report.data && !report.error && <Found slug={slug} report={report.data} />}
    </aside>
  );
}

/** Which quality would not start, and why. */
function CannotRun({ qualities }: { qualities: Report['qualities'] }) {
  const refused = (['preview', 'full'] as const).filter((q) => !qualities[q].can_run);
  return refused.map((q) => (
    <p key={q}>
      <span className="caution" aria-hidden="true">
        !
      </span>{' '}
      {q === 'preview' ? 'A preview' : 'A full run'} cannot start: {qualities[q].reason}
    </p>
  ));
}

function Found({ slug, report }: { slug: string; report: Report }) {
  const { summary, problems, counts } = report;
  const scene = report.inputs.find((i) => i.kind === 'scene')?.name;
  const count = problems.length;
  // Missing models are said by the notice above, with the way to get them.
  const warnings = report.warnings.filter((w) => w.code !== 'missing_models');
  const alt =
    `Plan of the scene from above, north up: ${counts.total} objects` +
    (counts.in_view === null ? '' : `, ${counts.in_view} wholly in view`) +
    `, ${count === 0 ? 'no layout problems' : `${count} layout problem${count > 1 ? 's' : ''}`}. ` +
    (report.terrain ? `${report.terrain} ` : '') +
    'The full description is under "Check as text".' +
    report.notes
      .filter((n) => n.startsWith('water,'))
      .map((n) => ` The ${n}.`)
      .join('');

  return (
    <>
      <h3>
        {count === 0 ? 'Checked, no problems' : `${count} layout problem${count > 1 ? 's' : ''}`}
      </h3>
      <ul className="found" aria-label="Layout problems">
        {problems.map((p, n) => (
          <li key={n}>
            <p>
              <span className="caution" aria-hidden="true">
                !
              </span>{' '}
              {p.message}
            </p>
            {p.objects.length > 0 && (
              <Objects slug={slug} scene={scene} objects={p.objects} total={p.count} />
            )}
          </li>
        ))}
      </ul>
      {(counts.partly_in_view ?? 0) > 0 && (
        <section aria-label="Partly in view">
          <h3>{counts.partly_in_view} partly in view</h3>
          <Objects
            slug={slug}
            scene={scene}
            objects={report.partly_in_view}
            total={counts.partly_in_view!}
          />
        </section>
      )}
      {warnings.length > 0 && (
        <>
          <h3>Document warnings</h3>
          <ul aria-label="Document warnings">
            {warnings.map((w, n) => (
              <li key={n}>{w.message}</li>
            ))}
          </ul>
        </>
      )}
      {report.notes.length > 0 && (
        <ul className="muted" aria-label="Notes">
          {report.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
      <PlanView slug={slug} name={report.run} version={report.key} alt={alt} />
      <h3>Summary</h3>
      <dl aria-label="Summary">
        <dt>Image</dt>
        <dd>
          {summary.image.columns} × {summary.image.rows} px, {summary.bands.count} bands{' '}
          {Math.round(summary.bands.first_center_nm)}–{Math.round(summary.bands.last_center_nm)} nm
        </dd>
        <dt>Pixel on the ground</dt>
        <dd>{metres(summary.pixel.nadir_gsd_m)} at nadir</dd>
        <dt>Covered</dt>
        <dd>
          {summary.footprint
            ? `${metres(summary.footprint.east_range_m[1]! - summary.footprint.east_range_m[0]!)} east to west, ${metres(
                summary.footprint.north_range_m[1]! - summary.footprint.north_range_m[0]!,
              )} north to south`
            : 'unbounded: the horizon is in view'}
        </dd>
        <dt>View angle</dt>
        <dd>{summary.camera.view_zenith_deg}° from straight down</dd>
        <dt>Sun</dt>
        <dd>
          {summary.sun
            ? `${summary.sun.solar_zenith_deg}° from overhead, azimuth ${summary.sun.solar_azimuth_deg}°`
            : 'not known without a place'}
        </dd>
        <dt>Uses</dt>
        <dd>
          {report.inputs.map((i) =>
            i.name ? (
              <Link
                key={i.kind}
                className="chip"
                to={projectHref(slug, 'documents', i.kind, i.name)}
              >
                {i.kind} {i.name} r{i.revision}
              </Link>
            ) : (
              <span key={i.kind} className="chip">
                {i.kind} preset {i.reference}
              </span>
            ),
          )}
        </dd>
      </dl>
      <details>
        <summary>Check as text</summary>
        <pre className="log" tabIndex={0}>
          {report.text}
        </pre>
      </details>
    </>
  );
}

/** Named objects, each a link to where the scene document writes it. */
function Objects(props: {
  slug: string;
  scene: string | null | undefined;
  objects: Report['partly_in_view'];
  total: number;
}) {
  const { slug, scene, objects, total } = props;
  const list = objects ?? [];
  return (
    <p className="row">
      {list.map((o) =>
        scene && o.line != null ? (
          <Link
            key={o.id}
            className="chip"
            to={`${projectHref(slug, 'documents', 'scene', scene)}?line=${o.line}`}
            title={`Show ${o.id} in the scene, line ${o.line}`}
          >
            {o.id} <span className="muted">line {o.line}</span>
          </Link>
        ) : (
          <span key={o.id} className="chip">
            {o.id}
          </span>
        ),
      )}
      {total > list.length && <span className="muted">and {total - list.length} more</span>}
    </p>
  );
}
