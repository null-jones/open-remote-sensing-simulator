/** What a saved run will see: summary, geometry checks and the plan, before anything renders. */
import { keepPreviousData, useMutation, useQuery } from '@tanstack/react-query';

import { api, ApiFailure, unwrap } from '../api/client';
import { MaterialsNotice } from '../components/MaterialsNotice';
import { Failure, Link, Loading, projectHref } from '../components/ui';
import { navigate } from '../lib/router';
import { PlanView } from './PlanView';

const fetchReport = (slug: string, name: string) =>
  unwrap(
    api.GET('/api/v1/projects/{slug}/runs/{name}/check', { params: { path: { slug, name } } }),
  );
type Report = Awaited<ReturnType<typeof fetchReport>>;

const metres = (v: number) => `${Number(v.toPrecision(3))} m`;

export function RunChecks(props: {
  slug: string;
  name: string;
  /** Changes whenever any document of the project does. */
  stamp: string;
  dirty: boolean;
}) {
  const { slug, name } = props;
  const report = useQuery({
    queryKey: ['run-check', slug, name, props.stamp],
    placeholderData: keepPreviousData,
    queryFn: () => fetchReport(slug, name),
  });
  const refused = report.error instanceof ApiFailure ? report.error.info.issues : [];
  const simulate = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug } },
          body: {
            operation: 'render.run',
            parameters: { preview: true },
            run_name: name,
            inputs: [],
          },
        }),
      ),
    onSuccess: (job) => navigate(projectHref(slug, 'runs', job.job_id)),
  });
  const problem = report.data?.materials_problem;

  return (
    <aside className="checks" aria-label="Run check">
      <div className="plan-tools">
        <h2>Before rendering</h2>
        <span className="spacer" />
        <button type="button" className="small" onClick={() => void report.refetch()}>
          Check again
        </button>
        <button
          type="button"
          className="small primary"
          title="Start a preview simulation of the saved run"
          disabled={
            !report.data || !!report.error || props.dirty || !!problem || simulate.isPending
          }
          onClick={() => simulate.mutate()}
        >
          Simulate
        </button>
      </div>
      {problem && <MaterialsNotice problem={problem} />}
      {simulate.error && <Failure title="Not started." error={simulate.error} />}
      <p className="muted" role="status">
        {report.isFetching
          ? 'Checking…'
          : report.data && !report.error
            ? `Saved revision ${report.data.revision} checked.`
            : ''}
        {props.dirty && ' Unsaved edits are not checked: save to check them.'}
      </p>
      {report.isPending && <Loading what="the check" />}
      {report.error && (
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

function Found({ slug, report }: { slug: string; report: Report }) {
  const { summary, problems, counts } = report;
  const scene = report.inputs.find((i) => i.kind === 'scene')?.name;
  const count = problems.length;
  const alt =
    `Plan of the scene from above, north up: ${counts.total} objects` +
    (counts.in_view === null ? '' : `, ${counts.in_view} wholly in view`) +
    `, ${count === 0 ? 'no layout problems' : `${count} layout problem${count > 1 ? 's' : ''}`}. ` +
    'The full description is under "Check as text".';

  return (
    <>
      <h3>
        {count === 0 ? 'No layout problems' : `${count} layout problem${count > 1 ? 's' : ''}`}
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
      {report.warnings.length > 0 && (
        <>
          <h3>Document warnings</h3>
          <ul aria-label="Document warnings">
            {report.warnings.map((w, n) => (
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
