/** Get the picture and its numbers out: files other software opens, saved by the browser. */
import { useMutation, useQuery } from '@tanstack/react-query';

import { useEffect, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Loading } from '../components/ui';
import { useOnce } from '../lib/once';
import { megabytes } from '../getdata/data';
import { Button, Dialog, Info, Segmented, Select } from '../ui';

type Offer = Schema<'ExportOffer'>;
type Result = Schema<'ExportResult'>;
type Look = Schema<'PictureLook'>;

const RUNNING = ['queued', 'starting', 'running'];

const fileSize = (bytes: number) =>
  bytes < 1e9 ? megabytes(bytes) : `${(bytes / 1e9).toFixed(1)} GB`;

/** The browser runs on the computer whose folders are shown, so it names the file browser. */
const fileBrowser = () =>
  navigator.platform.startsWith('Mac')
    ? 'Finder'
    : navigator.platform.startsWith('Win')
      ? 'Explorer'
      : 'Files';

const downloadHref = (slug: string, id: string) =>
  `/api/v1/projects/${encodeURIComponent(slug)}/exports/${encodeURIComponent(id)}/download`;

export function Export(props: {
  slug: string;
  id: string;
  /** The picture as it is on screen. */
  look: Look | null;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button onClick={() => setOpen(true)}>Export</Button>
      {open && <ExportDialog {...props} onClose={() => setOpen(false)} />}
    </>
  );
}

function ExportDialog(props: { slug: string; id: string; look: Look | null; onClose: () => void }) {
  const { slug, id, onClose } = props;
  const path = { slug, product_id: id };
  const offer = useQuery({
    queryKey: ['export', slug, id],
    queryFn: () =>
      unwrap(api.GET('/api/v1/projects/{slug}/products/{product_id}/export', { params: { path } })),
  });
  if (!offer.data)
    return (
      <Dialog title="Export" onClose={onClose}>
        {offer.isError ? <Failure error={offer.error} /> : <Loading what="the sizes" />}
      </Dialog>
    );
  return <Choices {...props} offer={offer.data} />;
}

function Choices(props: {
  slug: string;
  id: string;
  look: Look | null;
  offer: Offer;
  onClose: () => void;
}) {
  const { slug, id, offer, onClose } = props;
  const cubes = offer.cubes;
  const [layer, setLayer] = useState(cubes[0]?.layer ?? '');
  const [values, setValues] = useState(cubes.length > 0);
  const [format, setFormat] = useState<'geotiff' | 'envi'>('geotiff');
  const [interleave, setInterleave] = useState<'bil' | 'bsq'>('bil');
  const [labels, setLabels] = useState(false);
  const [picture, setPicture] = useState(false);
  const [others, setOthers] = useState<string[]>([]);
  const otherBytes = offer.other_layers
    .filter((o) => others.includes(o.layer))
    .reduce((sum, o) => sum + o.bytes, 0);
  const cube = cubes.find((c) => c.layer === layer);
  const bytes =
    (values ? (cube?.bytes ?? 0) : 0) +
    (labels ? offer.label_bytes : 0) +
    (picture ? offer.picture_bytes : 0) +
    otherBytes;

  // Cancel may be pressed before the server has said which job it started.
  const cancelled = useRef(false);
  const cancel = (job: string) =>
    api.POST('/api/v1/jobs/{job_id}/cancel', { params: { path: { job_id: job } } });
  const once = useOnce();
  const made = useMutation({
    onSettled: once.done,
    mutationFn: async () => {
      cancelled.current = false;
      const started = await unwrap(
        api.POST('/api/v1/projects/{slug}/products/{product_id}/export', {
          params: { path: { slug, product_id: id } },
          body: {
            format,
            layer: values ? layer : null,
            interleave,
            labels,
            picture,
            look: picture ? props.look : null,
            other_layers: others,
          },
        }),
      );
      if (cancelled.current && started.job_id) void cancel(started.job_id);
      return started;
    },
  });
  const jobId = made.data?.job_id ?? undefined;
  const job = useQuery({
    queryKey: ['export-job', jobId],
    enabled: !!jobId,
    queryFn: () =>
      unwrap(api.GET('/api/v1/jobs/{job_id}', { params: { path: { job_id: jobId! } } })),
    refetchInterval: (query) =>
      !query.state.data || RUNNING.includes(query.state.data.state) ? 400 : false,
  });
  const finished = useQuery({
    queryKey: ['export-result', jobId],
    enabled: job.data?.state === 'succeeded',
    queryFn: () =>
      unwrap(api.GET('/api/v1/jobs/{job_id}/result', { params: { path: { job_id: jobId! } } })),
  });
  const result: Result | undefined =
    made.data?.result ?? (finished.data?.result as Result | undefined);
  const state = job.data?.state;
  const ended = !!state && !RUNNING.includes(state) && state !== 'succeeded';
  const running = made.isPending || (!!jobId && !result && !ended && !finished.isError);

  // Closing while the files are being written stops it: nothing half-written is kept.
  const stop = () => {
    cancelled.current = true;
    if (jobId && running) void cancel(jobId);
    onClose();
  };

  // The download starts by itself; the link stays for another try.
  const exportId = result?.export_id;
  useEffect(() => {
    if (!exportId) return;
    const link = document.createElement('a');
    link.href = downloadHref(slug, exportId);
    link.download = '';
    link.click();
  }, [slug, exportId]);

  const show = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST('/api/v1/projects/{slug}/exports/{export_id}/show', {
          params: { path: { slug, export_id: exportId! } },
        }),
      ),
  });
  const error =
    made.error ??
    show.error ??
    finished.error ??
    (job.isError ? job.error : null) ??
    (state === 'failed'
      ? new Error(job.data?.error?.message)
      : ended
        ? new Error('The export was stopped before it finished.')
        : null);

  return (
    <Dialog
      title="Export"
      onClose={stop}
      actions={
        result ? (
          <>
            {offer.can_show && (
              <Button onClick={() => show.mutate()}>Show in {fileBrowser()}</Button>
            )}
            <Button kind="main" data-autofocus onClick={onClose}>
              Done
            </Button>
          </>
        ) : (
          <>
            <Button onClick={stop}>Cancel</Button>
            <Button
              kind="main"
              data-autofocus
              disabled={running || bytes === 0}
              onClick={() => once.start(() => made.mutate())}
            >
              Save files
            </Button>
          </>
        )
      }
    >
      {result ? (
        <div role="status">
          <p>
            Saved in the project folder, under {result.path}. Your browser downloads{' '}
            {result.download_name}
            {result.files.length > 1 ? ', a zip with all the files' : ''}.
          </p>
          <ul className="export-files">
            {result.files.map((f) => (
              <li key={f.name}>
                <span>{f.name}</span> <span>{fileSize(f.bytes)}</span>
              </li>
            ))}
          </ul>
          <div className="ui-row">
            <a href={downloadHref(slug, result.export_id)} download>
              Download again
            </a>
            {result.notes.length > 0 && (
              <Info title="These files">
                {result.notes.map((n) => (
                  <p key={n}>{n}</p>
                ))}
              </Info>
            )}
          </div>
        </div>
      ) : (
        <fieldset className="export-choices" disabled={running}>
          <legend className="ui-sr">What to save</legend>
          {cubes.length > 0 && (
            <>
              <label className="export-row">
                <input
                  type="checkbox"
                  checked={values}
                  onChange={(e) => setValues(e.target.checked)}
                />
                Values
              </label>
              {values && (
                <div className="export-more">
                  <Segmented
                    label="Format"
                    value={format}
                    onChange={setFormat}
                    options={[
                      { value: 'geotiff', label: 'GeoTIFF' },
                      { value: 'envi', label: 'ENVI' },
                    ]}
                  />
                  {cubes.length > 1 && (
                    <Select
                      label="Layer"
                      value={layer}
                      onChange={setLayer}
                      options={cubes.map((c) => ({ value: c.layer, label: c.layer }))}
                    />
                  )}
                  {format === 'envi' && (
                    <Segmented
                      label="Band order"
                      value={interleave}
                      onChange={setInterleave}
                      options={[
                        { value: 'bil', label: 'BIL' },
                        { value: 'bsq', label: 'BSQ' },
                      ]}
                    />
                  )}
                </div>
              )}
            </>
          )}
          {offer.label_layers.length > 0 && (
            <label className="export-row">
              <input
                type="checkbox"
                checked={labels}
                onChange={(e) => setLabels(e.target.checked)}
              />
              Labels
            </label>
          )}
          <label className="export-row">
            <input
              type="checkbox"
              checked={picture}
              onChange={(e) => setPicture(e.target.checked)}
            />
            Picture (PNG)
          </label>
          {offer.other_layers.length > 0 && (
            <details className="export-others">
              <summary>More layers</summary>
              <div className="export-more">
                {offer.other_layers.map((o) => (
                  <label className="export-row" key={o.layer}>
                    <input
                      type="checkbox"
                      checked={others.includes(o.layer)}
                      onChange={(e) =>
                        setOthers((now) =>
                          e.target.checked
                            ? [...now, o.layer]
                            : now.filter((name) => name !== o.layer),
                        )
                      }
                    />
                    {o.layer}
                  </label>
                ))}
              </div>
            </details>
          )}
          <div className="ui-row">
            <span data-testid="export-size">{bytes > 0 ? `Up to ${fileSize(bytes)}` : ''}</span>
            <Info title="The files">
              <p>
                The values are those of the simulation, unchanged, with the wavelength of each band.
              </p>
              <p>
                {offer.georeferenced
                  ? 'The scene has a place on the map, so the files are placed there.'
                  : `No place on the map, so the files have no position. ${offer.ground}`}
              </p>
              <p>Labels and the other layers are one GeoTIFF each.</p>
            </Info>
          </div>
        </fieldset>
      )}
      {running && !!jobId && (
        <div
          role="progressbar"
          aria-label="Writing the files"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.floor((job.data?.progress.fraction ?? 0) * 100)}
          className="export-progress"
        >
          <i style={{ width: `${(job.data?.progress.fraction ?? 0) * 100}%` }} />
        </div>
      )}
      {error && <Failure title="The files could not be written." error={error} />}
    </Dialog>
  );
}
