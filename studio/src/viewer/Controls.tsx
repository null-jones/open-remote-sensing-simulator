/** The panel beside the image: which product, layer and bands, how stretched, which labels. */
import { useQuery } from '@tanstack/react-query';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, projectHref, when } from '../components/ui';
import { jobOf, jobTitle, useJobs } from '../lib/jobs';
import { navigate } from '../lib/router';
import { Info } from '../ui';
import { format, unitLabel } from './math';
import type { DisplayState, Product } from './useDisplay';
import type { ImagesState } from './useImages';

export interface Labels {
  name: string;
  band: number;
  opacity: number;
}

export function Controls(props: {
  slug: string;
  id: string;
  products: Schema<'ProductSummary'>[];
  product: Product;
  state: DisplayState;
  images: ImagesState;
  labels: Labels;
  onLabels: (patch: Partial<Labels>) => void;
  bandText: (band: number) => string;
}) {
  const { slug, id, product, state, images, bandText } = props;
  const { display, set, layer, wavelengths, bandCount, presets, mode, rgb, shown } = state;
  const { mask, legend } = images;
  const jobs = useJobs(slug).data?.jobs ?? [];
  const path = props.products.find((p) => p.product_id === id)?.path;
  const made = path ? jobOf(jobs, path) : undefined;
  const result = useQuery({
    queryKey: ['job-result', made?.job_id],
    enabled: made?.state === 'succeeded',
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/jobs/{job_id}/result', { params: { path: { job_id: made!.job_id } } }),
      ),
  });
  const notes = (result.data?.result?.['key_warnings'] ?? []) as string[];
  const title = (p: Schema<'ProductSummary'>) => {
    const job = jobOf(jobs, p.path);
    return job ? `${jobTitle(job)} · ${when(job.submitted_utc)}` : p.path.replace('outputs/', '');
  };
  if (!layer) return null;

  return (
    <aside className="controls" aria-label="Display">
      <label className="field">
        Image
        <select value={id} onChange={(e) => navigate(projectHref(slug, 'images', e.target.value))}>
          {props.products.map((p) => (
            <option key={p.product_id} value={p.product_id}>
              {title(p)}
              {p.partial ? ' (partial)' : ''}
              {p.problem ? ' (unreadable)' : ''}
            </option>
          ))}
        </select>
        <small>
          {product.cols} × {product.rows} px
        </small>
      </label>
      {notes.length > 0 && (
        <details>
          <summary>Limits of this picture ({notes.length})</summary>
          <ul className="limits">
            {notes.map((n) => (
              <li key={n}>
                <details>
                  <summary>{n}</summary>
                  <p>{n}</p>
                </details>
              </li>
            ))}
          </ul>
        </details>
      )}
      {product.partial && (
        <p className="notice">The job that wrote this did not succeed: it may be incomplete.</p>
      )}
      <label className="field">
        Layer
        <select value={layer.name} onChange={(e) => set({ layer: e.target.value })}>
          {state.layers.map((l) => (
            <option key={l.name}>{l.name}</option>
          ))}
        </select>
      </label>
      <span className="ui">
        <Info title={`layer ${layer.name}`}>
          <p>
            {state.masksOnly ? 'classes' : unitLabel(layer.unit, layer.kind)}
            {layer.bands !== null && ` · ${bandCount} band${bandCount > 1 ? 's' : ''}`}
            {wavelengths.length > 1 &&
              ` · ${format(Math.min(...wavelengths), 4)}–${format(Math.max(...wavelengths), 4)} nm`}
          </p>
          <p>{layer.description}</p>
        </Info>
      </span>

      {layer.bands !== null && !state.masksOnly && (
        <fieldset>
          <legend>Bands</legend>
          {bandCount >= 3 && (
            <div className="segmented" role="group" aria-label="Colour mode">
              {(['rgb', 'grey'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={mode === m}
                  onClick={() => set({ mode: m })}
                >
                  {m === 'rgb' ? 'Colour' : 'Single band'}
                </button>
              ))}
            </div>
          )}
          {presets.length > 0 && (
            <div className="presets">
              {presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  aria-pressed={mode === 'rgb' && p.bands.join() === rgb.join()}
                  onClick={() => set({ mode: 'rgb', rgb: p.bands })}
                >
                  {p.label}
                </button>
              ))}
            </div>
          )}
          {shown.map((b, i) => {
            const channel = shown.length === 3 ? ['Red', 'Green', 'Blue'][i]! : 'Band';
            return (
              <label key={channel} className="band">
                <span>{channel}</span>
                <input
                  type="range"
                  min={0}
                  max={bandCount - 1}
                  value={b}
                  aria-valuetext={bandText(b)}
                  onChange={(e) => {
                    const next = Number(e.target.value);
                    if (shown.length === 1) set({ grey: next });
                    else set({ rgb: rgb.map((v, j) => (j === i ? next : v)) });
                  }}
                />
                <output className="mono">{bandText(b)}</output>
              </label>
            );
          })}
        </fieldset>
      )}

      {!state.masksOnly && (
        <fieldset>
          <legend>Contrast</legend>
          {(
            [
              ['Black', 'low', 0, 49, 0.5],
              ['White', 'high', 51, 100, 0.5],
              ['Gamma', 'gamma', 0.4, 2.5, 0.05],
            ] as const
          ).map(([title, key, min, max, step]) => (
            <label key={key} className="band">
              <span>{title}</span>
              <input
                type="range"
                min={min}
                max={max}
                step={step}
                value={
                  key === 'gamma'
                    ? state.gamma
                    : state.picture
                      ? key === 'low'
                        ? 0
                        : 100
                      : display[key]
                }
                onChange={(e) =>
                  set(
                    key === 'gamma'
                      ? { gamma: Number(e.target.value) }
                      : { contrast: 'own', gamma: state.gamma, [key]: Number(e.target.value) },
                  )
                }
              />
              <output className="mono">
                {key === 'gamma'
                  ? state.gamma
                  : state.picture
                    ? key === 'low'
                      ? '0'
                      : `refl. ${format(state.picture.white, 3)}`
                    : `${display[key]}%`}
              </output>
            </label>
          ))}
          <button
            type="button"
            className="small"
            onClick={() => set({ low: 2, high: 98, gamma: undefined, contrast: undefined })}
          >
            Reset contrast
          </button>
        </fieldset>
      )}

      {(state.labels.length > 0 || state.masksOnly) && (
        <fieldset>
          <legend>{state.masksOnly ? 'Classes' : 'Labels'}</legend>
          {!state.masksOnly && (
            <select
              aria-label="Label layer"
              value={props.labels.name}
              onChange={(e) => props.onLabels({ name: e.target.value })}
            >
              <option value="">None</option>
              {state.labels.map((l) => (
                <option key={l.name}>{l.name}</option>
              ))}
            </select>
          )}
          {mask && (
            <>
              {mask.shape.length === 3 && (
                <label className="band">
                  <span>Band</span>
                  <input
                    type="number"
                    min={0}
                    max={mask.shape[2]! - 1}
                    value={props.labels.band}
                    onChange={(e) => props.onLabels({ band: Number(e.target.value) })}
                  />
                </label>
              )}
              {!state.masksOnly && (
                <label className="band">
                  <span>Opacity</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={props.labels.opacity}
                    onChange={(e) => props.onLabels({ opacity: Number(e.target.value) })}
                  />
                  <output className="mono">{Math.round(props.labels.opacity * 100)}%</output>
                </label>
              )}
              {mask.description && <p className="muted small">{mask.description}</p>}
              {legend.error && <Failure error={legend.error} />}
              {images.overlayError && <Failure error={images.overlayError} />}
              <ul className="legend" aria-label="Legend">
                {legend.data?.classes.map((c) => (
                  <li key={c.value}>
                    <span className="swatch" style={{ background: c.color }} />
                    <span className="mono ellipsis" title={c.name ?? undefined}>
                      {c.value}
                      {c.name && ` ${c.name}`}
                    </span>
                    <span className="muted">{c.pixel_count.toLocaleString()} px</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </fieldset>
      )}
    </aside>
  );
}
