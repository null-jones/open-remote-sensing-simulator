import { keepPreviousData, useQueries, useQuery } from '@tanstack/react-query';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { describe, Failure, Loading, projectHref } from '../components/ui';
import { navigate } from '../lib/router';
import { toCsv } from './csv';
import { ImageCanvas, type Mark, type Tool } from './ImageCanvas';
import { fetchImage, imageUrl } from './layers';
import { format, nearestBand, presetsFor, unitLabel, zoomAt, type Rect, type View } from './math';
import { DASHES, SpectrumChart, type Curve } from './SpectrumChart';

/** Okabe and Ito's colours, which stay apart under colour blindness. */
const COLORS = [
  '#e69f00',
  '#56b4e9',
  '#009e73',
  '#f0e442',
  '#cc79a7',
  '#d55e00',
  '#4d9fd6',
  '#999999',
];
const PREVIEW = 768;
const MAX_IMAGE = 8192;

interface Selection extends Rect {
  slot: number;
  area: boolean;
}

interface Display {
  layer?: string;
  mode?: 'grey' | 'rgb';
  grey?: number;
  rgb?: number[];
  low: number;
  high: number;
  gamma: number;
}

function useStored<T>(key: string, initial: T) {
  const [value, setValue] = useState<T>(() => {
    try {
      return { ...initial, ...(JSON.parse(sessionStorage.getItem(key) ?? '{}') as object) };
    } catch {
      return initial;
    }
  });
  useEffect(() => sessionStorage.setItem(key, JSON.stringify(value)), [key, value]);
  return [value, setValue] as const;
}

function useSettled<T>(value: T, ms: number): T {
  const [out, setOut] = useState(value);
  const text = JSON.stringify(value);
  useEffect(() => {
    const timer = setTimeout(() => setOut(JSON.parse(text) as T), ms);
    return () => clearTimeout(timer);
  }, [text, ms]);
  return out;
}

type Product = Schema<'ProductDetails'>;
type Summary = Schema<'ProductSummary'>;

export function Viewer(props: { slug: string; products: Summary[]; id: string }) {
  const details = useQuery({
    queryKey: ['product', props.slug, props.id],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products/{product_id}', {
          params: { path: { slug: props.slug, product_id: props.id } },
        }),
      ),
  });
  if (details.isPending)
    return (
      <div className="page">
        <Loading what="the image" />
      </div>
    );
  if (!details.data)
    return (
      <div className="page">
        <Failure error={details.error} retry={() => void details.refetch()} />
      </div>
    );
  return <Loaded {...props} product={details.data} />;
}

function Loaded(props: { slug: string; products: Summary[]; id: string; product: Product }) {
  const { slug, id, product } = props;
  const size = useMemo(
    () => ({ width: product.cols, height: product.rows }),
    [product.cols, product.rows],
  );
  const cubes = product.layers.filter((l) => !l.is_label);
  const labels = product.layers.filter((l) => l.is_label);
  const [display, setDisplay] = useStored<Display>(`orss.view.${slug}.${id}`, {
    low: 2,
    high: 98,
    gamma: 1,
  });
  const set = (patch: Partial<Display>) => setDisplay((d) => ({ ...d, ...patch }));

  const layer = cubes.find((l) => l.name === display.layer) ?? cubes[0];
  const wavelengths = useMemo(() => layer?.wavelength_nm ?? [], [layer]);
  const bandCount = layer?.bands ?? 1;
  const presets = useMemo(() => presetsFor(wavelengths), [wavelengths]);
  const mode = display.mode ?? (presets.length ? 'rgb' : 'grey');
  const within = (b: number) => Math.min(bandCount - 1, Math.max(0, b));
  const grey = within(display.grey ?? (wavelengths.length ? nearestBand(wavelengths, 860) : 0));
  const rgb = (display.rgb ?? presets[0]?.bands ?? [bandCount - 1, bandCount >> 1, 0]).map(within);
  const shown = mode === 'rgb' && bandCount >= 3 ? rgb : [grey];

  const [view, setView] = useState<View | null>(null);
  const [tool, setTool] = useState<Tool>('inspect');
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const [labelName, setLabelName] = useState('');
  const [labelBand, setLabelBand] = useState(0);
  const [opacity, setOpacity] = useState(0.55);
  const [selections, setSelections] = useState<Selection[]>([]);
  const stageBox = useRef<HTMLDivElement>(null);

  const query = useSettled(
    layer
      ? {
          layer: layer.name,
          band: layer.bands ? shown : undefined,
          p_low: display.low,
          p_high: display.high,
          gamma: display.gamma,
        }
      : null,
    180,
  );
  const full = Math.min(MAX_IMAGE, Math.max(product.rows, product.cols));
  const url = (maxDim: number) =>
    imageUrl(slug, id, query!.layer, 'image.png', {
      band: query!.band,
      p_low: query!.p_low,
      p_high: query!.p_high,
      gamma: query!.gamma,
      max_dim: maxDim,
    });
  const imageOptions = (maxDim: number, enabled: boolean) => ({
    queryKey: ['image', query && url(maxDim)],
    enabled: !!query && enabled,
    queryFn: ({ signal }: { signal: AbortSignal }) => fetchImage(url(maxDim), signal),
    staleTime: Infinity,
    gcTime: 30_000,
    placeholderData: keepPreviousData,
  });
  // A large image is shown small first, then at full resolution.
  const large = full > PREVIEW * 2;
  const preview = useQuery(imageOptions(PREVIEW, large));
  const sharp = useQuery(imageOptions(full, true));
  const sharpCurrent = sharp.data && !sharp.isPlaceholderData ? sharp.data : undefined;
  const previewCurrent =
    large && preview.data && !preview.isPlaceholderData ? preview.data : undefined;
  const picture = sharpCurrent ?? previewCurrent ?? sharp.data ?? preview.data;
  const busy = !sharpCurrent && !sharp.error;

  const label = labels.find((l) => l.name === labelName);
  const labelBandArg = label && label.shape.length === 3 ? labelBand : undefined;
  const overlay = useQuery({
    queryKey: ['labels', slug, id, labelName, labelBandArg],
    enabled: !!label,
    staleTime: Infinity,
    queryFn: ({ signal }) =>
      fetchImage(
        imageUrl(slug, id, labelName, 'labels.png', { band: labelBandArg, max_dim: full }),
        signal,
      ),
  });
  const legend = useQuery({
    queryKey: ['legend', slug, id, labelName, labelBandArg],
    enabled: !!label,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/legend', {
          params: {
            path: { slug, product_id: id, layer: labelName },
            query: { band: labelBandArg },
          },
        }),
      ),
  });

  const spectra = useQueries({
    queries: selections.map((s) => ({
      queryKey: ['spectrum', slug, id, layer?.name, s.area, s.row, s.col, s.rows, s.cols],
      enabled: !!layer?.bands,
      staleTime: Infinity,
      queryFn: async () => {
        const path = { slug, product_id: id, layer: layer!.name };
        if (!s.area) {
          const data = await unwrap(
            api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/pixel', {
              params: { path, query: { row: s.row, col: s.col } },
            }),
          );
          return { values: data.values, std: undefined, count: undefined };
        }
        const data = await unwrap(
          api.GET('/api/v1/projects/{slug}/products/{product_id}/layers/{layer}/region', {
            params: { path, query: { row: s.row, col: s.col, rows: s.rows, cols: s.cols } },
          }),
        );
        return { values: data.mean, std: data.std, count: data.count };
      },
    })),
  });

  const name = (s: Selection) =>
    s.area
      ? `area ${s.slot + 1}: rows ${s.row}–${s.row + s.rows - 1}, cols ${s.col}–${s.col + s.cols - 1}`
      : `pixel ${s.slot + 1}: row ${s.row}, col ${s.col}`;
  const marks: Mark[] = selections.map((s) => ({
    ...s,
    id: String(s.slot),
    label: String(s.slot + 1),
    color: COLORS[s.slot]!,
  }));
  const curves: Curve[] = selections.flatMap((s, i) => {
    const data = spectra[i]?.data;
    return data
      ? [
          {
            id: String(s.slot),
            name: name(s),
            color: `var(--series-${s.slot})`,
            slot: s.slot,
            ...data,
          },
        ]
      : [];
  });
  const waiting = spectra.some((s) => s.isLoading);
  const failed = spectra.find((s) => s.error)?.error;
  const x = wavelengths.length ? wavelengths : Array.from({ length: bandCount }, (_, i) => i);

  const select = useCallback((rect: Rect, area: boolean, add: boolean) => {
    setSelections((now) => {
      const kept = add ? now : [];
      let slot = 0;
      while (kept.some((s) => s.slot === slot)) slot += 1;
      if (slot >= COLORS.length) return kept;
      return [...kept, { ...rect, area, slot }];
    });
  }, []);

  const download = () => {
    const text = toCsv(
      { name: wavelengths.length ? 'wavelength_nm' : 'band', values: x },
      layer!.unit,
      curves.map((c, i) => ({
        name: c.name,
        values: c.values,
        std: c.std,
        count: spectra[i]?.data?.count,
      })),
    );
    const href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    const a = document.createElement('a');
    a.href = href;
    a.download = `${slug}-${id.replaceAll('~', '-').replace('.zarr', '')}-${layer!.name}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  };

  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return;
      if (event.key === 'h') setTool('pan');
      if (event.key === 'i') setTool('inspect');
    };
    window.addEventListener('keydown', keys);
    return () => window.removeEventListener('keydown', keys);
  }, []);

  if (!layer)
    return (
      <div className="page">
        <div className="notice">This product has no layer that can be shown as an image.</div>
      </div>
    );

  const bandText = (b: number) =>
    wavelengths.length ? `${format(wavelengths[b], 5)} nm` : `band ${b}`;
  const stageSize = () => {
    const box = stageBox.current!.getBoundingClientRect();
    return { width: box.width, height: box.height };
  };
  const zoom = (factor: number) => {
    const s = stageSize();
    if (view) setView(zoomAt(view, factor, s.width / 2, s.height / 2));
  };

  return (
    <div className="viewer">
      <aside className="controls" aria-label="Display">
        <label className="field">
          Image
          <select
            value={id}
            onChange={(e) => navigate(projectHref(slug, 'images', e.target.value))}
          >
            {props.products.map((p) => (
              <option key={p.product_id} value={p.product_id}>
                {p.path.replace('outputs/', '')}
                {p.partial ? ' (partial)' : ''}
                {p.problem ? ' (unreadable)' : ''}
              </option>
            ))}
          </select>
          <small>
            {product.cols} × {product.rows} px
          </small>
        </label>
        {product.partial && (
          <p className="notice">The job that wrote this did not succeed: it may be incomplete.</p>
        )}
        <label className="field">
          Layer
          <select value={layer.name} onChange={(e) => set({ layer: e.target.value })}>
            {cubes.map((l) => (
              <option key={l.name}>{l.name}</option>
            ))}
          </select>
          <small>
            {unitLabel(layer.unit)} · {bandCount} band{bandCount > 1 ? 's' : ''}
            {wavelengths.length > 1 &&
              ` · ${format(Math.min(...wavelengths), 4)}–${format(Math.max(...wavelengths), 4)} nm`}
          </small>
        </label>

        {layer.bands !== null && (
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

        <fieldset>
          <legend>Contrast</legend>
          {(
            [
              ['Black', 'low', 0, 49, 0.5, '%'],
              ['White', 'high', 51, 100, 0.5, '%'],
              ['Gamma', 'gamma', 0.4, 2.5, 0.05, ''],
            ] as const
          ).map(([title, key, min, max, step, suffix]) => (
            <label key={key} className="band">
              <span>{title}</span>
              <input
                type="range"
                min={min}
                max={max}
                step={step}
                value={display[key]}
                onChange={(e) => set({ [key]: Number(e.target.value) })}
              />
              <output className="mono">
                {display[key]}
                {suffix}
              </output>
            </label>
          ))}
          <button
            type="button"
            className="small"
            onClick={() => set({ low: 2, high: 98, gamma: 1 })}
          >
            Reset contrast
          </button>
        </fieldset>

        {labels.length > 0 && (
          <fieldset>
            <legend>Labels</legend>
            <select
              aria-label="Label layer"
              value={labelName}
              onChange={(e) => setLabelName(e.target.value)}
            >
              <option value="">None</option>
              {labels.map((l) => (
                <option key={l.name}>{l.name}</option>
              ))}
            </select>
            {label && (
              <>
                {label.shape.length === 3 && (
                  <label className="band">
                    <span>Band</span>
                    <input
                      type="number"
                      min={0}
                      max={label.shape[2]! - 1}
                      value={labelBand}
                      onChange={(e) => setLabelBand(Number(e.target.value))}
                    />
                  </label>
                )}
                <label className="band">
                  <span>Opacity</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(Number(e.target.value))}
                  />
                  <output className="mono">{Math.round(opacity * 100)}%</output>
                </label>
                {label.description && <p className="muted small">{label.description}</p>}
                {legend.error && <Failure error={legend.error} />}
                {overlay.error && <Failure error={overlay.error} />}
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

      <div className="workspace">
        <div className="toolbar compact">
          <div className="segmented" role="group" aria-label="Drag does">
            <button
              type="button"
              aria-pressed={tool === 'inspect'}
              onClick={() => setTool('inspect')}
              title="Click for a spectrum, drag for an area (I)"
            >
              Inspect
            </button>
            <button
              type="button"
              aria-pressed={tool === 'pan'}
              onClick={() => setTool('pan')}
              title="Drag to move the image (H). Holding Space does the same."
            >
              Pan
            </button>
          </div>
          <button type="button" onClick={() => setView(null)} title="Fit (0)">
            Fit
          </button>
          <button
            type="button"
            onClick={() => view && zoom(1 / view.scale)}
            title="One image pixel per screen pixel (1)"
          >
            1:1
          </button>
          <button type="button" onClick={() => zoom(0.8)} aria-label="Zoom out">
            −
          </button>
          <span className="mono zoom" aria-label="Zoom">
            {view ? `${Math.round(view.scale * 100)}%` : ''}
          </span>
          <button type="button" onClick={() => zoom(1.25)} aria-label="Zoom in">
            +
          </button>
          <span className="spacer" />
          <span className="muted hint">
            Click: spectrum · Shift-click: add · Drag: area mean · Scroll: zoom
          </span>
        </div>
        <div className="stage-box" ref={stageBox}>
          <ImageCanvas
            image={size}
            bitmap={picture?.bitmap}
            overlay={label ? overlay.data?.bitmap : undefined}
            opacity={opacity}
            marks={marks}
            tool={tool}
            onSelect={select}
            onHover={setHover}
            view={view}
            onView={setView}
          />
          {busy && (
            <div className="rendering" role="status">
              <span className="spinner" aria-hidden="true" />
              {picture ? (previewCurrent ? 'Sharpening…' : 'Updating…') : 'Rendering…'}
            </div>
          )}
          {sharp.error && (
            <div className="stage-error">
              <Failure
                title="The image could not be rendered."
                error={sharp.error}
                retry={() => void sharp.refetch()}
              />
            </div>
          )}
        </div>
        <div className="status mono" aria-label="Image status">
          <span data-testid="shown">
            {shown.length === 3
              ? `R ${bandText(shown[0]!)} · G ${bandText(shown[1]!)} · B ${bandText(shown[2]!)}`
              : bandText(shown[0]!)}
          </span>
          {sharpCurrent && sharpCurrent.stretch.length > 0 && (
            <span data-testid="stretch">
              {sharpCurrent.stretch.length === 1 ? 'black–white ' : 'ranges '}
              {sharpCurrent.stretch
                .map(([a, b]) => `${format(a, 3)}–${format(b, 3)}`)
                .join(', ')}{' '}
              {unitLabel(layer.unit)}
            </span>
          )}
          {sharpCurrent && sharpCurrent.downsample > 1 && (
            <span className="caution">shown at 1/{sharpCurrent.downsample} resolution</span>
          )}
          <span className="spacer" />
          <span data-testid="cursor">{hover ? `row ${hover.row}, col ${hover.col}` : ''}</span>
        </div>

        <section className="spectra" aria-label="Spectra">
          <header>
            <h2>Spectra</h2>
            <ul>
              {selections.map((s) => (
                <li key={s.slot}>
                  <svg width="26" height="8" aria-hidden="true">
                    <line
                      x1="0"
                      x2="26"
                      y1="4"
                      y2="4"
                      stroke={`var(--series-${s.slot})`}
                      strokeWidth="2.5"
                      strokeDasharray={DASHES[s.slot]}
                    />
                  </svg>
                  <span>{name(s)}</span>
                  <button
                    type="button"
                    className="ghost small"
                    aria-label={`Remove ${name(s)}`}
                    onClick={() => setSelections((now) => now.filter((o) => o.slot !== s.slot))}
                  >
                    ✕
                  </button>
                </li>
              ))}
            </ul>
            <span className="spacer" />
            {waiting && (
              <span className="muted" role="status">
                <span className="spinner" aria-hidden="true" /> Reading…
              </span>
            )}
            {selections.length > 0 && (
              <>
                <button
                  type="button"
                  className="small"
                  disabled={!curves.length || waiting}
                  onClick={download}
                >
                  Export CSV
                </button>
                <button type="button" className="small" onClick={() => setSelections([])}>
                  Clear
                </button>
              </>
            )}
          </header>
          {failed != null && (
            <p className="bad" role="alert">
              {describe(failed)}
            </p>
          )}
          {layer.bands === null ? (
            <p className="muted">This layer is a single plane: it has no spectrum.</p>
          ) : selections.length === 0 ? (
            <p className="muted placeholder">
              Click a pixel to plot its spectrum, or drag a rectangle for an area mean with its
              standard deviation.
            </p>
          ) : (
            <SpectrumChart
              x={x}
              xLabel={wavelengths.length ? 'Wavelength (nm)' : 'Band'}
              unit={layer.unit}
              curves={curves}
              shown={shown}
              onBand={(b) => set({ mode: 'grey', grey: b })}
            />
          )}
        </section>
      </div>
    </div>
  );
}
