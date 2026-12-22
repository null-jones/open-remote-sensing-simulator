import { useQuery } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Loading } from '../components/ui';
import { Info } from '../ui';
import { Controls, type Labels } from './Controls';
import { ImageCanvas, type Mark, type Tool } from './ImageCanvas';
import { format, unitLabel, zoomAt, type View } from './math';
import { Readings } from './Readings';
import { useDisplay, type Product } from './useDisplay';
import { useImages } from './useImages';
import { COLORS, useMaskAt, useSelections, useValueAt } from './useSelections';
import { classText, valueText } from './values';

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
  const state = useDisplay(slug, id, product);
  const { layer, wavelengths, shown } = state;
  const [labels, setLabels] = useState<Labels>({ name: '', band: 0, opacity: 0.55 });
  const images = useImages(slug, id, product, state, labels.name, labels.band);
  const picked = useSelections(slug, id, layer);
  const classes = useMaskAt(slug, id, images.mask, images.maskBand, picked.selections);

  const [view, setView] = useState<View | null>(null);
  const [tool, setTool] = useState<Tool>('inspect');
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const stageBox = useRef<HTMLDivElement>(null);

  // What is under the cursor: the value of a single plane, and the class of the mask shown.
  const plane = layer && layer.bands === null && !layer.is_label ? layer : undefined;
  const planeValue = useValueAt(slug, id, plane, hover);
  const maskValue = useValueAt(slug, id, images.mask, hover);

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

  const marks: Mark[] = picked.selections.map((s) => ({
    ...s,
    id: String(s.slot),
    label: String(s.slot + 1),
    color: COLORS[s.slot]!,
  }));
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
  const { sharp } = images;

  return (
    <div className="viewer">
      <Controls
        slug={slug}
        id={id}
        products={props.products}
        product={product}
        state={state}
        images={images}
        labels={labels}
        onLabels={(patch) => setLabels((l) => ({ ...l, ...patch }))}
        bandText={bandText}
      />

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
          <span className="muted hint">Click a pixel for its spectrum.</span>
          <span className="ui">
            <Info title="the pointer">
              <p>Shift-click adds a pixel. Dragging takes the mean of an area. Scrolling zooms.</p>
            </Info>
          </span>
        </div>
        <div className="stage-box" ref={stageBox}>
          <ImageCanvas
            image={size}
            picture={images.picture}
            overlay={images.overlay}
            opacity={labels.opacity}
            marks={marks}
            tool={tool}
            onSelect={picked.select}
            onHover={setHover}
            view={view}
            onView={setView}
          />
          {images.busy && (
            <div className="rendering" role="status">
              <span className="spinner" aria-hidden="true" />
              {images.picture ? (images.sharpening ? 'Sharpening…' : 'Updating…') : 'Rendering…'}
            </div>
          )}
          {images.error && (
            <div className="stage-error">
              <Failure
                title="The image could not be rendered."
                error={images.error}
                retry={images.retry}
              />
            </div>
          )}
        </div>
        <div className="status mono" aria-label="Image status">
          {!state.masksOnly && (
            <span data-testid="shown">
              {shown.length === 3
                ? `R ${bandText(shown[0]!)} · G ${bandText(shown[1]!)} · B ${bandText(shown[2]!)}`
                : layer.bands === null
                  ? layer.name
                  : bandText(shown[0]!)}
            </span>
          )}
          {sharp && sharp.stretch.length > 0 && (
            <span data-testid="stretch">
              {sharp.stretch.length === 1 ? 'black–white ' : 'ranges '}
              {sharp.stretch.map(([a, b]) => `${format(a, 3)}–${format(b, 3)}`).join(', ')}{' '}
              {unitLabel(layer.unit, layer.kind)}
              {state.picture && ' · as quicklook.png'}
              {sharp.widened && ' · widened past the noise'}
            </span>
          )}
          {images.picture && images.picture.downsample > 1 && (
            <span className="caution">shown at 1/{images.picture.downsample} resolution</span>
          )}
          {/* A float layer can hold NaN anywhere, declared or not. */}
          {(layer.nodata !== null || layer.dtype.startsWith('float')) && (
            <span className="nodata-key">
              <span className="hatch" aria-hidden="true" /> no data
            </span>
          )}
          <span className="spacer" />
          <span data-testid="cursor">
            {hover ? `row ${hover.row}, col ${hover.col}` : ''}
            {hover && plane && planeValue !== undefined
              ? ` · ${valueText(planeValue[0] ?? null, plane.unit, plane.kind)}`
              : ''}
            {hover && images.mask && maskValue !== undefined
              ? ` · ${classText(maskValue[images.maskBand ?? 0], images.legend.data)}`
              : ''}
          </span>
        </div>

        <Readings
          slug={slug}
          id={id}
          state={state}
          images={images}
          picked={picked}
          classes={classes}
        />
      </div>
    </div>
  );
}
