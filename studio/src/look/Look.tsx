/** A finished picture: what it was made with, the picture itself, and a few pixels' spectra. */
import { useQuery } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Loading, projectHref, when } from '../components/ui';
import { jobOf, useJobs } from '../lib/jobs';
import { navigate } from '../lib/router';
import { runNames } from '../lib/runNames';
import { Button, Caveats, Info, Segmented, icons } from '../ui';
import { ImageCanvas, type Mark, type Tool } from '../viewer/ImageCanvas';
import { format, unitLabel, zoomAt } from '../viewer/math';
import { shapeOf } from '../viewer/shapes';
import { useDisplay, type Product } from '../viewer/useDisplay';
import { useImages } from '../viewer/useImages';
import { pinColor, useMaskAt, useSelections, useValueAt } from '../viewer/useSelections';
import { classText, valueText } from '../viewer/values';
import { caveatsOf, type KeyCaveat } from './caveats';
import { Display } from './Display';
import { Export } from './Export';
import { Labels, type Overlay } from './Labels';
import './look.css';
import { PinPanel } from './PinPanel';
import { placeOf, recall, remember, selectionAt, spotOf, type Gaze } from './place';
import { useLinked } from './useLinked';
import { useFocusNext } from '../lib/focusNext';
import { useStartPins, usePinFacts, useTyped } from './pins';
import { materialName, tellApart } from './names';
import { creditsOf, extraOf, settingsOf } from './record';
import { Credits } from './Credits';
import { Spectra } from './Spectra';

type Summary = Schema<'ProductSummary'>;

export function Look(props: {
  slug: string;
  products: Summary[];
  id: string;
  /** Called once the picture is on the screen. */
  onShown?: () => void;
}) {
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

function Loaded(props: {
  slug: string;
  products: Summary[];
  id: string;
  product: Product;
  onShown?: () => void;
}) {
  const { slug, id, product } = props;
  const size = useMemo(
    () => ({ width: product.cols, height: product.rows }),
    [product.cols, product.rows],
  );
  const state = useDisplay(slug, id, product);
  const { layer, wavelengths } = state;
  const [overlay, setOverlay] = useState<Overlay>({ name: '', band: 0, opacity: 0.55 });
  const images = useImages(slug, id, product, state, overlay.name, overlay.band);
  const shownNow = !!images.picture;
  const { onShown } = props;
  const told = useRef(false);
  useEffect(() => {
    if (!shownNow || told.current) return;
    told.current = true;
    onShown?.();
  }, [shownNow, onShown]);

  // Radiance is what the sensor sees; a person compares surfaces by their reflectance.
  const reflectance = product.layers.find((l) => l.name === 'surface_reflectance');
  // What the last picture left behind: the pixels, the part in view and the chart's quantity.
  const place = useMemo(() => placeOf(product), [product]);
  const [from] = useState(() => {
    const found = recall(slug);
    const same = found?.key === place.key;
    const spots = same ? found!.spots : [];
    const here = spots.flatMap((spot) => selectionAt(spot, place) ?? []);
    const lost = (found?.spots.length ?? 0) - here.length;
    return {
      here,
      /** Pixels that were picked have no place on this picture. */
      lost,
      byHand: !!found?.byHand,
      // Someone who cleared them all, on this ground, keeps it so.
      settled: same && lost === 0,
      curvesOf: found?.curvesOf,
      gaze: same ? found!.gaze : null,
      chosen: same ? found!.chosen : undefined,
    };
  });
  const [curvesOf, setCurvesOf] = useState<string | undefined>(from.curvesOf);
  const choices =
    layer?.name === 'radiance' && reflectance ? [reflectance, layer] : layer ? [layer] : [];
  const curveLayer = choices.find((l) => l.name === curvesOf) ?? choices[0];
  const picked = useSelections(slug, id, curveLayer, from.here);
  // The same, for what the person does: the pins a picture starts with are not theirs.
  const byHand = useRef(from.byHand);
  const theirs: typeof picked = {
    ...picked,
    select: (...what) => {
      byHand.current = true;
      picked.select(...what);
    },
    remove: (slot) => {
      byHand.current = true;
      picked.remove(slot);
    },
    clear: () => {
      byHand.current = true;
      picked.clear();
    },
  };

  const jobs = useJobs(slug).data?.jobs ?? [];
  const path = props.products.find((p) => p.product_id === id)?.path;
  const made = path ? jobOf(jobs, path) : undefined;
  const names = runNames(jobs, props.products);
  const result = useQuery({
    queryKey: ['job-result', made?.job_id],
    enabled: made?.state === 'succeeded',
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/jobs/{job_id}/result', { params: { path: { job_id: made!.job_id } } }),
      ),
  });
  const run = result.data?.result as
    { key_caveats?: KeyCaveat[]; key_warnings?: string[] } | undefined;
  const caveats = caveatsOf(run?.key_caveats, run?.key_warnings ?? [], product.partial);

  useFocusNext();
  const picks = useStartPins(slug, id, picked, from.settled);
  const facts = usePinFacts(
    slug,
    id,
    product.layers,
    picks.data?.label_layer,
    picks.data?.names ?? {},
    extraOf(product).labels?.abundance,
    picked.selections,
  );
  const [chosen, setChosen] = useState<number | undefined>(from.chosen);
  const newest = picked.selections.at(-1)?.slot;
  const before = useRef(0);
  useEffect(() => {
    // What has just been picked is what is looked at; the start pins begin at the first.
    if (picked.selections.length > before.current && before.current > 0) setChosen(newest);
    before.current = picked.selections.length;
  }, [picked.selections.length, newest]);
  const at = Math.max(
    0,
    picked.selections.findIndex((s) => s.slot === chosen),
  );
  const current = picked.selections[at];

  const classes = useMaskAt(slug, id, images.mask, images.maskBand, picked.selections);
  const chips = picked.selections.map((s, i) =>
    images.mask && !s.area ? classText(classes[i], images.legend.data) : '',
  );

  const typed = useTyped(slug, id, picked.selections);

  const [gaze, setGaze] = useState<Gaze | null>(from.gaze);
  const { view, onView, onSize, onFit, anchored } = useLinked(place, gaze, setGaze);
  const found = picks.data !== undefined || from.settled;
  useEffect(() => {
    // Until the first pixels are there, the last picture's stay remembered.
    if (!picked.selections.length && !found) return;
    remember(slug, {
      key: place.key,
      spots: picked.selections.map((s) => spotOf(s, place)),
      gaze,
      curvesOf,
      chosen,
      byHand: byHand.current,
    });
  }, [slug, place, picked.selections, found, gaze, curvesOf, chosen]);
  const [tool, setTool] = useState<Tool>('inspect');
  // The next tap adds a spot where it would have moved the one there is: a phone has no Shift.
  const [adding, setAdding] = useState(false);
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const [display, setDisplay] = useState(false);
  const stageBox = useRef<HTMLDivElement>(null);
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

  if (!layer || !curveLayer)
    return (
      <div className="page">
        <div className="notice">This product has no layer that can be shown as an image.</div>
      </div>
    );

  // Where enough of a pin's spectrum was typed in, its values are estimates, in every layer of
  // spectra: the service says how much that is.
  const approx = new Set(picked.selections.flatMap((s, i) => (typed[i]?.length ? [s.slot] : [])));
  const named = tellApart(
    picked.selections.map((s, i) => {
      const material = facts[i]?.material;
      if (s.area) return `Area ${s.slot + 1}`;
      return material ? materialName(material) : `Pixel ${s.slot + 1}`;
    }),
    facts.map((f) => f.level),
  );
  const marks: Mark[] = picked.selections.map((s) => ({
    ...s,
    id: String(s.slot),
    label: String(s.slot + 1),
    color: pinColor(s.slot),
    shape: s.area ? 'square' : shapeOf(s.slot),
  }));
  const bandText = (b: number) =>
    wavelengths.length ? `${format(wavelengths[b], 5)} nm` : `band ${b}`;
  const zoom = (factor: number) => {
    const box = stageBox.current!.getBoundingClientRect();
    if (view) onView(zoomAt(view, factor, box.width / 2, box.height / 2));
  };
  const { sharp } = images;
  const settings = settingsOf(product, made?.inputs);
  const pictures = props.products.map((p) => {
    const job = jobOf(jobs, p.path);
    const since = job ? ` (${when(job.submitted_utc)})` : '';
    return {
      value: p.product_id,
      label: `${names.get(p.product_id)}${since}${p.partial ? ' (partial)' : ''}${p.problem ? ' (unreadable)' : ''}`,
    };
  });
  // Another to set beside this one: the next older, else the newest of the others.
  const readable = props.products.filter((p) => !p.problem);
  const mine = readable.findIndex((p) => p.product_id === id);
  const other = readable.length > 1 ? readable[(mine + 1) % readable.length] : undefined;
  const shownText =
    state.shown.length === 3
      ? `R ${bandText(state.shown[0]!)} · G ${bandText(state.shown[1]!)} · B ${bandText(state.shown[2]!)}`
      : layer.bands === null
        ? layer.name
        : bandText(state.shown[0]!);
  const stretchText =
    sharp && sharp.stretch.length > 0
      ? [
          `${sharp.stretch.length === 1 ? 'black–white ' : 'ranges '}${sharp.stretch
            .map(([a, b]) => `${format(a, 3)}–${format(b, 3)}`)
            .join(', ')} ${unitLabel(layer.unit, layer.kind)}`,
          state.picture ? 'as quicklook.png' : '',
          sharp.widened ? 'widened past the noise' : '',
        ]
          .filter(Boolean)
          .join(' · ')
      : '';
  const preset = state.presets.find(
    (p) => state.mode === 'rgb' && p.bands.join() === state.rgb.join(),
  );

  return (
    <div className="look ui">
      <header className="look-top">
        <h1 className="ui-sr" data-stage-heading tabIndex={-1}>
          Look
        </h1>
        <div className="look-made">
          <p className="look-settings" data-testid="settings">
            {settings.map((text) => (
              <span key={text}>{text}</span>
            ))}
          </p>
          <Credits credits={creditsOf(product)} />
        </div>
        <div className="look-actions">
          {!state.masksOnly && state.presets.length > 1 && (
            <Segmented
              label="Colours"
              value={preset?.id ?? ''}
              onChange={(v) => {
                const p = state.presets.find((q) => q.id === v);
                if (p) state.set({ mode: 'rgb', rgb: p.bands });
              }}
              options={state.presets.slice(0, 3).map((p) => ({ value: p.id, label: p.label }))}
            />
          )}
          {other && (
            <Button
              data-compare
              onClick={() =>
                navigate(
                  `${projectHref(slug, 'images', id)}?with=${encodeURIComponent(other.product_id)}`,
                )
              }
            >
              Compare
            </Button>
          )}
          <Export
            slug={slug}
            id={id}
            look={
              state.masksOnly || !sharp || sharp.stretch.some(([a, b]) => a === null || b === null)
                ? null
                : {
                    layer: layer.name,
                    bands: layer.bands ? [...state.shown] : null,
                    lo: sharp.stretch.map(([a]) => a!),
                    hi: sharp.stretch.map(([, b]) => b!),
                    gamma: state.gamma,
                  }
            }
          />
        </div>
      </header>

      <div className="look-picture">
        <div className="look-stage" ref={stageBox} data-ui-picture>
          <ImageCanvas
            image={size}
            picture={images.picture}
            overlay={images.overlay}
            opacity={overlay.opacity}
            marks={marks}
            tool={tool}
            onSelect={(rect, area, add) => {
              theirs.select(rect, area, add || adding);
              setAdding(false);
            }}
            onHover={setHover}
            view={view}
            onView={onView}
            onSize={onSize}
            onFit={onFit}
            anchored={anchored}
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
        <div className="look-under" aria-label="Image status">
          <Button
            kind="quiet"
            pressed={tool === 'pan'}
            onClick={() => setTool(tool === 'pan' ? 'inspect' : 'pan')}
          >
            Pan
          </Button>
          <Button kind="quiet" onClick={onFit}>
            Fit
          </Button>
          <Button kind="quiet" onClick={() => view && zoom(1 / view.scale)}>
            1:1
          </Button>
          <Button kind="quiet" aria-label="Zoom out" onClick={() => zoom(0.8)}>
            −
          </Button>
          <span className="look-zoom" aria-label="Zoom">
            {view ? `${Math.round(view.scale * 100)}%` : ''}
          </span>
          <Button kind="quiet" aria-label="Zoom in" onClick={() => zoom(1.25)}>
            +
          </Button>
          {/* What the picture shows, told to those who cannot see it without opening the mark. */}
          <span className="ui-sr">
            {!state.masksOnly && <span data-testid="shown">{shownText}</span>}{' '}
            {stretchText && <span data-testid="stretch">{stretchText}</span>}
          </span>
          <Info title="this picture">
            <p>
              Click a pixel for its spectrum; to add one, press + by CSV first, or Shift-click.
              Dragging takes the mean of an area. Scroll to zoom. Keys: arrows move, Enter picks, 0
              fits, 1 is one to one, H pans.
            </p>
            {!state.masksOnly && <p>{shownText}</p>}
            {stretchText && <p>{stretchText}</p>}
            {/* A float layer can hold NaN anywhere, declared or not. */}
            {(layer.nodata !== null || layer.dtype.startsWith('float')) && (
              <p className="nodata-key">
                <span className="hatch" aria-hidden="true" /> no data
              </p>
            )}
          </Info>
          {images.picture && images.picture.downsample > 1 && (
            <span className="look-caution">shown at 1/{images.picture.downsample} resolution</span>
          )}
          <span className="look-spacer" />
          <span data-testid="cursor" className="look-cursor">
            {hover ? `row ${hover.row}, col ${hover.col}` : ''}
            {hover && plane && planeValue !== undefined
              ? ` · ${valueText(planeValue[0] ?? null, plane.unit, plane.kind)}`
              : ''}
            {hover && images.mask && maskValue !== undefined
              ? ` · ${classText(maskValue[images.maskBand ?? 0], images.legend.data)}`
              : ''}
          </span>
        </div>
      </div>

      <Spectra
        slug={slug}
        id={id}
        state={state}
        layer={curveLayer}
        choices={choices}
        onLayer={setCurvesOf}
        picked={theirs}
        current={current?.slot}
        onCurrent={setChosen}
        finding={picks.finding}
        adding={adding}
        onAdding={setAdding}
        approx={approx}
        // What says no more than the name is not said twice.
        chips={chips.map((c, i) => (c === named[i] || c === '…' ? '' : c))}
        names={named}
        note={
          from.lost > 0 && from.byHand
            ? `${from.lost} pixel${from.lost > 1 ? 's' : ''} not on this picture`
            : undefined
        }
      />

      <aside className="look-side" aria-label="Details">
        {current && (
          <PinPanel
            selection={current}
            name={named[at]!}
            facts={facts[at] ?? { shares: [] }}
            unmeasured={typed[at] ?? []}
            picture={images.picture}
          />
        )}
        <Labels
          state={state}
          images={images}
          overlay={overlay}
          onOverlay={(patch) => setOverlay((o) => ({ ...o, ...patch }))}
        />
        {caveats.length > 0 && (
          <section className="look-section look-caveats">
            <h2>Caveats</h2>
            <Caveats items={caveats} />
          </section>
        )}
        <section className="look-section">
          <button
            type="button"
            className="look-disclosure"
            aria-expanded={display}
            onClick={() => setDisplay((d) => !d)}
          >
            Display
            <icons.DownIcon />
          </button>
          {display && (
            <Display
              slug={slug}
              id={id}
              pictures={pictures}
              product={product}
              state={state}
              bandText={bandText}
            />
          )}
        </section>
      </aside>
    </div>
  );
}
