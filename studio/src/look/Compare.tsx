/** Two pictures side by side: the same ground in view, the same pixels, one chart. */
import { useQuery } from '@tanstack/react-query';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { Failure, Loading, projectHref, when } from '../components/ui';
import { focusNext, useFocusNext } from '../lib/focusNext';
import { useJobs } from '../lib/jobs';
import { navigate } from '../lib/router';
import { runNames } from '../lib/runNames';
import { Button, IconButton, Segmented, Select, icons } from '../ui';
import { ImageCanvas, type Mark } from '../viewer/ImageCanvas';
import { nearestBand, unitLabel, type Rect } from '../viewer/math';
import { shapeOf } from '../viewer/shapes';
import { SpectrumChart, type Curve } from '../viewer/SpectrumChart';
import { useDisplay, type DisplayState, type Product } from '../viewer/useDisplay';
import { useImages } from '../viewer/useImages';
import {
  MAX_PINS,
  pinColor,
  selectionName,
  useReadings,
  type Selection,
} from '../viewer/useSelections';
import './look.css';
import { materialName, tellApart } from './names';
import { usePinFacts, useTyped } from './pins';
import {
  placeOf,
  recall,
  remember,
  selectionAt,
  spotOf,
  type Gaze,
  type Place,
  type Spot,
} from './place';
import { PinMark } from './Shape';
import { useLinked } from './useLinked';

type Summary = Schema<'ProductSummary'>;

/** The line of the second picture's curves. */
const SECOND = '6 4';

const detailsQuery = (slug: string, id: string) => ({
  queryKey: ['product', slug, id],
  queryFn: () =>
    unwrap(
      api.GET('/api/v1/projects/{slug}/products/{product_id}', {
        params: { path: { slug, product_id: id } },
      }),
    ),
});

export function Compare(props: { slug: string; products: Summary[]; a: string; b: string }) {
  const { slug, a, b } = props;
  const first = useQuery(detailsQuery(slug, a));
  const second = useQuery(detailsQuery(slug, b));
  if (first.isPending || second.isPending)
    return (
      <div className="page">
        <Loading what="the images" />
      </div>
    );
  if (!first.data || !second.data)
    return (
      <div className="page">
        <Failure
          error={first.error ?? second.error}
          retry={() => void Promise.all([first.refetch(), second.refetch()])}
        />
      </div>
    );
  return <Both key={`${a} ${b}`} {...props} first={first.data} second={second.data} />;
}

/** The second picture drawn with the first one's colours, where it has that layer. */
function follow(own: DisplayState, lead: DisplayState): DisplayState {
  if (!lead.layer || !own.layer) return own;
  const layer = own.layers.find((l) => l.name === lead.layer!.name) ?? own.layer;
  const to = layer.wavelength_nm ?? [];
  const from = lead.wavelengths;
  const across = (band: number) =>
    from.length && to.length
      ? nearestBand(to, from[band]!)
      : Math.min(band, (layer.bands ?? 1) - 1);
  const shown = lead.shown.map(across);
  return {
    ...own,
    layer,
    wavelengths: to,
    shown,
    mode: shown.length === 3 ? 'rgb' : 'grey',
    rgb: shown.length === 3 ? shown : own.rgb,
    display: lead.display,
    picture: undefined,
    gamma: lead.gamma,
  };
}

type Held = Spot & { key: string };

function Both(props: {
  slug: string;
  products: Summary[];
  a: string;
  b: string;
  first: Product;
  second: Product;
}) {
  const { slug, a, b, first, second, products } = props;
  useFocusNext('.compare [data-stage-heading]');
  const places = useMemo(() => [placeOf(first), placeOf(second)] as const, [first, second]);
  const [placeA, placeB] = places;
  const linked = placeA.key === placeB.key;

  const [from] = useState(() => {
    const found = recall(slug);
    return found?.key === placeA.key ? found : undefined;
  });
  // A spot belongs to the positions it was picked in: where A and B are not linked, each has
  // its own.
  const [spots, setSpots] = useState<Held[]>(
    () => from?.spots.map((s) => ({ ...s, key: from.key })) ?? [],
  );
  const [gaze, setGaze] = useState<Gaze | null>(from?.gaze ?? null);
  const [ownGaze, setOwnGaze] = useState<Gaze | null>(null);
  const [curvesOf, setCurvesOf] = useState(from?.curvesOf);
  const [shared, setShared] = useState(true);
  const [adding, setAdding] = useState(false);
  const byHand = useRef(!!from?.byHand);

  // With nothing picked before, the same three pixels as on Look.
  const picks = useQuery({
    queryKey: ['picks', slug, a],
    staleTime: Infinity,
    enabled: !from,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products/{product_id}/picks', {
          params: { path: { slug, product_id: a } },
        }),
      ),
  });
  const started = useRef(!!from);
  useEffect(() => {
    if (started.current || !picks.data) return;
    started.current = true;
    setSpots(
      picks.data.picks.map((p, slot) => ({
        ...spotOf({ row: p.row, col: p.col, rows: 1, cols: 1, slot, area: false }, placeA),
        key: placeA.key,
      })),
    );
  }, [picks.data, placeA]);
  useEffect(() => {
    if (!started.current && !spots.length) return;
    const ofA = spots.filter((s) => s.key === placeA.key);
    remember(slug, { key: placeA.key, spots: ofA, gaze, curvesOf, byHand: byHand.current });
  }, [slug, placeA, spots, gaze, curvesOf]);

  const selectionsA = useMemo(
    () => spots.flatMap((s) => (s.key === placeA.key ? (selectionAt(s, placeA) ?? []) : [])),
    [spots, placeA],
  );
  const selectionsB = useMemo(
    () => spots.flatMap((s) => (s.key === placeB.key ? (selectionAt(s, placeB) ?? []) : [])),
    [spots, placeB],
  );
  const pick = useCallback(
    (place: Place, rect: Rect, area: boolean, add: boolean) => {
      started.current = true;
      byHand.current = true;
      setSpots((now) => {
        // A plain click replaces the spots of the picture clicked, not the other one's own.
        const kept = add || adding ? now : now.filter((s) => s.key !== place.key);
        let slot = 0;
        while (kept.some((s) => s.slot === slot)) slot += 1;
        if (slot >= MAX_PINS) return kept;
        return [...kept, { ...spotOf({ ...rect, area, slot }, place), key: place.key }];
      });
      setAdding(false);
    },
    [adding],
  );

  const stateA = useDisplay(slug, a, first);
  const ownB = useDisplay(slug, b, second);
  const stateB = follow(ownB, stateA);
  const imagesA = useImages(slug, a, first, stateA, '', 0);
  const comparable =
    !!stateA.layer &&
    !!stateB.layer &&
    stateA.layer.name === stateB.layer.name &&
    stateA.layer.unit === stateB.layer.unit &&
    stateA.shown.length === stateB.shown.length;
  const limits = imagesA.sharp?.stretch;
  const fixed =
    !shared || !comparable
      ? undefined
      : limits && limits.every(([lo, hi]) => lo !== null && hi !== null)
        ? { lo: limits.map(([lo]) => lo!), hi: limits.map(([, hi]) => hi!) }
        : limits
          ? undefined
          : null;
  const imagesB = useImages(slug, b, second, stateB, '', 0, fixed);

  // As on Look: what the surfaces reflect, or else what the picture is drawn from.
  const has = (p: Product, n: string) => p.layers.some((l) => l.name === n && l.bands !== null);
  const choices = [...new Set(['surface_reflectance', stateA.layer?.name ?? 'radiance'])].filter(
    (n) => has(first, n) || has(second, n),
  );
  const quantity = curvesOf && choices.includes(curvesOf) ? curvesOf : choices[0];
  const layerA = first.layers.find((l) => l.name === quantity);
  const layerB = second.layers.find((l) => l.name === quantity);
  const readA = useReadings(slug, a, layerA, layerA ? selectionsA : []);
  const readB = useReadings(slug, b, layerB, layerB ? selectionsB : []);

  const any = layerA ?? layerB;
  const percent = any?.kind === 'reflectance' || quantity === 'surface_reflectance';
  const scale = percent && any?.unit === '1' ? 100 : 1;
  const unit = scale === 100 ? '%' : any ? unitLabel(any.unit, any.kind) : '';
  const wavelengths = any?.wavelength_nm ?? [];
  const x = wavelengths.length ? wavelengths : Array.from({ length: any?.bands ?? 1 }, (_, i) => i);
  const times = (values: (number | null)[]) => values.map((v) => (v === null ? null : v * scale));

  // Each spot once, read from A where A has it, else from B.
  const onlyB = useMemo(
    () => selectionsB.filter((s) => !selectionsA.some((t) => t.slot === s.slot)),
    [selectionsA, selectionsB],
  );
  const factsA = usePinFacts(slug, a, first.layers, undefined, {}, undefined, selectionsA);
  const factsB = usePinFacts(slug, b, second.layers, undefined, {}, undefined, onlyB);
  const pins = [...selectionsA, ...onlyB];
  const facts = [...factsA, ...factsB];
  const names = tellApart(
    pins.map((s, i) => {
      const material = facts[i]?.material;
      return s.area
        ? `Area ${s.slot + 1}`
        : material
          ? materialName(material)
          : `Pixel ${s.slot + 1}`;
    }),
    facts.map((f) => f.level),
  );
  const nameOf = new Map(pins.map((s, i) => [s.slot, names[i]!]));

  // As on Look: where much of a spot's spectrum was typed in, its values are estimates.
  const approxOf = (selections: Selection[], typed: (readonly string[])[]) =>
    new Set(selections.flatMap((s, i) => (typed[i]?.length ? [s.slot] : [])));
  const approxA = approxOf(selectionsA, useTyped(slug, a, selectionsA));
  const approxB = approxOf(selectionsB, useTyped(slug, b, selectionsB));

  const curves: Curve[] = [
    ...readA.curves.map((c) => ({ ...c, side: 'A', own: layerA?.wavelength_nm, dash: '' })),
    ...readB.curves.map((c) => ({ ...c, side: 'B', own: layerB?.wavelength_nm, dash: SECOND })),
  ].map(({ side, own, ...c }) => ({
    ...c,
    id: `${side}${c.id}`,
    name: `${side} ${c.name}`,
    label: `${side} ${nameOf.get(c.slot) ?? ''}`,
    x: own ?? undefined,
    approx: (side === 'A' ? approxA : approxB).has(c.slot),
    values: times(c.values),
    std: c.std && times(c.std),
    marked: true,
  }));

  const jobs = useJobs(slug).data?.jobs ?? [];
  const called = runNames(jobs, products);
  const readable = products.filter((p) => !p.problem);
  const options = readable.map((p) => ({
    value: p.product_id,
    label: called.get(p.product_id) ?? p.path,
  }));
  const go = (changed: 'A' | 'B', one: string, two: string) => {
    focusNext(`figure[aria-label="Picture ${changed}"] select`);
    navigate(`${projectHref(slug, 'images', one)}?with=${encodeURIComponent(two)}`);
  };

  const bandText = (band: number) =>
    wavelengths.length ? `${Math.round(wavelengths[band]!)} nm` : `band ${band}`;
  const preset = stateA.presets.find(
    (p) => stateA.mode === 'rgb' && p.bands.join() === stateA.rgb.join(),
  );

  const side = (
    letter: 'A' | 'B',
    id: string,
    state: DisplayState,
    images: typeof imagesA,
    place: Place,
    selections: Selection[],
    view: [Gaze | null, (g: Gaze | null) => void],
    other: string,
  ) => (
    <Side
      letter={letter}
      id={id}
      options={options.filter((o) => o.value !== other)}
      onChoose={(next) => (letter === 'A' ? go('A', next, b) : go('B', a, next))}
      made={readable.find((p) => p.product_id === id)}
      jobs={jobs}
      product={letter === 'A' ? first : second}
      images={images}
      marks={selections.map((s) => ({
        ...s,
        id: String(s.slot),
        label: String(s.slot + 1),
        color: pinColor(s.slot),
        shape: s.area ? ('square' as const) : shapeOf(s.slot),
      }))}
      place={place}
      gaze={view}
      onSelect={(rect, area, add) => pick(place, rect, area, add)}
      empty={!state.layer}
    />
  );

  return (
    <div className="compare ui">
      <header className="look-top">
        <h1 data-stage-heading tabIndex={-1}>
          Compare
        </h1>
        <div className="look-actions">
          {!stateA.masksOnly && stateA.presets.length > 1 && (
            <Segmented
              label="Colours"
              value={preset?.id ?? ''}
              onChange={(v) => {
                const p = stateA.presets.find((q) => q.id === v);
                if (p) stateA.set({ mode: 'rgb', rgb: p.bands });
              }}
              options={stateA.presets.slice(0, 3).map((p) => ({ value: p.id, label: p.label }))}
            />
          )}
          <Button
            pressed={shared && comparable}
            disabled={!comparable}
            onClick={() => setShared(!shared)}
          >
            Same stretch
          </Button>
          <Button onClick={() => setGaze(null)}>Fit</Button>
          <Button
            onClick={() => {
              focusNext('[data-compare]');
              navigate(projectHref(slug, 'images', a));
            }}
          >
            Done
          </Button>
        </div>
      </header>
      {!linked && (
        <p className="look-caution compare-note" role="status">
          {placeA.scene && placeB.scene && placeA.scene !== placeB.scene
            ? 'Different ground: not linked'
            : 'Not linked: ground position unknown'}
        </p>
      )}
      <div className="compare-sides">
        {side('A', a, stateA, imagesA, placeA, selectionsA, [gaze, setGaze], b)}
        {side(
          'B',
          b,
          stateB,
          imagesB,
          placeB,
          selectionsB,
          linked ? [gaze, setGaze] : [ownGaze, setOwnGaze],
          a,
        )}
      </div>
      <section className="compare-spectra" aria-label="Spectra">
        <div className="look-spectra-head">
          {choices.length > 1 && (
            <Segmented
              label="Curves of"
              value={quantity ?? ''}
              onChange={setCurvesOf}
              options={choices.map((n) => ({
                value: n,
                label: n === 'radiance' ? 'Radiance' : 'Reflectance',
              }))}
            />
          )}
          <span className="compare-key">
            <Line /> A
            <Line dash={SECOND} /> B
          </span>
          <span className="look-spacer" />
          <span className="look-actions">
            {spots.length > 0 && (
              <Button
                kind="quiet"
                pressed={adding}
                aria-label="Add a spot"
                onClick={() => setAdding(!adding)}
              >
                +
              </Button>
            )}
            {spots.length > 0 && (
              <Button
                kind="quiet"
                onClick={() => {
                  byHand.current = true;
                  setSpots([]);
                }}
              >
                Clear
              </Button>
            )}
          </span>
        </div>
        <div className="look-curves">
          {curves.length ? (
            <SpectrumChart
              x={x}
              xLabel={wavelengths.length ? 'nm' : 'Band'}
              unit={unit}
              curves={curves}
              shown={[]}
              onBand={() => undefined}
            />
          ) : (
            <p className="look-muted">
              {spots.length ? 'Reading…' : 'Click a pixel to plot its spectrum.'}
            </p>
          )}
        </div>
        <ul className="compare-pins" aria-label="Picked pixels">
          {pins.map((s, i) => (
            <li key={s.slot}>
              <span className="ui-sr">{selectionName(s)}</span>
              <PinMark slot={s.slot} area={s.area} />
              <span>
                {(approxA.has(s.slot) || approxB.has(s.slot)) && (
                  <span className="look-caution">≈ </span>
                )}
                {names[i]}
              </span>
              {linked && !selectionsB.some((t) => t.slot === s.slot) && (
                <span className="look-muted">not on B</span>
              )}
              <IconButton
                label={`Remove ${selectionName(s)}`}
                icon={<icons.CloseIcon />}
                onClick={() => {
                  byHand.current = true;
                  setSpots((now) => now.filter((o) => o.slot !== s.slot));
                }}
              />
            </li>
          ))}
        </ul>
        <span className="ui-sr" data-testid="bands">
          {stateA.shown.map(bandText).join(', ')}
        </span>
      </section>
    </div>
  );
}

const Line = ({ dash }: { dash?: string }) => (
  <svg width="28" height="8" aria-hidden="true">
    <line
      x1="0"
      y1="4"
      x2="28"
      y2="4"
      stroke="currentColor"
      strokeWidth="2"
      strokeDasharray={dash}
    />
  </svg>
);

function Side(props: {
  letter: 'A' | 'B';
  id: string;
  options: { value: string; label: string }[];
  onChoose: (id: string) => void;
  made: Summary | undefined;
  jobs: readonly Schema<'JobStatus'>[];
  product: Product;
  images: ReturnType<typeof useImages>;
  marks: Mark[];
  place: Place;
  gaze: [Gaze | null, (g: Gaze | null) => void];
  onSelect: (rect: Rect, area: boolean, add: boolean) => void;
  empty: boolean;
}) {
  const { letter, images, place } = props;
  const { view, onView, onSize, onFit, anchored } = useLinked(place, props.gaze[0], props.gaze[1]);
  const job = props.jobs.find(
    (j) => j.output_path && props.made?.path.startsWith(`${j.output_path}/`),
  );
  return (
    <figure className="compare-side" aria-label={`Picture ${letter}`}>
      <figcaption>
        <b>{letter}</b>
        <Select
          label={`Picture ${letter}`}
          hideLabel
          value={props.id}
          options={props.options}
          onChange={props.onChoose}
        />
        {job && <span className="look-muted">{when(job.submitted_utc)}</span>}
      </figcaption>
      <div className="look-stage" data-ui-picture>
        <ImageCanvas
          image={{ width: place.cols, height: place.rows }}
          picture={images.picture}
          overlay={undefined}
          opacity={0}
          marks={props.marks}
          tool="inspect"
          onSelect={props.onSelect}
          onHover={() => undefined}
          view={view}
          onView={onView}
          onSize={onSize}
          onFit={onFit}
          anchored={anchored}
        />
        {images.busy && (
          <div className="rendering" role="status">
            <span className="spinner" aria-hidden="true" />
            Rendering…
          </div>
        )}
        {images.error && (
          <div className="stage-error">
            <Failure title="Could not be drawn." error={images.error} retry={images.retry} />
          </div>
        )}
      </div>
    </figure>
  );
}
