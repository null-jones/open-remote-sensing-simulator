/** Under the picture: the picked pixels' spectra, as curves and as numbers. */
import { useCallback, useState } from 'react';

import { describe } from '../components/ui';
import { Button, IconButton, Info, Segmented, icons } from '../ui';
import { toCsv } from '../viewer/csv';
import { format, nearestBand, threeDigits, unitLabel } from '../viewer/math';
import { SpectrumChart } from '../viewer/SpectrumChart';
import type { DisplayState, LayerInfo } from '../viewer/useDisplay';
import { selectionName, type useSelections } from '../viewer/useSelections';
import { valueText } from '../viewer/values';
import { PinMark } from './Shape';

const TITLES: Record<string, string> = {
  surface_reflectance: 'Reflectance',
  toa_reflectance: 'At-sensor reflectance',
  radiance: 'Radiance',
};

/** Up to this many bands each has a column of numbers; beyond it the curves say it all. */
const NUMBERED = 16;
/** Widths of the table's columns, pixels: what is left over goes to the values. */
const NAME_PX = 112;
/** Of a digit of a value, and the air beside a column's text. */
const DIGIT_PX = 6.5;
const AIR_PX = 10;
const LEAST_VALUE_PX = 40;
const REMOVE_PX = 30;

/** The width of the table's frame, as it is now. */
function useWidth() {
  const [width, setWidth] = useState(0);
  const ref = useCallback((element: HTMLDivElement | null) => {
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

export function Spectra(props: {
  slug: string;
  id: string;
  state: DisplayState;
  /** The layer the curves are read from: the picture's, or the surfaces' reflectance. */
  layer: LayerInfo;
  choices: readonly LayerInfo[];
  onLayer: (name: string) => void;
  picked: ReturnType<typeof useSelections>;
  current: number | undefined;
  onCurrent: (slot: number) => void;
  /** Still looking for the pixels to start with. */
  finding: boolean;
  /** The next tap on the picture adds a spot. */
  adding: boolean;
  onAdding: (adding: boolean) => void;
  /** Slots where enough of the spectrum was typed in, not measured. */
  approx: ReadonlySet<number>;
  /** What each pixel is under the labels shown, in words, or nothing. */
  chips: readonly string[];
  /** What each pin shows, in words. */
  names: readonly string[];
  /** What became of pixels picked on another picture. */
  note?: string;
}) {
  const { slug, id, state, layer, picked, current, approx } = props;
  const { selections, curves, waiting } = picked;
  const wavelengths = layer.wavelength_nm ?? [];
  const count = layer.bands ?? 1;
  const x = wavelengths.length ? wavelengths : Array.from({ length: count }, (_, i) => i);
  const spectral = layer.bands !== null && !state.masksOnly;
  const percent = layer.kind === 'reflectance' || layer.name === 'surface_reflectance';
  const scale = percent && layer.unit === '1' ? 100 : 1;
  const unit = scale === 100 ? '%' : unitLabel(layer.unit, layer.kind);
  const named = new Map(selections.map((s, i) => [s.slot, props.names[i]]));
  const shown = curves.map((c) => ({
    ...c,
    label: named.get(c.slot),
    approx: approx.has(c.slot),
    values: c.values.map((v) => (v === null ? null : v * scale)),
    std: c.std?.map((v) => (v === null ? null : v * scale)),
  }));
  // The bands of the picture and of the curves are matched by wavelength: they may be of two
  // layers, the picture radiance and the curves reflectance.
  const across = (band: number, from: number[] | null | undefined, to: number[]) =>
    from?.length && to.length ? nearestBand(to, from[band]!) : band;
  const same = layer.name === state.layer?.name;
  const bandsShown = same
    ? state.shown
    : state.shown.map((b) => across(b, state.layer?.wavelength_nm, wavelengths));
  const showBand = (band: number) => {
    const picture = state.layer;
    if (!picture?.bands) return;
    const grey = same ? band : across(band, wavelengths, picture.wavelength_nm ?? []);
    state.set({ mode: 'grey', grey });
  };
  const numbered = spectral && count <= NUMBERED;
  // Where the columns do not all fit, those in view are whole: a number cut short reads as
  // another number.
  const [frame, width] = useWidth();
  const written = (v: number | null) => (v === null ? '–' : threeDigits(v * scale));
  const longest = Math.max(
    0,
    ...curves.flatMap((c) => c.values.map((v) => written(v).length + (approx.has(c.slot) ? 1 : 0))),
  );
  const valuePx = Math.max(LEAST_VALUE_PX, Math.ceil(longest * DIGIT_PX) + AIR_PX);
  const free = width - NAME_PX - REMOVE_PX;
  const fits = Math.max(1, Math.floor(free / valuePx));
  const scrolls = numbered && free > 0 && count > fits;
  const title = TITLES[layer.name] ?? layer.name;
  // What the columns ask for, for the layout to give them as far as it can.
  const needs = NAME_PX + (numbered ? count * valuePx : 0) + REMOVE_PX;
  const download = () => {
    const text = toCsv(
      { name: wavelengths.length ? 'wavelength_nm' : 'band', values: x },
      layer.unit,
      curves,
    );
    const href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    const a = document.createElement('a');
    a.href = href;
    a.download = `${slug}-${id.replaceAll('~', '-').replace('.zarr', '')}-${layer.name}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  };
  const empty =
    spectral && curves.length > 0 && curves.every((c) => c.values.every((v) => v === null));

  return (
    <section
      className="look-spectra"
      aria-label="Spectra"
      style={{ '--table': `${needs + 2}px` } as React.CSSProperties}
    >
      <div className="look-spectra-head">
        {props.choices.length < 2 && <h2>{title}</h2>}
        <Info title={title}>
          <p>{layer.description}</p>
          <p>Unit: {unit}. Click a band in the chart to show it as the picture.</p>
        </Info>
        {props.choices.length > 1 && (
          <Segmented
            label="Curves of"
            value={layer.name}
            onChange={props.onLayer}
            options={props.choices.map((l) => ({ value: l.name, label: TITLES[l.name] ?? l.name }))}
          />
        )}
        {props.note && (
          <span className="look-caution" role="status">
            {props.note}
          </span>
        )}
        {waiting && (
          <span className="look-muted" role="status">
            Reading…
          </span>
        )}
        <span className="look-spacer" />
        <span className="look-actions">
          {selections.length > 0 && (
            <Button
              kind="quiet"
              pressed={props.adding}
              aria-label="Add a spot"
              title="Add a spot"
              onClick={() => props.onAdding(!props.adding)}
            >
              +
            </Button>
          )}
          {selections.length > 0 && !state.masksOnly && (
            <Button
              kind="quiet"
              aria-label="Export CSV"
              disabled={!curves.length || waiting}
              onClick={download}
            >
              CSV
            </Button>
          )}
          {selections.length > 0 && (
            <Button kind="quiet" onClick={picked.clear}>
              Clear
            </Button>
          )}
        </span>
      </div>
      {picked.refused && (
        <p className="look-caution" role="status">
          Eight is the most at once.
        </p>
      )}
      {picked.error != null && (
        <p className="look-bad" role="alert">
          {describe(picked.error)}
        </p>
      )}
      <div className="look-curves">
        {selections.length === 0 ? (
          <p className="look-muted" role={props.finding ? 'status' : undefined}>
            {props.finding
              ? 'Finding pixels…'
              : spectral
                ? 'Click a pixel to plot its spectrum.'
                : state.masksOnly
                  ? 'Click a pixel to read its class.'
                  : 'Click a pixel to read its value.'}
          </p>
        ) : empty ? (
          <p className="look-muted">There is no data here in any band.</p>
        ) : spectral && curves.length > 0 ? (
          <SpectrumChart
            x={x}
            xLabel={wavelengths.length ? 'nm' : 'Band'}
            unit={unit}
            curves={shown}
            shown={bandsShown}
            onBand={showBand}
          />
        ) : !spectral && !state.masksOnly ? (
          <ul className="look-value-list" aria-label="Values">
            {curves.map((c) => (
              <li key={c.id}>
                <span>{c.name}</span>
                <b>{valueText(c.values[0] ?? null, layer.unit, layer.kind)}</b>
                {c.std && c.values[0] !== null && (
                  <span className="look-muted">
                    ± {format(c.std[0], 2)} over {c.count?.[0]} px
                  </span>
                )}
              </li>
            ))}
          </ul>
        ) : null}
      </div>
      {selections.length > 0 && (
        // Where there is more to the side, the frame can be reached and scrolled by keyboard.
        <div
          className="look-table-scroll"
          ref={frame}
          data-more={scrolls || undefined}
          tabIndex={scrolls ? 0 : undefined}
        >
          <table
            className="look-table"
            aria-label="Picked pixels"
            style={
              scrolls ? { width: NAME_PX + count * (free / fits) + REMOVE_PX } : { minWidth: needs }
            }
          >
            {numbered && <caption>{unit}</caption>}
            <colgroup>
              <col style={numbered ? { width: NAME_PX } : undefined} />
              {numbered && x.map((w) => <col key={w} />)}
              <col style={{ width: REMOVE_PX }} />
            </colgroup>
            {numbered && (
              <thead>
                <tr>
                  <th scope="col" className="look-col-name">
                    <span className="ui-sr">Pixel</span>
                  </th>
                  {x.map((w) => (
                    <th scope="col" key={w}>
                      {format(w, 4)}
                    </th>
                  ))}
                  <th scope="col" className="look-col-end">
                    <span className="ui-sr">Remove</span>
                  </th>
                </tr>
              </thead>
            )}
            <tbody className="look-pins">
              {selections.map((s, i) => {
                const curve = curves.find((c) => c.slot === s.slot);
                const name = selectionName(s);
                const about = props.chips[i];
                return (
                  <tr
                    key={s.slot}
                    data-current={s.slot === current || undefined}
                    onClick={() => props.onCurrent(s.slot)}
                  >
                    <th scope="row" className="look-col-name">
                      <span className="ui-sr">{name}</span>
                      <button
                        type="button"
                        className="look-pin-row"
                        aria-pressed={s.slot === current}
                        aria-label={name}
                      >
                        <PinMark slot={s.slot} area={s.area} />
                        <span className="look-name" title={props.names[i]}>
                          {/* Without columns of numbers, the mark stands by the name. */}
                          {!numbered && approx.has(s.slot) && (
                            <span className="look-caution">≈ </span>
                          )}
                          {props.names[i]}
                        </span>
                      </button>
                      {about && (
                        <span className="look-chip" title={about}>
                          {about}
                        </span>
                      )}
                    </th>
                    {numbered &&
                      x.map((w, band) => {
                        const v = curve?.values[band];
                        return (
                          <td key={w}>
                            {v !== undefined && v !== null && approx.has(s.slot) && (
                              <span className="look-caution">≈</span>
                            )}
                            {v === undefined ? '' : written(v)}
                          </td>
                        );
                      })}
                    <td className="look-col-end">
                      <IconButton
                        label={`Remove ${name}`}
                        icon={<icons.CloseIcon />}
                        onClick={() => picked.remove(s.slot)}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
