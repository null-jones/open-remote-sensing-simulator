/** Under the picture: the picked pixels' spectra, as curves and as numbers. */
import { describe } from '../components/ui';
import { Button, IconButton, Info, Segmented, icons } from '../ui';
import { toCsv } from '../viewer/csv';
import { format, unitLabel } from '../viewer/math';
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
  /** Slots whose material's spectrum was typed in, not measured. */
  approx: ReadonlySet<number>;
  /** The class of each pixel under the labels shown, or nothing. */
  chips: readonly string[];
  /** What each pin shows, in words. */
  names: readonly string[];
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
  const shown = curves.map((c) => ({
    ...c,
    values: c.values.map((v) => (v === null ? null : v * scale)),
    std: c.std?.map((v) => (v === null ? null : v * scale)),
  }));
  const bandsShown = layer.name === state.layer?.name ? state.shown : [];
  const title = TITLES[layer.name] ?? layer.name;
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
    <section className="look-spectra" aria-label="Spectra">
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
        {waiting && (
          <span className="look-muted" role="status">
            Reading…
          </span>
        )}
        <span className="look-spacer" />
        <span className="look-actions">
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
          <p className="look-muted">
            {spectral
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
            onBand={(b) => {
              if (layer.name === state.layer?.name) state.set({ mode: 'grey', grey: b });
            }}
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
      {spectral && count <= 8 && selections.length > 0 && (
        <div className="look-bands" aria-hidden="true">
          <span className="look-muted look-unit">{unit}</span>
          <span className="look-name" />
          <span className="look-values">
            {x.map((w) => (
              <span key={w}>{format(w, 4)}</span>
            ))}
          </span>
        </div>
      )}
      <ul className="look-pins" aria-label="Picked pixels">
        {selections.map((s, i) => {
          const curve = curves.find((c) => c.slot === s.slot);
          const name = selectionName(s);
          return (
            <li key={s.slot} data-current={s.slot === current || undefined}>
              <span className="ui-sr">{name}</span>
              <button
                type="button"
                className="look-pin-row"
                aria-pressed={s.slot === current}
                aria-label={name}
                onClick={() => props.onCurrent(s.slot)}
              >
                <PinMark slot={s.slot} area={s.area} />
                <span className="look-name" title={props.names[i]}>
                  {/* With too many bands for numbers, the mark stands by the name. */}
                  {count > 8 && approx.has(s.slot) && <span className="look-caution">≈ </span>}
                  {props.names[i]}
                </span>
                <span className="look-values">
                  {curve &&
                    (spectral && count <= 8
                      ? curve.values.map((v, i) => (
                          <span key={i}>
                            {approx.has(s.slot) && <span className="look-caution">≈</span>}
                            {v === null ? '–' : format(v * scale, 2)}
                          </span>
                        ))
                      : null)}
                </span>
              </button>
              {props.chips[i] && <span className="look-chip">{props.chips[i]}</span>}
              <IconButton
                label={`Remove ${name}`}
                icon={<icons.CloseIcon />}
                onClick={() => picked.remove(s.slot)}
              />
            </li>
          );
        })}
      </ul>
    </section>
  );
}
