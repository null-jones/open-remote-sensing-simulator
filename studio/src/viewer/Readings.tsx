/** Below the image: what was read at the picked pixels and areas. */
import { describe } from '../components/ui';
import { toCsv } from './csv';
import { format, unitLabel } from './math';
import { DASHES, SpectrumChart } from './SpectrumChart';
import type { DisplayState } from './useDisplay';
import type { ImagesState } from './useImages';
import { selectionName, type useSelections } from './useSelections';
import { classText, valueText } from './values';

export function Readings(props: {
  slug: string;
  id: string;
  state: DisplayState;
  images: ImagesState;
  picked: ReturnType<typeof useSelections>;
  /** The value of the mask at each selection, where one is shown. */
  classes: (number | null | undefined)[];
}) {
  const { slug, id, state, images, picked, classes } = props;
  const { selections, curves, waiting } = picked;
  const layer = state.layer!;
  const { wavelengths, bandCount, shown, set } = state;
  const x = wavelengths.length ? wavelengths : Array.from({ length: bandCount }, (_, i) => i);
  const spectral = layer.bands !== null && !state.masksOnly;
  const classOf = (i: number) =>
    images.mask && !selections[i]!.area
      ? `${images.mask.name}: ${classText(classes[i], images.legend.data)}`
      : '';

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

  return (
    <section className="spectra" aria-label="Spectra">
      <header>
        <h2>{spectral ? 'Spectra' : 'Values'}</h2>
        <ul>
          {selections.map((s, i) => (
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
              <span>{selectionName(s)}</span>
              {classOf(i) && <span className="chip">{classOf(i)}</span>}
              <button
                type="button"
                className="ghost small"
                aria-label={`Remove ${selectionName(s)}`}
                onClick={() => picked.remove(s.slot)}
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
            {!state.masksOnly && (
              <button
                type="button"
                className="small"
                disabled={!curves.length || waiting}
                onClick={download}
              >
                Export CSV
              </button>
            )}
            <button type="button" className="small" onClick={picked.clear}>
              Clear
            </button>
          </>
        )}
      </header>
      {picked.refused && (
        <p className="caution" role="status">
          Eight is the most at once. Remove one to add another.
        </p>
      )}
      {picked.error != null && (
        <p className="bad" role="alert">
          {describe(picked.error)}
        </p>
      )}
      {selections.length === 0 ? (
        <p className="muted placeholder">
          {spectral
            ? 'Click a pixel to plot its spectrum, or drag a rectangle for an area mean with its standard deviation.'
            : state.masksOnly
              ? 'Click a pixel to read its class.'
              : 'Click a pixel to read its value, or drag a rectangle for an area mean.'}
        </p>
      ) : spectral &&
        curves.length > 0 &&
        curves.every((c) => c.values.every((v) => v === null)) ? (
        <p className="muted placeholder">
          There is no data here in any band, so there is nothing to plot. The CSV fields are empty.
        </p>
      ) : spectral ? (
        <SpectrumChart
          x={x}
          xLabel={wavelengths.length ? 'Wavelength (nm)' : 'Band'}
          unit={unitLabel(layer.unit, layer.kind)}
          curves={curves}
          shown={shown}
          onBand={(b) => set({ mode: 'grey', grey: b })}
        />
      ) : (
        !state.masksOnly && (
          <ul className="values" aria-label="Values">
            {curves.map((c) => (
              <li key={c.id}>
                <span>{c.name}</span>
                <b className="mono">{valueText(c.values[0] ?? null, layer.unit, layer.kind)}</b>
                {c.std && c.values[0] !== null && (
                  <span className="muted mono">
                    ± {format(c.std[0], 2)} over {c.count?.[0]} px
                  </span>
                )}
              </li>
            ))}
          </ul>
        )
      )}
    </section>
  );
}
