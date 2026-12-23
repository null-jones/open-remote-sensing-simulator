/** Which picture, layer and bands, and how stretched: kept out of the way. */
import { projectHref } from '../components/ui';
import { navigate } from '../lib/router';
import { Info, Segmented, Select, Slider } from '../ui';
import { format, unitLabel } from '../viewer/math';
import type { DisplayState, Product } from '../viewer/useDisplay';

export function Display(props: {
  slug: string;
  id: string;
  /** Every picture of the project, as it is called here. */
  pictures: readonly { value: string; label: string }[];
  product: Product;
  state: DisplayState;
  bandText: (band: number) => string;
}) {
  const { slug, id, product, state, bandText } = props;
  const { display, set, layer, wavelengths, bandCount, mode, rgb, shown } = state;
  if (!layer) return null;
  const bands = Array.from({ length: bandCount }, (_, i) => ({
    value: String(i),
    label: bandText(i),
  }));
  return (
    <div className="look-display">
      <Select
        label="Picture"
        value={id}
        options={props.pictures}
        onChange={(v) => navigate(projectHref(slug, 'images', v))}
      />
      <p className="look-muted">
        {product.cols} × {product.rows} px
      </p>
      <span className="ui-row">
        <Select
          label="Layer"
          value={layer.name}
          options={state.layers.map((l) => ({ value: l.name, label: l.name }))}
          onChange={(v) => set({ layer: v })}
        />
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
        <>
          {bandCount >= 3 && (
            <Segmented
              label="Colour mode"
              value={mode}
              onChange={(m) => set({ mode: m })}
              options={[
                { value: 'rgb', label: 'Colour' },
                { value: 'grey', label: 'Single band' },
              ]}
            />
          )}
          {/* The line above the picture holds three presets; all of them are here. */}
          {state.presets.length > 3 && (
            <Select
              label="Preset"
              value={
                state.presets.find((p) => mode === 'rgb' && p.bands.join() === rgb.join())?.id ?? ''
              }
              options={[
                { value: '', label: 'Own bands' },
                ...state.presets.map((p) => ({ value: p.id, label: p.label })),
              ]}
              onChange={(v) => {
                const p = state.presets.find((q) => q.id === v);
                if (p) set({ mode: 'rgb', rgb: p.bands });
              }}
            />
          )}
          {shown.map((b, i) => {
            const channel = shown.length === 3 ? ['Red', 'Green', 'Blue'][i]! : 'Band';
            return (
              <Select
                key={channel}
                label={channel}
                value={String(b)}
                options={bands}
                onChange={(v) =>
                  set(
                    shown.length === 1
                      ? { grey: Number(v) }
                      : { rgb: rgb.map((old, j) => (j === i ? Number(v) : old)) },
                  )
                }
              />
            );
          })}
        </>
      )}

      {!state.masksOnly && (
        <>
          {(
            [
              ['Black', 'low', 0, 49, 0.5, '%'],
              ['White', 'high', 51, 100, 0.5, '%'],
              ['Gamma', 'gamma', 0.4, 2.5, 0.05, ''],
            ] as const
          ).map(([title, key, min, max, step, unit]) => (
            <Slider
              key={key}
              label={title}
              unit={unit}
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
              onChange={(value) =>
                set(
                  key === 'gamma'
                    ? { gamma: value }
                    : { contrast: 'own', gamma: state.gamma, [key]: value },
                )
              }
            />
          ))}
          <button
            type="button"
            className="ui-button"
            data-kind="plain"
            onClick={() => set({ low: 2, high: 98, gamma: undefined, contrast: undefined })}
          >
            Reset contrast
          </button>
        </>
      )}
    </div>
  );
}
