/** Which picture, layer and bands, how stretched, which labels' colours: kept out of the way. */
import { projectHref, Failure } from '../components/ui';
import { navigate } from '../lib/router';
import { Info, Segmented, Select, Slider } from '../ui';
import { format, unitLabel } from '../viewer/math';
import type { DisplayState, Product } from '../viewer/useDisplay';
import type { ImagesState } from '../viewer/useImages';

export interface Overlay {
  name: string;
  band: number;
  opacity: number;
}

export function Display(props: {
  slug: string;
  id: string;
  /** Every picture of the project, as it is called here. */
  pictures: readonly { value: string; label: string }[];
  product: Product;
  state: DisplayState;
  images: ImagesState;
  overlay: Overlay;
  onOverlay: (patch: Partial<Overlay>) => void;
  bandText: (band: number) => string;
}) {
  const { slug, id, product, state, images, overlay, onOverlay, bandText } = props;
  const { display, set, layer, wavelengths, bandCount, mode, rgb, shown } = state;
  const { mask, legend } = images;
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

      {mask && (
        <div className="look-legend">
          {mask.shape.length === 3 && (
            <Select
              label="Label band"
              value={String(overlay.band)}
              options={Array.from({ length: mask.shape[2]! }, (_, i) => ({
                value: String(i),
                label: String(i),
              }))}
              onChange={(v) => onOverlay({ band: Number(v) })}
            />
          )}
          {!state.masksOnly && (
            <Slider
              label="Opacity"
              min={0}
              max={1}
              step={0.05}
              value={overlay.opacity}
              onChange={(v) => onOverlay({ opacity: v })}
            />
          )}
          {legend.error && <Failure error={legend.error} />}
          {images.overlayError && <Failure error={images.overlayError} />}
          <ul aria-label="Legend">
            {legend.data?.classes.map((c) => (
              <li key={c.value}>
                <span className="look-swatch" style={{ background: c.color }} />
                <span className="look-ellipsis" title={c.name ?? undefined}>
                  {c.value}
                  {c.name && ` ${c.name}`}
                </span>
                <span className="look-muted">{c.pixel_count.toLocaleString()} px</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
