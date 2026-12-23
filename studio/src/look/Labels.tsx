/** Which labels are laid over the picture, and what their colours mean. */
import { Failure } from '../components/ui';
import { Segmented, Select, Slider } from '../ui';
import type { DisplayState } from '../viewer/useDisplay';
import type { ImagesState } from '../viewer/useImages';
import { classText } from '../viewer/values';

export interface Overlay {
  name: string;
  band: number;
  opacity: number;
}

const NAMES: Record<string, string> = {
  class_mask: 'Classes',
  instance_mask: 'Objects',
  material_id: 'Materials',
};

export function Labels(props: {
  state: DisplayState;
  images: ImagesState;
  overlay: Overlay;
  onOverlay: (patch: Partial<Overlay>) => void;
}) {
  const { state, images, overlay, onOverlay } = props;
  const { mask, legend } = images;
  const layers = state.labels;
  // A product of masks alone is its own picture: there is nothing to choose, only colours to name.
  if (!layers.length && !mask) return null;
  const options = [
    { value: '', label: 'None' },
    ...layers.map((l) => ({ value: l.name, label: NAMES[l.name] ?? l.name })),
  ];
  const chosen = overlay.name;
  const choose = (name: string) => onOverlay({ name, band: 0 });
  return (
    <section className="look-section look-legend" aria-label="Labels">
      <h2>Labels</h2>
      {layers.length === 0 ? null : layers.every((l) => l.name in NAMES) ? (
        <Segmented label="Label layer" value={chosen} onChange={choose} options={options} />
      ) : (
        <Select label="Label layer" value={chosen} options={options} onChange={choose} />
      )}
      {mask && (
        <>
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
                <span className="look-ellipsis" title={classText(c.value, legend.data)}>
                  {classText(c.value, legend.data)}
                </span>
                <span className="look-muted">{c.pixel_count.toLocaleString()} px</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
