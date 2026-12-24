import { Info, NumberField, Panel, Select } from '../ui';
import {
  bottomMaterial,
  depthPatch,
  materialPatch,
  restDepthM,
  stuffed,
  type Water as Body,
} from './waterBody';

/** The depth of each part of the bottom, and what the bottom is made of. */
export function Water(props: {
  water: Body;
  /** The materials the scene defines, and the ground's. */
  materials: string[];
  ground: string;
  disabled: boolean;
  onChange: (make: (now: Body) => Record<string, unknown>) => void;
}) {
  const { water, disabled, onChange } = props;
  const zones = water.bottom.zones ?? [];
  const rest = restDepthM(water.bottom.depth);
  const material = bottomMaterial(water, props.ground);
  const depth = (label: string, value: number, zone: number | undefined) => (
    <NumberField
      key={label}
      label={label}
      hideLabel
      unit="m"
      min={0.1}
      // A zone may not be deeper than the rest, nor the rest shallower than a zone.
      max={zone === undefined ? 1000 : rest}
      step={0.1}
      digits={0}
      disabled={disabled}
      value={value}
      onChange={(depth_m) => onChange((now) => depthPatch(now, zone, depth_m))}
    />
  );
  return (
    <Panel
      title="Water"
      note={
        <Info title="Water">
          <p>
            Depth is straight down from the surface: the zones in order, then the rest of the
            bottom, which no zone may be deeper than.
          </p>
          <p>
            {stuffed(water)
              ? 'Flat water with no waves. What is in it is set in the scene document.'
              : 'Flat, pure water that absorbs light and scatters it a little: no waves and nothing in it.'}{' '}
            Below 700 nm its absorption is illustrative.
          </p>
          <p>Saved in the scene document.</p>
        </Info>
      }
    >
      <div className="setup-fields setup-water">
        {/* One word for the row: each field has its own name for those who cannot see it. */}
        <span className="ui-label" aria-hidden="true">
          Depth
        </span>
        {zones.map((z, i) => depth(`Zone ${i + 1}`, z.depth_m, i))}
        {depth(zones.length ? 'Rest' : 'Depth', rest, undefined)}
      </div>
      <Select
        label="Bottom"
        value={material}
        disabled={disabled}
        onChange={(chosen) => chosen && onChange((now) => materialPatch(now, chosen))}
        options={[
          ...(material ? [] : [{ value: '', label: 'mixed' }]),
          ...props.materials.map((m) => ({ value: m, label: m })),
        ]}
      />
    </Panel>
  );
}
