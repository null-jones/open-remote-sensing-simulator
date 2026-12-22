import { Info, Panel, Segmented } from '../ui';

const PRESETS = [
  ['midlatitude_summer_clear', 'Clear'],
  ['midlatitude_summer_hazy', 'Hazy'],
  ['midlatitude_winter_clear', 'Winter'],
  ['tropical_maritime', 'Tropics'],
  ['none', 'None'],
] as const;

export type AirRef = { preset?: string | null; path?: string | null };

/** The air chosen, by the name it has here. */
export function airName({ preset, path }: AirRef): string {
  const known = PRESETS.find(([id]) => id === preset);
  return known ? known[1] : (preset ?? path?.replace(/^.*\/|\.yaml$/g, '') ?? '');
}

export function Air(props: { air: AirRef; disabled: boolean; onChange: (preset: string) => void }) {
  const { preset, path } = props.air;
  const known = PRESETS.some(([id]) => id === preset);
  // A document of one's own, or a preset not among the five, stands beside them by name.
  const own = known ? undefined : (preset ?? path?.replace(/^.*\/|\.yaml$/g, ''));
  return (
    <Panel
      title="Air"
      note={
        <Info title="Air">
          <p>Clear and hazy summer air of the middle latitudes, winter, the tropics, or none.</p>
          <p>Saved in the run document. The 3D view does not show the air.</p>
        </Info>
      }
    >
      <Segmented
        label="Air"
        value={own === undefined ? preset! : 'own'}
        onChange={(chosen) => chosen !== 'own' && props.onChange(chosen)}
        options={[
          ...PRESETS.map(([value, label]) => ({ value, label, disabled: props.disabled })),
          ...(own === undefined ? [] : [{ value: 'own', label: own, disabled: props.disabled }]),
        ]}
      />
    </Panel>
  );
}
