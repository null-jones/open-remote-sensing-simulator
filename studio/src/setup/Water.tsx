import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useId, useState } from 'react';

import { api, unwrap } from '../api/client';
import { Button, IconButton, icons, Info, NumberField, Panel, Select } from '../ui';
import {
  amountIn,
  amountPatch,
  bottomMaterial,
  contentWith,
  depthPatch,
  kindPatch,
  materialPatch,
  restDepthM,
  summary,
  type Content,
  type Preset,
  type Water as Body,
} from './waterBody';

const kinds = {
  queryKey: ['water-kinds'],
  staleTime: Infinity,
  queryFn: () => unwrap(api.GET('/api/v1/water/kinds')),
};

/** What the service says of a choice of water: the same question for the same choice. */
function describe(water: Body, sunZenithDeg: number | undefined, content?: Content) {
  const body = {
    preset: water.preset ?? 'pure_water',
    salinity: water.salinity ?? null,
    content: content ?? water.content ?? null,
    sun_zenith_deg: sunZenithDeg ?? null,
  };
  return {
    queryKey: ['water', body],
    staleTime: Infinity,
    queryFn: () => unwrap(api.POST('/api/v1/water/describe', { body })),
  };
}

/** The row a narrow screen shows: the kind and the depths. */
export function WaterSummary({ water }: { water: Body }) {
  const said = useQuery({ ...describe(water, undefined), placeholderData: keepPreviousData });
  return <>{[said.data?.title, summary(water)].filter(Boolean).join(' · ')}</>;
}

/** What is in the water, how far down one sees, the depth of each part of the bottom, and what
 * the bottom is made of. */
export function Water(props: {
  water: Body;
  /** The materials the scene defines, and the ground's. */
  materials: string[];
  ground: string;
  /** The run's sun, for how far down one sees. */
  sunZenithDeg: number | undefined;
  disabled: boolean;
  onChange: (make: (now: Body) => Record<string, unknown>) => void;
}) {
  const { water, disabled, onChange, sunZenithDeg } = props;
  const preset = water.preset ?? 'pure_water';
  const zones = water.bottom.zones ?? [];
  const rest = restDepthM(water.bottom.depth);
  const material = bottomMaterial(water, props.ground);
  const list = useQuery(kinds).data?.kinds ?? [];
  const said = useQuery({
    ...describe(water, sunZenithDeg),
    placeholderData: keepPreviousData,
  }).data;
  const [adjusting, setAdjusting] = useState(false);
  // A value the service refused, kept at its field with the reason until another is given.
  const [refused, setRefused] = useState<{ key: string; value: number; message: string }>();
  const name = useId();
  const amounts = useId();

  const choose = (kind: Preset) => {
    setRefused(undefined);
    onChange(() => kindPatch(kind));
  };
  const change = async (key: string, value: number, low: number, high: number) => {
    setRefused(undefined);
    if (value >= low && value <= high) return onChange(() => amountPatch(key, value));
    // Outside the range: the service's own words for it, and nothing is saved.
    const ask = describe(water, sunZenithDeg, contentWith(water, key, value));
    const answer = await ask.queryFn();
    const problem = answer.problems?.find((p) => p.key === key);
    if (problem) setRefused({ key, value, message: problem.message });
    else onChange(() => amountPatch(key, value));
  };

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
            Flat water, the same at every depth, that absorbs light and scatters it a little or a
            lot: no waves. Parts of its optics are illustrative, not measured.
          </p>
          <p>Saved in the scene document.</p>
        </Info>
      }
    >
      <fieldset className="setup-swatches">
        <legend className="ui-sr">Water</legend>
        {list.map((kind) => (
          <label key={kind.preset} title={kind.name}>
            <input
              type="radio"
              name={name}
              aria-label={kind.name}
              checked={kind.preset === preset}
              disabled={disabled}
              onChange={() => choose(kind.preset)}
            />
            <span style={{ background: kind.colour }} />
          </label>
        ))}
      </fieldset>
      <div className="setup-fields">
        <Select
          label="Kind of water"
          hideLabel
          value={preset}
          disabled={disabled}
          onChange={choose}
          options={list.map((k) => ({
            value: k.preset,
            label: k.preset === preset && said?.preset === preset ? said.title : k.name,
          }))}
        />
        <IconButton
          label="Adjust"
          icon={<icons.AdjustIcon />}
          aria-expanded={adjusting}
          aria-controls={adjusting ? amounts : undefined}
          onClick={() => setAdjusting(!adjusting)}
        />
      </div>
      <div className="setup-fields">
        <span className="setup-seeing" role="status">
          {said?.seeing}
        </span>
        <Info title="Visibility">
          <p>
            The Secchi depth: how far down a white disk can still be seen, in deep water of this
            kind under{' '}
            {said ? `a sun ${Math.round(said.sun_zenith_deg)}° from overhead` : 'the sun'}.
          </p>
          <p>
            The kinds are illustrative mixtures of sediment, algae, cyanobacteria and brown matter,
            not measurements of any one water. Their squares show deep water from above, all
            brightened alike.
          </p>
        </Info>
      </div>
      {adjusting && said && (
        <div className="setup-amounts" id={amounts} role="group" aria-label="Amounts in the water">
          {said.amounts.map((a) => (
            <NumberField
              key={a.key}
              label={a.label}
              unit={a.unit}
              step={a.step}
              min={a.minimum}
              max={a.maximum}
              passOutside
              disabled={disabled}
              value={refused?.key === a.key ? refused.value : (amountIn(water, a.key) ?? a.value)}
              problem={refused?.key === a.key ? refused.message : undefined}
              onChange={(value) => void change(a.key, value, a.minimum, a.maximum)}
            />
          ))}
          {said.adjusted && (
            <Button disabled={disabled} onClick={() => choose(preset)}>
              Set back
            </Button>
          )}
        </div>
      )}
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
