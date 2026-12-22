import { useState } from 'react';

import { icons, Info, NumberField, Panel, Value } from '../ui';
import type { Change, Sun } from './sun';
import { SunDial } from './SunDial';

/** A time or a date: saved when the field is left or Enter is pressed, not at every digit. */
function Typed(props: {
  label: string;
  type: 'time' | 'date';
  value: string;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  const [draft, setDraft] = useState<string>();
  const apply = () => {
    if (draft === undefined) return;
    setDraft(undefined);
    if (draft && draft !== props.value) props.onChange(draft);
  };
  return (
    <span className="ui-field">
      <input
        type={props.type}
        aria-label={props.label}
        value={draft ?? props.value}
        disabled={props.disabled}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={apply}
        onKeyDown={(e) => {
          if (e.key === 'Enter') apply();
          if (e.key === 'Escape') setDraft(undefined);
        }}
      />
    </span>
  );
}

/** A latitude or longitude, shown without a sign and with its hemisphere's letter. A minus sign
 * typed (or a step past zero) goes to the other hemisphere. */
function Angle(props: {
  label: string;
  hemispheres: [string, string];
  limit: number;
  value: number;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  const sign = props.value < 0 ? -1 : 1;
  return (
    <NumberField
      label={props.label}
      hideLabel
      unit={`° ${props.hemispheres[sign < 0 ? 1 : 0]}`}
      min={-props.limit}
      max={props.limit}
      step={0.5}
      digits={1}
      disabled={props.disabled}
      value={Math.abs(props.value)}
      onChange={(typed) => props.onChange(sign * typed)}
    />
  );
}

/** The height of the sun above the horizon, with its icon. */
export function SunHeight({ zenithDeg }: { zenithDeg: number | undefined }) {
  const height = zenithDeg === undefined ? undefined : Math.round(90 - zenithDeg);
  return (
    <span
      className="ui-row"
      role="img"
      aria-label={height === undefined ? 'Sun' : `Sun ${height}° above the horizon`}
    >
      <icons.SunIcon />
      <Value value={height} digits={0} unit="°" />
    </span>
  );
}

/** The light in one line, for a narrow screen. */
export function lightInShort(sun: Sun): string {
  if (sun.mode === 'angles') return '';
  const date = new Date(`${sun.time.slice(0, 10)}T00:00:00Z`);
  const day = date.toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    timeZone: 'UTC',
  });
  return `${sun.time.slice(11, 16)} · ${day}`;
}

export function Light(props: {
  sun: Sun;
  /** The sun the run will use, computed by the server. */
  zenithDeg: number | undefined;
  disabled: boolean;
  onChange: (change: Change) => void;
}) {
  const { sun, disabled, onChange } = props;
  const note = (
    <Info title="Light">
      <p>
        {sun.mode === 'time'
          ? 'The sun is computed from the time (UTC) and the place.'
          : 'The sun is given by its angles; azimuth is clockwise from north.'}
      </p>
      <p>Saved in the {sun.in} document. The figure is the sun’s height above the horizon.</p>
    </Info>
  );
  return (
    <Panel title="Light" note={note} end={<SunHeight zenithDeg={props.zenithDeg} />}>
      {sun.mode === 'time' && sun.place && (
        <SunDial
          date={sun.time.slice(0, 10)}
          latitude_deg={sun.place.latitude_deg}
          longitude_deg={sun.place.longitude_deg}
          time={sun.time.slice(11, 16)}
          disabled={disabled}
          onChange={(time) => onChange(sun.setTime(`${sun.time.slice(0, 10)}T${time}:00Z`))}
        />
      )}
      {sun.mode === 'time' ? (
        <div className="setup-fields">
          <Typed
            label="Time (UTC)"
            type="time"
            value={sun.time.slice(11, 16)}
            disabled={disabled}
            onChange={(time) => onChange(sun.setTime(`${sun.time.slice(0, 10)}T${time}:00Z`))}
          />
          <span className="ui-unit">UTC</span>
          <Typed
            label="Date"
            type="date"
            value={sun.time.slice(0, 10)}
            disabled={disabled}
            onChange={(date) => onChange(sun.setTime(`${date}T${sun.time.slice(11)}`))}
          />
          {sun.place && (
            <span className="ui-row">
              <icons.PinIcon />
              <Angle
                label="Latitude"
                hemispheres={['N', 'S']}
                limit={90}
                disabled={disabled}
                value={sun.place.latitude_deg}
                onChange={(latitude_deg) => onChange(sun.setPlace({ ...sun.place!, latitude_deg }))}
              />
              <Angle
                label="Longitude"
                hemispheres={['E', 'W']}
                limit={180}
                disabled={disabled}
                value={sun.place.longitude_deg}
                onChange={(longitude_deg) =>
                  onChange(sun.setPlace({ ...sun.place!, longitude_deg }))
                }
              />
            </span>
          )}
        </div>
      ) : (
        <div className="setup-fields">
          <NumberField
            label="Zenith"
            unit="°"
            min={0}
            max={89.9}
            step={1}
            disabled={disabled}
            value={sun.zenith}
            onChange={(solar_zenith_deg) => onChange(sun.set({ solar_zenith_deg }))}
          />
          <NumberField
            label="Azimuth"
            unit="°"
            min={0}
            max={359.9}
            step={5}
            disabled={disabled}
            value={sun.azimuth}
            onChange={(solar_azimuth_deg) => onChange(sun.set({ solar_azimuth_deg }))}
          />
        </div>
      )}
    </Panel>
  );
}
