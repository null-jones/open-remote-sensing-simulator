import { useState } from 'react';

import { Info, NumberField, Panel, Value } from '../ui';
import type { Change, Sun } from './sun';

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
  const elevation = props.zenithDeg === undefined ? undefined : 90 - props.zenithDeg;
  return (
    <Panel title="Light" note={note} end={<Value value={elevation} digits={0} unit="°" />}>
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
            <>
              <NumberField
                label="Latitude"
                hideLabel
                unit="°N"
                min={-90}
                max={90}
                step={0.5}
                digits={1}
                disabled={disabled}
                value={sun.place.latitude_deg}
                onChange={(latitude_deg) => onChange(sun.setPlace({ ...sun.place!, latitude_deg }))}
              />
              <NumberField
                label="Longitude"
                hideLabel
                unit="°E"
                min={-180}
                max={180}
                step={0.5}
                digits={1}
                disabled={disabled}
                value={sun.place.longitude_deg}
                onChange={(longitude_deg) =>
                  onChange(sun.setPlace({ ...sun.place!, longitude_deg }))
                }
              />
            </>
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
