import { useEffect, useId, useState } from 'react';

import { useLatest } from '../lib/latest';
import { icons, Info, NumberField, Panel, Value } from '../ui';
import { readAngle, type Hemispheres } from './angle';
import { readClock } from './clock';
import type { Change, Make, Place, Sun } from './sun';
import { SunDial } from './SunDial';

type Timed = Extract<Sun, { mode: 'time' }>;

/** A time or a date: saved when the field is left, goes away or Enter is pressed. */
function Typed(props: {
  label: string;
  type: 'time' | 'date';
  value: string;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  const [draft, setDraft] = useState<string>();
  const [refused, setRefused] = useState(false);
  const hint = props.type === 'time' ? 'Time as 14:30' : 'A date from 1900';
  const apply = () => {
    if (draft === undefined) return;
    if (draft && !readClock(draft, props.type)) return setRefused(true);
    setDraft(undefined);
    if (draft && draft !== props.value) props.onChange(readClock(draft, props.type)!);
  };
  const latest = useLatest(apply);
  useEffect(() => () => latest.current(), [latest]);
  return (
    <span className="setup-typed">
      <span className="ui-field" data-bad={refused || undefined}>
        <input
          // A plain field for the time: a browser's own writes "10:30 AM" beside "UTC".
          type={props.type === 'date' ? 'date' : 'text'}
          inputMode={props.type === 'time' ? 'numeric' : undefined}
          size={props.type === 'time' ? 5 : undefined}
          aria-label={props.label}
          aria-invalid={refused || undefined}
          title={refused ? hint : undefined}
          value={draft ?? props.value}
          disabled={props.disabled}
          onChange={(e) => {
            setDraft(e.target.value);
            setRefused(false);
          }}
          onBlur={apply}
          onKeyDown={(e) => {
            if (e.key === 'Enter') apply();
            if (e.key === 'Escape') {
              setDraft(undefined);
              setRefused(false);
            }
          }}
        />
      </span>
      <span role="alert" className="ui-problem">
        {refused ? hint : ''}
      </span>
    </span>
  );
}

/** A latitude or longitude: the number, and its hemisphere as a button that switches it. */
function Angle(props: {
  label: string;
  hemispheres: Hemispheres;
  limit: number;
  value: number;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  const { hemispheres, value } = props;
  const [draft, setDraft] = useState<string>();
  const [problem, setProblem] = useState<string>();
  const shown = Math.abs(value).toFixed(1);
  const read = () => readAngle(draft!, hemispheres, props.limit, value);
  const apply = () => {
    if (draft === undefined) return;
    const typed = read();
    if ('problem' in typed) return setProblem(typed.problem);
    setDraft(undefined);
    // The number as shown is rounded: left as it was, it changes nothing.
    if (draft !== shown && typed.value !== value) props.onChange(typed.value);
  };
  const latest = useLatest(apply);
  useEffect(() => () => latest.current(), [latest]);
  const step = (way: number) => {
    setDraft(undefined);
    setProblem(undefined);
    const next = Math.round((value + way) * 10) / 10;
    props.onChange(Math.min(Math.max(next, -props.limit), props.limit));
  };
  const side = hemispheres[value < 0 ? 1 : 0];
  const how = useId();
  return (
    <span className="setup-angle">
      <span className="ui-field" data-bad={problem ? true : undefined}>
        <input
          aria-label={props.label}
          aria-invalid={problem ? true : undefined}
          aria-describedby={how}
          title={problem}
          inputMode="decimal"
          autoComplete="off"
          size={6}
          value={draft ?? shown}
          disabled={props.disabled}
          onChange={(e) => {
            setDraft(e.target.value);
            setProblem(undefined);
          }}
          onBlur={apply}
          onKeyDown={(e) => {
            if (e.key === 'Enter') apply();
            if (e.key === 'Escape') {
              setDraft(undefined);
              setProblem(undefined);
            }
            if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
              e.preventDefault();
              step(e.key === 'ArrowUp' ? 0.5 : -0.5);
            }
          }}
        />
        <button
          type="button"
          className="setup-side-letter"
          aria-label={`${props.label} is ${side}: switch`}
          disabled={props.disabled || value === 0}
          onClick={() => props.onChange(-value)}
        >
          ° {side}
        </button>
      </span>
      <span id={how} className="ui-sr">
        A minus sign or the letter {hemispheres[1]} or {hemispheres[0]} sets the side.
      </span>
      <span role="alert" className="ui-problem">
        {problem}
      </span>
    </span>
  );
}

/** Degrees above the horizon, rounded. */
export const heightOf = (zenithDeg: number | undefined) =>
  zenithDeg === undefined ? undefined : Math.round(90 - zenithDeg);

/** The height of the sun above the horizon, with its icon. */
export function SunHeight({ zenithDeg }: { zenithDeg: number | undefined }) {
  const height = heightOf(zenithDeg);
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
  onChange: (make: Make) => void;
}) {
  const { sun, disabled, onChange } = props;
  const timed = (make: (now: Timed) => Change) =>
    onChange((now) => (now.mode === 'time' ? make(now) : undefined));
  const setClock = (time: string) =>
    timed((now) => now.setTime(`${now.time.slice(0, 10)}T${time}:00Z`));
  const setPlace = (part: Partial<Place>) =>
    timed((now) => now.setPlace({ ...now.place!, ...part }));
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
          onChange={setClock}
        />
      )}
      {sun.mode === 'time' ? (
        <div className="setup-fields">
          <Typed
            label="Time (UTC)"
            type="time"
            value={sun.time.slice(11, 16)}
            disabled={disabled}
            onChange={setClock}
          />
          <span className="ui-unit">UTC</span>
          <Typed
            label="Date"
            type="date"
            value={sun.time.slice(0, 10)}
            disabled={disabled}
            onChange={(date) => timed((now) => now.setTime(`${date}T${now.time.slice(11)}`))}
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
                onChange={(latitude_deg) => setPlace({ latitude_deg })}
              />
              <Angle
                label="Longitude"
                hemispheres={['E', 'W']}
                limit={180}
                disabled={disabled}
                value={sun.place.longitude_deg}
                onChange={(longitude_deg) => setPlace({ longitude_deg })}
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
            onChange={(solar_zenith_deg) => onChange(() => sun.set({ solar_zenith_deg }))}
          />
          <NumberField
            label="Azimuth"
            unit="°"
            min={0}
            max={359.9}
            step={5}
            disabled={disabled}
            value={sun.azimuth}
            onChange={(solar_azimuth_deg) => onChange(() => sun.set({ solar_azimuth_deg }))}
          />
        </div>
      )}
    </Panel>
  );
}
