/** The sun's arc over the day at the run's place: drag it, or use the arrow keys, to choose the
 * time. The time is saved once, when let go. */
import { useQuery } from '@tanstack/react-query';
import { useState, type KeyboardEvent, type PointerEvent } from 'react';

import { api, unwrap } from '../api/client';
import {
  along,
  clockOf,
  daylight,
  heightAt,
  isNight,
  minutesOf,
  timeAt,
  type Arc,
} from './daylight';

const WIDTH = 280;
const HORIZON = 92;
const EDGE = 26;

const x = (at: number) => EDGE + at * (WIDTH - 2 * EDGE);
const y = (height: number) => HORIZON - (Math.max(height, 0) / 90) * 76;

export function SunDial(props: {
  date: string;
  latitude_deg: number;
  longitude_deg: number;
  /** `HH:MM` UTC. */
  time: string;
  disabled: boolean;
  onChange: (time: string) => void;
}) {
  const path = useQuery({
    queryKey: ['sun-path', props.date, props.latitude_deg, props.longitude_deg],
    staleTime: Infinity,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/sun-path', {
          params: {
            query: {
              date: props.date,
              latitude_deg: props.latitude_deg,
              longitude_deg: props.longitude_deg,
            },
          },
        }),
      ),
  });
  const [draft, setDraft] = useState<number>();
  const arc: Arc | null = path.data ? daylight(path.data.points) : null;
  if (path.data && !arc) return <p className="setup-why">The sun does not rise there that day.</p>;
  if (!arc) return <svg className="setup-dial" viewBox={`0 0 ${WIDTH} 108`} aria-hidden="true" />;

  const minutes = draft ?? minutesOf(props.time);
  const at = along(arc, minutes);
  const height = heightAt(arc, at);
  // Held at an end of the arc then, where a height would be wrong.
  const night = isNight(arc, minutes);
  // Which way one looks at the middle of the day, so that east is on that side's left or right.
  const noon = path.data!.points.reduce((a, b) => (b.zenith_deg < a.zenith_deg ? b : a));
  const north = Math.cos((noon.azimuth_deg * Math.PI) / 180) > 0;

  const commit = () => {
    if (draft === undefined) return;
    setDraft(undefined);
    if (clockOf(draft) !== props.time) props.onChange(clockOf(draft));
  };
  const toward = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const across = ((event.clientX - box.left) / box.width) * WIDTH;
    setDraft(timeAt(arc, (across - EDGE) / (WIDTH - 2 * EDGE)));
  };
  const keys = (event: KeyboardEvent) => {
    const steps: Record<string, number> = {
      ArrowLeft: -10,
      ArrowDown: -10,
      ArrowRight: 10,
      ArrowUp: 10,
      PageDown: -60,
      PageUp: 60,
    };
    let next: number;
    if (event.key in steps) next = minutes + steps[event.key]!;
    else if (event.key === 'Home') next = arc.start;
    else if (event.key === 'End') next = arc.start + arc.length;
    else return;
    event.preventDefault();
    setDraft((next + 1440) % 1440);
  };

  return (
    <svg
      className="setup-dial"
      viewBox={`0 0 ${WIDTH} 108`}
      role="slider"
      tabIndex={props.disabled ? -1 : 0}
      aria-label="Time of day"
      aria-disabled={props.disabled || undefined}
      aria-valuemin={0}
      aria-valuemax={1439}
      aria-valuenow={minutes}
      aria-valuetext={`${clockOf(minutes)} UTC, ${night ? 'sun down' : `sun ${Math.round(height)}° high`}`}
      onPointerDown={(e) => {
        if (props.disabled) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        toward(e);
      }}
      onPointerMove={(e) => e.currentTarget.hasPointerCapture(e.pointerId) && toward(e)}
      onPointerUp={commit}
      onKeyDown={props.disabled ? undefined : keys}
      onKeyUp={commit}
      onBlur={commit}
    >
      <line className="setup-dial-ground" x1="0" x2={WIDTH} y1={HORIZON} y2={HORIZON} />
      <polyline
        className="setup-dial-path"
        points={arc.points.map((p) => `${x(p.at)},${y(p.height)}`).join(' ')}
      />
      {!night && (
        <line className="setup-dial-ray" x1={x(at)} y1={y(height)} x2={WIDTH / 2} y2={HORIZON} />
      )}
      <circle
        className="setup-dial-sun"
        data-night={night || undefined}
        cx={x(at)}
        cy={y(height)}
        r="9"
      />
      {(draft !== undefined || !night) && (
        <text x={x(at) + 13} y={y(height) + 4}>
          {draft === undefined ? `${Math.round(height)}°` : clockOf(draft)}
        </text>
      )}
      <text x={EDGE} y="105" textAnchor="middle">
        {north ? 'W' : 'E'}
      </text>
      <text x={WIDTH / 2} y="105" textAnchor="middle">
        {north ? 'N' : 'S'}
      </text>
      <text x={WIDTH - EDGE} y="105" textAnchor="middle">
        {north ? 'E' : 'W'}
      </text>
    </svg>
  );
}
