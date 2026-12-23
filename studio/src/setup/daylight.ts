/** The daylight part of a day's sun path, for the dial. Times are minutes of the UTC day. */

export type Sample = { time_utc: string; zenith_deg: number; azimuth_deg: number };

export type Arc = {
  /** Minute the arc starts at, and how long it lasts (it may pass midnight). */
  start: number;
  length: number;
  points: { at: number; height: number }[];
};

const DAY = 24 * 60;

export const minutesOf = (clock: string) =>
  Number(clock.slice(0, 2)) * 60 + Number(clock.slice(3, 5));

export function clockOf(minutes: number): string {
  const whole = ((Math.round(minutes) % DAY) + DAY) % DAY;
  const two = (n: number) => String(n).padStart(2, '0');
  return `${two(Math.floor(whole / 60))}:${two(whole % 60)}`;
}

/** The sun's height over the daylight, as fractions of the way from rising to setting. `null`
 * when it does not rise. `points` are every 10 minutes of a UTC day, midnight to midnight. */
export function daylight(points: readonly Sample[]): Arc | null {
  const day = points.filter((p) => p.time_utc !== '24:00');
  const up = day.map((p) => p.zenith_deg < 90);
  if (!up.some(Boolean)) return null;
  // The first sample that is up after one that is not; a day without night starts at midnight.
  const first = up.findIndex((is, i) => is && !up[(i + up.length - 1) % up.length]);
  const from = Math.max(first, 0);
  const round = [...day.slice(from), ...day.slice(0, from)];
  const night = round.findIndex((p) => p.zenith_deg >= 90);
  const lit = night < 0 ? round : round.slice(0, night);
  const start = minutesOf(lit[0]!.time_utc);
  const length = night < 0 ? DAY : Math.max((lit.length - 1) * 10, 10);
  return {
    start,
    length,
    points: lit.map((p, i) => ({
      at: Math.min((i * 10) / length, 1),
      height: 90 - p.zenith_deg,
    })),
  };
}

/** How far along the arc a time is, held at the ends while the sun is down. */
export function along(arc: Arc, minutes: number): number {
  const since = (minutes - arc.start + DAY) % DAY;
  if (since <= arc.length) return since / arc.length;
  return since - arc.length < (DAY - arc.length) / 2 ? 1 : 0;
}

/** Whether the sun is down at a time: outside the arc by more than the 10 minutes of a sample. */
export function isNight(arc: Arc, minutes: number): boolean {
  const since = (minutes - arc.start + DAY) % DAY;
  return since > arc.length + 10 && since < DAY - 10;
}

/** The time at a fraction of the arc, to the nearest five minutes. */
export function timeAt(arc: Arc, at: number): number {
  const held = Math.min(1, Math.max(0, at));
  return (Math.round((arc.start + held * arc.length) / 5) * 5) % DAY;
}

/** The sun's height at a fraction of the arc, between the samples. */
export function heightAt(arc: Arc, at: number): number {
  const next = arc.points.findIndex((p) => p.at >= at);
  if (next <= 0) return arc.points[next < 0 ? arc.points.length - 1 : 0]!.height;
  const a = arc.points[next - 1]!;
  const b = arc.points[next]!;
  return a.height + ((b.height - a.height) * (at - a.at)) / (b.at - a.at);
}
