/** What runs and their pictures are called: by what sets them apart, never two the same. */
import { sensorTitle, sceneTitle } from '../setup/names';

export interface Named {
  key: string;
  /** When it was made, ISO: the older of two with one name is the first. */
  at: string;
  /** A name someone gave it. */
  label?: string | null;
  scene?: string | null;
  sensor?: string | null;
  air?: string | null;
  /** How high the sun stood, degrees. */
  sunDeg?: number | null;
  /** The time the sun was computed for, ISO. */
  time?: string | null;
  quick?: boolean | null;
}

const MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');

/** "21 Jun 17:30 UTC". */
function timeText(time: string) {
  const at = new Date(time);
  if (Number.isNaN(at.getTime())) return undefined;
  const two = (n: number) => String(n).padStart(2, '0');
  return `${at.getUTCDate()} ${MONTHS[at.getUTCMonth()]} ${two(at.getUTCHours())}:${two(at.getUTCMinutes())} UTC`;
}

/** "Drone camera, 5 bands" is "Drone": the list has little room. */
const shortSensor = (name: string) =>
  sensorTitle(name)
    .split(',')[0]!
    .replace(/ camera$/i, '')
    .trim();

/**
 * A name for each, from the sensor and whatever else sets these apart: "Drone camera · sun 23°".
 * What two still share is numbered, oldest first.
 */
export function namesOf(all: readonly Named[]): Map<string, string> {
  const differs = (of: (n: Named) => string | undefined) =>
    new Set(all.map((n) => of(n) ?? '')).size > 1;
  const sun = (n: Named) =>
    typeof n.sunDeg === 'number' ? `sun ${Math.round(n.sunDeg)}°` : undefined;
  const scene = (n: Named) => (n.scene ? sceneTitle(n.scene) : undefined);
  const air = (n: Named) => (n.air ? n.air : undefined);
  const scenes = differs(scene);
  const suns = differs(sun);
  const airs = differs(air);
  const parts = all.map((n) => [
    ...(n.label
      ? [n.label]
      : [
          scenes ? scene(n) : undefined,
          n.sensor ? shortSensor(n.sensor) : scene(n),
          suns ? sun(n) : undefined,
          airs ? air(n) : undefined,
        ]),
    // Said of each: a quick picture is not one to measure from, whatever the others are.
    n.quick ? 'Quick' : undefined,
  ]);
  const text = (i: number) => parts[i]!.filter(Boolean).join(' · ') || 'Picture';
  // Where the sun stood as high at two times, the time says which.
  const first = all.map((_, i) => text(i));
  all.forEach((n, i) => {
    const times = new Set(all.filter((_, j) => first[j] === first[i]).map((m) => m.time ?? ''));
    if (times.size > 1 && n.time && !n.label) parts[i]!.push(timeText(n.time));
  });
  const found = new Map<string, string>();
  const used = new Set<string>();
  const order = all.map((_, i) => i).sort((a, b) => all[a]!.at.localeCompare(all[b]!.at));
  for (const i of order) {
    const base = text(i);
    let name = base;
    for (let k = 2; used.has(name); k += 1) name = `${base} (${k})`;
    used.add(name);
    found.set(all[i]!.key, name);
  }
  return found;
}
