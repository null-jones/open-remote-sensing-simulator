/** What the cards offer, and what choosing one writes into the run. */

export type SensorChoice =
  | { key: string; label: string; preset: string }
  | { key: string; label: string; document: string; shipped: boolean };

/** The sensors every project can turn to: shipped examples and presets. */
export const SENSORS: readonly SensorChoice[] = [
  { key: 'drone', label: 'Drone camera', document: 'uav_multispectral', shipped: true },
  { key: 'spectrometer', label: 'Spectrometer', document: 'airborne_spectrometer', shipped: true },
  { key: 'sentinel2a_msi', label: 'Sentinel-2A', preset: 'sentinel2a_msi' },
  { key: 'landsat8_oli', label: 'Landsat 8', preset: 'landsat8_oli' },
];

/** The scenes every project can turn to: shipped examples that simulate as they are. */
export const SCENES = [
  { name: 'car_park', label: 'Car park' },
  { name: 'orchard', label: 'Orchard' },
  { name: 'pool', label: 'Pool over sand' },
  { name: 'flat_site', label: 'Flat site' },
] as const;

export type RunSensor = { preset?: string | null; path?: string | null };

type Run = {
  outputs?: string[] | null;
  spectral_grid?: unknown;
  acquisition?: {
    sensor_altitude_m?: number | null;
    view_zenith_deg?: number | null;
    view_azimuth_deg?: number | null;
    image_size_px?: [number, number] | null;
  } | null;
};

const VIEW = ['sensor_altitude_m', 'view_zenith_deg', 'view_azimuth_deg', 'image_size_px'] as const;
const FIELDS = [...VIEW, 'spectral_grid', 'outputs'] as const;
type Field = (typeof FIELDS)[number];

/** Everything of a run that a switch of sensor may change; null where the run says nothing. */
export type Fitted = Record<Field, unknown>;

export function fittedOf(run: Run): Fitted {
  const a = run.acquisition ?? {};
  return {
    sensor_altitude_m: a.sensor_altitude_m ?? null,
    view_zenith_deg: a.view_zenith_deg ?? null,
    view_azimuth_deg: a.view_azimuth_deg ?? null,
    image_size_px: a.image_size_px ?? null,
    spectral_grid: run.spectral_grid ?? null,
    outputs: run.outputs ?? null,
  };
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** What the switches of one run remember, kept in the browser. */
export type Memory = {
  /** By sensor: what the run held when it was left, and what has been edited since. */
  left: Map<string, { had: Fitted; edited: Set<Field> }>;
  /** What the last switch found and what it wrote: anything else is somebody's edit. (Undo puts
   * back what was found.) */
  last?: { before: Fitted; wrote: Fitted };
};

export const newMemory = (): Memory => ({ left: new Map() });

/** The memory as text, and back; anything else gives an empty one. */
export const writeMemory = ({ left, last }: Memory) =>
  JSON.stringify({
    left: [...left].map(([k, v]) => [k, { had: v.had, edited: [...v.edited] }]),
    last,
  });

export function readMemory(text: string | null): Memory {
  try {
    const found = JSON.parse(text ?? '') as {
      left: [string, { had: Fitted; edited: Field[] }][];
      last?: Memory['last'];
    };
    return {
      left: new Map(found.left.map(([k, v]) => [k, { had: v.had, edited: new Set(v.edited) }])),
      last: found.last,
    };
  } catch {
    return newMemory();
  }
}

const editedSince = ({ last }: Memory, now: Fitted) =>
  last ? FIELDS.filter((f) => !same(now[f], last.wrote[f]) && !same(now[f], last.before[f])) : [];

/** What can come back to the sensor `key`, field by field: nothing that was edited since. */
export function restorable(memory: Memory, run: Run, key: string): Partial<Fitted> | undefined {
  const entry = memory.left.get(key);
  if (!entry) return undefined;
  const edited = new Set([...entry.edited, ...editedSince(memory, fittedOf(run))]);
  return Object.fromEntries(FIELDS.filter((f) => !edited.has(f)).map((f) => [f, entry.had[f]]));
}

/** A cut of the image was made to fit the scene it was made with: none outlives a change of it. */
export function forgetCuts({ left, last }: Memory) {
  for (const { had } of left.values()) had.image_size_px = null;
  if (last) last.before.image_size_px = last.wrote.image_size_px = null;
}

/** Takes note of a switch away from the sensor `from`, which wrote `after` over `run`. */
export function remember(memory: Memory, from: string, run: Run, after: Run) {
  const before = fittedOf(run);
  for (const field of editedSince(memory, before))
    for (const entry of memory.left.values()) entry.edited.add(field);
  memory.left.set(from, { had: before, edited: new Set() });
  memory.last = { before, wrote: fittedOf(after) };
}

export function chosen(choice: SensorChoice, sensor: RunSensor): boolean {
  return 'preset' in choice
    ? sensor.preset === choice.preset
    : sensor.path === `sensors/${choice.document}.yaml`;
}

/** A preset is a satellite: it flies at its own orbit and looks straight down. */
const isSatellite = (choice: SensorChoice) => 'preset' in choice;

/**
 * The merge patch that turns a run to another sensor. What was fitted to the sensor before goes
 * with it: the spectral grid, the altitude it was flown at, raw numbers if the new one cannot
 * give them, and for a satellite the tilt. A sensor the run has had before gets back what it
 * had (`before`, see `restorable`); a field edited since keeps the edit, except that a
 * satellite takes no altitude and no tilt from another.
 */
export function sensorPatch(
  run: Run,
  choice: SensorChoice,
  numbers: boolean,
  before?: Partial<Fitted>,
) {
  const now = fittedOf(run);
  const wanted = (field: Field): unknown => {
    // No memory and no edit keeps numbers on a sensor that cannot give them.
    if (field === 'outputs' && !numbers) {
      const outputs = (before && 'outputs' in before ? before.outputs : run.outputs) as
        string[] | null | undefined;
      return outputs?.filter((o) => o !== 'dn') ?? null;
    }
    if (before && field in before) return before[field];
    // A cut of the image belongs to the sensor and the scene it was made for.
    if (field === 'image_size_px') return null;
    if (isSatellite(choice) && (VIEW as readonly Field[]).includes(field)) return null;
    if (before) return now[field];
    if (field === 'sensor_altitude_m' || field === 'spectral_grid') return null;
    return now[field];
  };
  const changed = FIELDS.map((f) => [f, wanted(f)] as const).filter(([f, v]) => !same(v, now[f]));
  const view = changed.filter(([f]) => (VIEW as readonly Field[]).includes(f));
  return {
    sensor:
      'preset' in choice
        ? { preset: choice.preset, path: null }
        : { path: `sensors/${choice.document}.yaml`, preset: null },
    ...Object.fromEntries(changed.filter(([f]) => !(VIEW as readonly Field[]).includes(f))),
    ...(view.length ? { acquisition: Object.fromEntries(view) } : {}),
  };
}

/** What a switch takes from the run, in a word for the notice; undefined for nothing. */
export function lost(run: Run, patch: ReturnType<typeof sensorPatch>): string | undefined {
  const outputs = (patch as { outputs?: string[] | null }).outputs;
  const words = [
    ...(run.outputs?.includes('dn') && outputs !== undefined && !outputs?.includes('dn')
      ? ['no digital numbers']
      : []),
    ...(dropsView(patch) ? ['view straight down'] : []),
  ];
  return words.length ? `Saved: ${words.join(', ')}` : undefined;
}

/** Whether a patch takes a tilt of the view away. */
export const dropsView = (patch: ReturnType<typeof sensorPatch>) => {
  const view = (patch as { acquisition?: Record<string, unknown> }).acquisition;
  return view?.['view_zenith_deg'] === null || view?.['view_azimuth_deg'] === null;
};

const VEHICLES = new Set(['vehicle', 'van', 'car', 'truck']);
const CAR_M = 4.5;

export const sizeText = (gsdM: number) => {
  if (gsdM < 1) return `${Math.round(gsdM * 100)} cm`;
  return `${Number(gsdM.toFixed(gsdM < 10 ? 1 : 0))} m`;
};

/** How large a pixel is, in cars where the scene has vehicles. */
export function inPixels(gsdM: number, classes: readonly string[]): string {
  if (!classes.some((c) => VEHICLES.has(c))) return `1 px = ${sizeText(gsdM)}`;
  const across = CAR_M / gsdM;
  return across < 1 ? '1 car < 1 px' : `1 car = ${Math.round(across)} px`;
}
