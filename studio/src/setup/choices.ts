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
  { name: 'car_park_demo', label: 'Car park' },
  { name: 'orchard', label: 'Orchard' },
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
  } | null;
};

const VIEW = ['sensor_altitude_m', 'view_zenith_deg', 'view_azimuth_deg'] as const;

/** What of a run is fitted to its sensor, to give it back when that sensor is chosen again. */
export type Fitted = {
  view: Partial<Record<(typeof VIEW)[number], number>>;
  spectral_grid?: unknown;
  outputs?: string[];
};

export function fittedOf(run: Run): Fitted {
  const view: Fitted['view'] = {};
  for (const name of VIEW) {
    const value = run.acquisition?.[name];
    if (typeof value === 'number') view[name] = value;
  }
  return { view, spectral_grid: run.spectral_grid, outputs: run.outputs ?? undefined };
}

/** Whether a sensor's figures of light become numbers: it needs optics and a detector. */
export const givesNumbers = (sensor: unknown) => {
  const s = sensor as { optics?: unknown; detector?: unknown } | undefined;
  return !!s?.optics && !!s.detector;
};

export function chosen(choice: SensorChoice, sensor: RunSensor): boolean {
  return 'preset' in choice
    ? sensor.preset === choice.preset
    : sensor.path === `sensors/${choice.document}.yaml`;
}

/**
 * The merge patch that turns a run to another sensor. What was fitted to the sensor before goes
 * with it: the spectral grid, the altitude it was flown at, and raw numbers if the new one
 * cannot give them. With `before`, what the new sensor had when it was left comes back.
 */
export function sensorPatch(run: Run, choice: SensorChoice, numbers: boolean, before?: Fitted) {
  const view: Record<string, number | null> = {};
  if (run.acquisition?.sensor_altitude_m) view['sensor_altitude_m'] = null;
  if (before)
    for (const name of VIEW) {
      const value = before.view[name] ?? null;
      if (value !== (run.acquisition?.[name] ?? null)) view[name] = value;
      else delete view[name];
    }
  const without = !numbers ? run.outputs?.filter((o) => o !== 'dn') : run.outputs;
  const outputs = before ? before.outputs : without;
  const grid = before?.spectral_grid ?? null;
  return {
    sensor:
      'preset' in choice
        ? { preset: choice.preset, path: null }
        : { path: `sensors/${choice.document}.yaml`, preset: null },
    ...(run.spectral_grid || grid ? { spectral_grid: grid } : {}),
    ...(Object.keys(view).length ? { acquisition: view } : {}),
    ...(outputs && outputs.join() !== (run.outputs ?? []).join() ? { outputs } : {}),
  };
}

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
