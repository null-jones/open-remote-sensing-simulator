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

/** What of a run is fitted to its sensor and comes back with it. */
export type Fitted = { sensor_altitude_m?: number; spectral_grid?: unknown };

export const fittedOf = (run: Run): Fitted => ({
  sensor_altitude_m: run.acquisition?.sensor_altitude_m ?? undefined,
  spectral_grid: run.spectral_grid ?? undefined,
});

/**
 * What a sensor was left with, if it may come back: only when the run still holds what the last
 * switch wrote. Otherwise somebody has set these since, and theirs stands.
 */
export function restorable(run: Run, left?: Fitted, wrote?: Fitted): Fitted | undefined {
  if (!left || !wrote) return undefined;
  return JSON.stringify(fittedOf(run)) === JSON.stringify(wrote) ? left : undefined;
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

/** A preset is a satellite: it flies at its own orbit and looks straight down. */
const isSatellite = (choice: SensorChoice) => 'preset' in choice;

/** Whether turning to `choice` takes a tilt of the view away. */
export const dropsView = (run: Run, choice: SensorChoice) =>
  isSatellite(choice) &&
  (run.acquisition?.view_zenith_deg != null || run.acquisition?.view_azimuth_deg != null);

/**
 * The merge patch that turns a run to another sensor. What was fitted to the sensor before goes
 * with it: the spectral grid, the altitude it was flown at, raw numbers if the new one cannot
 * give them, and for a satellite the tilt. With `before`, the altitude and grid that the new
 * sensor had when it was left come back.
 */
export function sensorPatch(run: Run, choice: SensorChoice, numbers: boolean, before?: Fitted) {
  const view: Record<string, number | null> = {};
  const altitude = before?.sensor_altitude_m ?? null;
  if (altitude !== (run.acquisition?.sensor_altitude_m ?? null))
    view['sensor_altitude_m'] = altitude;
  if (dropsView(run, choice)) {
    view['view_zenith_deg'] = null;
    view['view_azimuth_deg'] = null;
  }
  const outputs = numbers ? run.outputs : run.outputs?.filter((o) => o !== 'dn');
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
