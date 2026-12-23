/** Where a run's sun comes from, and so which document a change of it is written to. */
export type Place = { latitude_deg: number; longitude_deg: number; height_m?: number };

type Run = {
  acquisition?: {
    time_utc?: string | null;
    place?: Place | null;
    solar_zenith_deg?: number | null;
    solar_azimuth_deg?: number | null;
  } | null;
};
type Scene = {
  origin?: Place | null;
  sun: { type: string; time_utc?: string; solar_zenith_deg?: number; solar_azimuth_deg?: number };
};

export type Change = { in: 'run' | 'scene'; patch: Record<string, unknown> };

/** A change made from the sun as it is by then: a value typed a moment ago is not on the screen
 * yet, and a place or a time is written whole. */
export type Make = (now: Sun) => Change | undefined;

export type Sun =
  | {
      mode: 'time';
      in: 'run' | 'scene';
      time: string;
      place: Place | undefined;
      setTime: (time: string) => Change;
      setPlace: (place: Place) => Change;
    }
  | {
      mode: 'angles';
      in: 'run' | 'scene';
      zenith: number;
      azimuth: number;
      set: (angles: { solar_zenith_deg?: number; solar_azimuth_deg?: number }) => Change;
    };

/** The same order as `effective_acquisition`: the run's angles, its time, then the scene's sun. */
export function sunOf(run: Run, scene: Scene): Sun {
  const a = run.acquisition ?? {};
  const inRun = (acquisition: object): Change => ({ in: 'run', patch: { acquisition } });
  if (a.solar_zenith_deg != null)
    return {
      mode: 'angles',
      in: 'run',
      zenith: a.solar_zenith_deg,
      azimuth: a.solar_azimuth_deg!,
      set: inRun,
    };
  const time = a.time_utc ?? (scene.sun.type === 'time' ? scene.sun.time_utc : undefined);
  if (time !== undefined) {
    const where = a.time_utc != null ? 'run' : 'scene';
    return {
      mode: 'time',
      in: where,
      time,
      place: a.place ?? scene.origin ?? undefined,
      setTime: (time_utc) =>
        where === 'run' ? inRun({ time_utc }) : { in: 'scene', patch: { sun: { time_utc } } },
      // A place the run gives, or a time it gives, keeps the place with the run.
      setPlace: (place) =>
        a.place || where === 'run' ? inRun({ place }) : { in: 'scene', patch: { origin: place } },
    };
  }
  return {
    mode: 'angles',
    in: 'scene',
    zenith: scene.sun.solar_zenith_deg!,
    azimuth: scene.sun.solar_azimuth_deg!,
    set: (angles) => ({ in: 'scene', patch: { sun: angles } }),
  };
}
