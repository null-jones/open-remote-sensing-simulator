/** What limits a picture, as caveats: a short title each, the run's own words inside. */
import { Technical } from '../components/Technical';
import type { Provides } from '../getdata/data';
import { GetData } from '../getdata/GetData';
import type { Caveat } from '../ui';

/** `key_caveats` of a run's result, which the API's description leaves open. */
export interface KeyCaveat {
  code: string;
  severity: 'note' | 'caution';
  text: string;
  /** The same for someone who does not write documents; empty where `text` is that already. */
  plain?: string;
}

/** By the service's code. The severity is the service's too. */
const TITLES: Record<string, string> = {
  preview: 'Preview quality',
  typed_spectra: 'Typed-in spectra',
  no_gas_absorption: 'No gas absorption',
  gas_table_gaps: 'Missing gases',
  synthetic_sun: 'Synthetic sun',
  surroundings: 'Surroundings',
  sun_from_run: 'Sun from the run',
  assumed_heights: 'Assumed heights',
  opaque_leaves: 'Opaque leaves',
  one_view_angle: 'One view angle',
  noise: 'Noise',
  filled_spectra: 'Filled spectra',
  blur: 'Blur',
  glint: 'Glint',
  layer_surface_reflectance: 'Albedo, not image',
  terrain_elevation: 'Elevation data',
  terrain_shadows: 'Missing shadows',
  terrain_heights: 'Terrain heights',
};

/** Caveats whose cause data can be fetched, for the next run. */
const CURE: Record<string, Provides> = { no_gas_absorption: 'gas', synthetic_sun: 'sun' };

/**
 * The caveats of a run's result. Runs from before the codes have only sentences (`warnings`),
 * which are shown together as run notes.
 */
export function caveatsOf(
  coded: readonly KeyCaveat[] | undefined,
  warnings: readonly string[],
  partial: boolean,
): Caveat[] {
  const given = coded?.length
    ? coded.map((c) => ({
        title: TITLES[c.code] ?? c.code.replaceAll('_', ' '),
        severity: c.severity,
        detail: (
          <>
            <p>{c.plain || c.text}</p>
            {c.plain && c.plain !== c.text && (
              <Technical>
                <p>
                  <code>{c.code}</code>: {c.text}
                </p>
              </Technical>
            )}
            {CURE[c.code] && <GetData kinds={[CURE[c.code]!]} />}
          </>
        ),
      }))
    : warnings.map((text) => ({
        // Runs from before the plain words: their sentences are written for documents.
        title: 'Run notes',
        severity: 'note' as const,
        detail: (
          <Technical>
            <p>{text}</p>
          </Technical>
        ),
      }));
  const found: Caveat[] = partial
    ? [
        {
          title: 'Incomplete',
          severity: 'bad',
          detail: <p>The job that wrote this did not succeed: it may be incomplete.</p>,
        },
        ...given,
      ]
    : given;
  // A title stands for one caveat: further notes of the same kind join it.
  const byTitle = new Map<string, Caveat>();
  for (const item of found) {
    const before = byTitle.get(item.title);
    byTitle.set(
      item.title,
      before
        ? {
            ...before,
            detail: (
              <>
                {before.detail}
                {item.detail}
              </>
            ),
          }
        : item,
    );
  }
  return [...byTitle.values()];
}
