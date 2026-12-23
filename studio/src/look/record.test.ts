import { describe, expect, it } from 'vitest';

import type { Schema } from '../api/client';
import { creditsOf, settingsOf, whenText } from './record';

const product = (extra: unknown) =>
  ({ provenance: { extra } }) as unknown as Schema<'ProductDetails'>;

describe('creditsOf', () => {
  it('lists the map data and each model, and nothing for a product with neither', () => {
    expect(creditsOf(product({}))).toEqual([]);
    const credits = creditsOf(
      product({
        scene_data: { source: 'OpenStreetMap', attribution: '© contributors', licence: 'ODbL' },
        assets: [{ title: 'A car', author: 'Someone', licence: 'CC-BY-4.0', source_url: 'u' }],
      }),
    );
    expect(credits.map((c) => [c.title, c.author, c.licence])).toEqual([
      ['OpenStreetMap', '© contributors', 'ODbL'],
      ['A car', 'Someone', 'CC-BY-4.0'],
    ]);
    expect(credits[1]!.source).toBe('u');
  });
});

describe('settingsOf', () => {
  it('names what the run recorded, else what its job was given', () => {
    const recorded = product({
      settings: { scene: 'Car park', sensor: 'Camera', air: 'Clear' },
      acquisition: { time_utc: '2024-06-21T10:30:00Z' },
    });
    expect(settingsOf(recorded)).toEqual(['Car park', 'Camera', '21 Jun 2024 10:30 UTC', 'Clear']);
    const old = product({ acquisition: { solar_zenith_deg: 30 } });
    expect(settingsOf(old, [{ kind: 'scene', name: 'lot' }])).toEqual(['lot', 'Sun 60° high']);
    expect(whenText(undefined)).toBeUndefined();
  });
});

describe('a record that is not as it should be', () => {
  it('is left out, not fatal', () => {
    expect(creditsOf(product({ assets: 'a car', scene_data: 7 }))).toEqual([]);
    expect(creditsOf(product({ assets: [null, 3, { title: 5 }] }))).toEqual([
      { title: 'Model', author: '', licence: '' },
    ]);
    expect(
      settingsOf(
        product({
          settings: { scene: { a: 1 }, sensor: 'S' },
          acquisition: { solar_zenith_deg: 'x' },
        }),
      ),
    ).toEqual(['S']);
  });
});
