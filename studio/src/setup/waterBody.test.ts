import { describe, expect, it } from 'vitest';

import { merged } from './documents';
import { amountIn, amountPatch, contentWith, kindPatch, type Water } from './waterBody';

const BLOOM: Water = {
  preset: 'cyanobacteria_bloom',
  salinity: 'fresh',
  content: {
    minerals_mg_l: 5,
    cyanobacteria: { chlorophyll_mg_m3: 100, phycocyanin_mg_m3: null },
  },
  bottom: { depth: 3 },
};

describe('the water of a scene', () => {
  it('WP-8.5b: another kind takes the content and salinity of the last with it', () => {
    const next = merged({ water: BLOOM }, kindPatch('coastal')) as { water: Water };
    expect(next.water).toEqual({ preset: 'coastal', bottom: { depth: 3 } });
  });

  it('WP-8.5b: one amount changes alone, a nested one too', () => {
    const next = merged({ water: BLOOM }, amountPatch('cyanobacteria.chlorophyll_mg_m3', 20)) as {
      water: Water;
    };
    expect(next.water.content).toEqual({
      minerals_mg_l: 5,
      cyanobacteria: { chlorophyll_mg_m3: 20, phycocyanin_mg_m3: null },
    });
    expect(contentWith(BLOOM, 'minerals_mg_l', -1)).toEqual({
      ...BLOOM.content,
      minerals_mg_l: -1,
    });
  });

  it('WP-8.5b: an amount the document has is read, one it leaves to the preset is not', () => {
    expect(amountIn(BLOOM, 'cyanobacteria.chlorophyll_mg_m3')).toBe(100);
    expect(amountIn(BLOOM, 'dissolved_440_per_m')).toBeUndefined();
    expect(amountIn({ content: null, bottom: { depth: 1 } }, 'minerals_mg_l')).toBeUndefined();
  });

  it('WP-8.5b: water with nothing in it takes its first amount', () => {
    const pure: Water = { preset: 'pure_water', content: null, bottom: { depth: 3 } };
    expect(contentWith(pure, 'cyanobacteria.chlorophyll_mg_m3', 9999)).toEqual({
      cyanobacteria: { chlorophyll_mg_m3: 9999 },
    });
  });
});
