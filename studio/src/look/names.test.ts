import { describe, expect, it } from 'vitest';

import { flatLevel, materialName, tellApart } from './names';

describe('materialName', () => {
  it('says it in the order a person would', () => {
    expect(materialName('grass_thin')).toBe('Thin grass');
    expect(materialName('illustrative_car_white')).toBe('White car');
    expect(materialName('illustrative_asphalt')).toBe('Asphalt');
    expect(materialName('illustrative_line_paint')).toBe('Line paint');
    expect(materialName('illustrative_yellow_paint')).toBe('Yellow paint');
    expect(materialName('water')).toBe('Water');
  });
});

describe('tellApart', () => {
  it('adds the reflectance to names that are shared, where the spectrum is flat', () => {
    const levels = [undefined, flatLevel([0.6, 0.6, null]), flatLevel([0.05, 0.05])];
    expect(tellApart(['Ground', 'Panel', 'Panel'], levels)).toEqual([
      'Ground',
      'Panel 60 %',
      'Panel 5 %',
    ]);
    // One of a kind needs nothing, and a spectrum with a shape has no one value.
    expect(tellApart(['Panel'], [0.6])).toEqual(['Panel']);
    expect(flatLevel([0.1, 0.4])).toBeUndefined();
    expect(flatLevel(undefined)).toBeUndefined();
  });
});
