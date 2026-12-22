import { describe, expect, it } from 'vitest';

import { materialName } from './names';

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
