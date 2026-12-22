import { describe, expect, it } from 'vitest';

import { entries, entryAt, lineOf } from './links';

const SCENE = `kind: scene
ground:
  material: asphalt
objects:
  car_1:
    geometry: {type: box, size_m: [1, 2, 3]}
    material: red
  "shed": {geometry: {type: box, size_m: [1, 1, 1]}}
scatter:
  cars:
    count: 3
materials:
  asphalt: {reflectance: 0.1}
`;

describe('where objects are written', () => {
  it('finds the block, flow and scatter entries', () => {
    expect(entries(SCENE).map((e) => e.id)).toEqual(['ground', 'car_1', 'shed', 'cars']);
    expect(lineOf(SCENE, 'car_1')).toBe(5);
    expect(lineOf(SCENE, 'shed')).toBe(8);
    expect(lineOf(SCENE, 'ground')).toBe(2);
    expect(lineOf(SCENE, 'nothing')).toBeUndefined();
  });
  it('takes a scattered copy to its entry', () => {
    expect(lineOf(SCENE, 'cars-0002')).toBe(10);
  });
  it('says which object a line belongs to', () => {
    expect(entryAt(SCENE, 7)).toBe('car_1');
    expect(entryAt(SCENE, 11)).toBe('cars');
    expect(entryAt(SCENE, 13)).toBeUndefined();
  });
  it('reads JSON too', () => {
    const json = JSON.stringify({ objects: { a: { instance_id: 1 } } }, null, 2);
    expect(lineOf(json, 'a')).toBe(3);
  });
});
