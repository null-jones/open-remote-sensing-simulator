export type Shape = 'circle' | 'square' | 'diamond';

const SHAPES: Shape[] = ['circle', 'square', 'diamond'];

/** The shape of the pin or curve in place `slot`. */
export const shapeOf = (slot: number): Shape => SHAPES[slot % SHAPES.length]!;
