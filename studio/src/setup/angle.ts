/** A latitude or longitude as typed. Pure, so that the hemispheres can be tested. */

/** The two hemispheres of an angle: the positive one first. */
export type Hemispheres = readonly ['N', 'S'] | readonly ['E', 'W'];

const PATTERN = /^\s*([nsew])?\s*([+\-−])?\s*(\d+(?:\.\d*)?|\.\d+)\s*°?\s*([nsew])?\s*$/i;

/**
 * Signed degrees, north and east positive. A minus sign always means south or west, whatever
 * stood there; a letter says which side; a bare number stays on the side of `current`.
 */
export function readAngle(
  text: string,
  [plus, minus]: Hemispheres,
  limit: number,
  current: number,
): { value: number } | { problem: string } {
  const match = PATTERN.exec(text.replace(',', '.'));
  const [, before, sign, digits, after] = match ?? [];
  const letter = (before ?? after)?.toUpperCase();
  if (!match || (before && after) || (letter && letter !== plus && letter !== minus))
    return { problem: `A number, with ${plus} or ${minus}` };
  const negative = sign === '-' || sign === '−';
  if (negative && letter === plus) return { problem: `Minus means ${minus}` };
  const size = Number(digits);
  if (size > limit) return { problem: `At most ${limit}` };
  const south = negative || letter === minus || (!letter && sign !== '+' && current < 0);
  return { value: south && size ? -size : size };
}
