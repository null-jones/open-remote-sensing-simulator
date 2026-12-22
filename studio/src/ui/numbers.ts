/** How numbers are written and read. No locale: a point is the decimal mark everywhere, as in the
 * documents, so that a figure on screen can be typed into a file unchanged. */

/** U+202F, a narrow space that does not break, between a number and its unit. */
export const THIN = '\u202f';

/** A number with a fixed number of digits, U+2212 for minus; a dash when there is none. */
export function formatNumber(value: number | null | undefined, digits = 0): string {
  if (value == null || !Number.isFinite(value)) return '–';
  const text = Math.abs(value).toFixed(digits);
  return value < 0 && Number(text) !== 0 ? `−${text}` : text;
}

/** The unit as it follows its number: a degree sign stands close, anything else after a space. */
export const unitText = (unit: string) => (!unit ? '' : unit.startsWith('°') ? unit : THIN + unit);

export type Limits = { min: number; max: number; step: number };

/** How many decimals a step needs: 0.05 gives 2. */
export function decimals(step: number): number {
  const [mantissa = '', exponent = '0'] = step.toString().split('e');
  return Math.max(0, (mantissa.split('.')[1]?.length ?? 0) - Number(exponent));
}

/** The nearest allowed value: on a step counted from `min`, and never outside the limits. */
export function snap(value: number, { min, max, step }: Limits): number {
  const steps = Math.floor((max - min) / step + 1e-9);
  const k = Math.min(steps, Math.max(0, Math.round((value - min) / step)));
  return Number((min + k * step).toFixed(Math.max(decimals(step), decimals(min))));
}

export type Read = { value: number } | { problem: string };

/** What somebody typed. A value outside the limits is refused, not silently moved. */
export function readNumber(text: string, { min, max }: Pick<Limits, 'min' | 'max'>): Read {
  const plain = text.trim().replace('−', '-');
  if (!/^[+-]?(\d+\.?\d*|\.\d+)$/.test(plain)) return { problem: 'Enter a number' };
  const value = Number(plain);
  if (value < min || value > max) return { problem: `${plainNumber(min)} to ${plainNumber(max)}` };
  return { value };
}

/** A number as short as it can be written, for limits. */
export const plainNumber = (value: number) => String(value).replace('-', '−');
