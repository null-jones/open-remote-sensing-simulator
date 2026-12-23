/** Screen = image * scale + offset (CSS pixels). */
export interface View {
  scale: number;
  x: number;
  y: number;
}
export interface Size {
  width: number;
  height: number;
}
export interface Rect {
  row: number;
  col: number;
  rows: number;
  cols: number;
}

export const MIN_SCALE = 0.02;
export const MAX_SCALE = 80;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function fit(image: Size, stage: Size, margin = 16): View {
  const scale = clamp(
    Math.min((stage.width - 2 * margin) / image.width, (stage.height - 2 * margin) / image.height),
    MIN_SCALE,
    MAX_SCALE,
  );
  return {
    scale,
    x: (stage.width - image.width * scale) / 2,
    y: (stage.height - image.height * scale) / 2,
  };
}

/** Zoom by `factor`, keeping the image point under (px, py) where it is. */
export function zoomAt(view: View, factor: number, px: number, py: number): View {
  const scale = clamp(view.scale * factor, MIN_SCALE, MAX_SCALE);
  const k = scale / view.scale;
  return { scale, x: px - (px - view.x) * k, y: py - (py - view.y) * k };
}

export function toPixel(view: View, px: number, py: number) {
  return {
    col: Math.floor((px - view.x) / view.scale),
    row: Math.floor((py - view.y) / view.scale),
  };
}

export const inside = (p: { row: number; col: number }, image: Size) =>
  p.row >= 0 && p.col >= 0 && p.row < image.height && p.col < image.width;

/** The pixels of the image covered by a drag from `a` to `b` (inclusive). */
export function rectFrom(
  a: { row: number; col: number },
  b: { row: number; col: number },
  image: Size,
): Rect {
  const row = clamp(Math.min(a.row, b.row), 0, image.height - 1);
  const col = clamp(Math.min(a.col, b.col), 0, image.width - 1);
  const bottom = clamp(Math.max(a.row, b.row), 0, image.height - 1);
  const right = clamp(Math.max(a.col, b.col), 0, image.width - 1);
  return { row, col, rows: bottom - row + 1, cols: right - col + 1 };
}

/** Move the view just enough to show a pixel. */
export function reveal(view: View, row: number, col: number, stage: Size, pad = 24): View {
  const left = col * view.scale + view.x;
  const top = row * view.scale + view.y;
  let { x, y } = view;
  if (left < pad) x += pad - left;
  else if (left + view.scale > stage.width - pad) x -= left + view.scale - (stage.width - pad);
  if (top < pad) y += pad - top;
  else if (top + view.scale > stage.height - pad) y -= top + view.scale - (stage.height - pad);
  return { ...view, x, y };
}

export function ticks(min: number, max: number, count: number): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / Math.max(1, count);
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw)!;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step)
    out.push(Number(v.toPrecision(12)));
  return out;
}

export function format(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined) return '—';
  if (value === 0) return '0';
  const size = Math.abs(value);
  if (size >= 1e5 || size < 1e-3) return value.toExponential(digits - 1);
  return String(Number(value.toPrecision(digits)));
}

/** A number to exactly three significant digits, zeros kept, so that a column lines up. */
export function threeDigits(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—';
  const size = Math.abs(value);
  if (size !== 0 && (size >= 1e5 || size < 1e-3)) return value.toExponential(2);
  return size >= 1000 ? value.toFixed(0) : value.toPrecision(3);
}

export function nearestBand(wavelengths: number[], nm: number): number {
  let best = 0;
  wavelengths.forEach((w, i) => {
    if (Math.abs(w - nm) < Math.abs(wavelengths[best]! - nm)) best = i;
  });
  return best;
}

export const PRESETS = [
  { id: 'true', label: 'True colour', nm: [640, 550, 470] },
  { id: 'cir', label: 'Colour infrared', nm: [860, 650, 550] },
  { id: 'agri', label: 'Agriculture', nm: [1650, 860, 650] },
  { id: 'swir', label: 'Short-wave IR', nm: [2200, 1650, 860] },
] as const;

/** Presets whose every wavelength this band set reaches, as distinct band indices. */
export function presetsFor(wavelengths: number[], trueColour?: readonly number[] | null) {
  return PRESETS.flatMap((preset): { id: string; label: string; bands: number[] }[] => {
    // Which bands make true colour is the service's to say, as for quicklook.png.
    if (preset.id === 'true')
      return trueColour ? [{ id: preset.id, label: preset.label, bands: [...trueColour] }] : [];
    const bands = preset.nm.map((nm) => nearestBand(wavelengths, nm));
    const close = bands.every((b, i) => Math.abs(wavelengths[b]! - preset.nm[i]!) <= 80);
    const { id, label } = preset;
    return close && new Set(bands).size === 3 ? [{ id, label, bands }] : [];
  });
}

/** The unit as written on screen. Unit "1" is a fraction only for reflectance. */
export const unitLabel = (unit: string, kind?: string) =>
  unit === '1'
    ? kind === 'reflectance'
      ? 'fraction'
      : 'dimensionless'
    : unit.replaceAll('m-2', 'm⁻²').replaceAll('sr-1', 'sr⁻¹').replaceAll('nm-1', 'nm⁻¹');

/** The size on screen of a bitmap whose pixels each cover `downsample` source pixels. */
export const drawnSize = (bitmap: Size, downsample: number, scale: number): Size => ({
  width: bitmap.width * downsample * scale,
  height: bitmap.height * downsample * scale,
});

/** Bands further apart than this are not joined. */
const GAP_NM = 150;

/**
 * The stretches of a curve that may be drawn as one line: indices into values given in
 * wavelength order. A missing value ends one, and so does a wide gap between bands (where `x` is in
 * nanometres): a line across it would claim values that nothing measured.
 */
export function lineRuns(
  x: readonly number[],
  values: readonly (number | null)[],
  inNm: boolean,
): number[][] {
  const out: number[][] = [];
  let run: number[] = [];
  values.forEach((v, i) => {
    if (run.length && (v === null || (inNm && x[i]! - x[i - 1]! > GAP_NM))) {
      out.push(run);
      run = [];
    }
    if (v !== null) run.push(i);
  });
  if (run.length) out.push(run);
  return out;
}
