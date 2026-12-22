/** Where a note opens. Two things it must never cover: a picture, and what it explains. */

export type Box = { left: number; top: number; right: number; bottom: number };
export type Size = { width: number; height: number };
export type Spot = { left: number; top: number; width: number };

const GAP = 6;

export const overlap = (a: Box, b: Box): number =>
  Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) *
  Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

/**
 * The first free spot near the mark: below what the note is about, above it, right, left, then
 * anywhere along the right side of the window. Each is tried at every width. If none is free, the
 * spot that covers least, counting a picture four times.
 */
export function place(options: {
  mark: Box;
  about: Box;
  pictures: Box[];
  window: Size;
  /** The height the note needs at a width. */
  heightAt: (width: number) => number;
  widths?: number[];
}): Spot {
  const { mark, about, pictures, window: view, heightAt } = options;
  let best: { spot: Spot; cost: number } | undefined;
  for (const wanted of options.widths ?? [290, 380, 240]) {
    const width = Math.min(wanted, view.width - 2 * GAP);
    const height = heightAt(width);
    const lowest = Math.max(GAP, view.height - height - GAP);
    const x = clamp(mark.left - 10, GAP, view.width - width - GAP);
    const y = clamp(mark.top - 4, GAP, lowest);
    const side = view.width - width - 2 * GAP;
    const spots: [number, number][] = [
      [x, about.bottom + GAP],
      [x, about.top - GAP - height],
      [about.right + GAP, y],
      [about.left - GAP - width, y],
      [side, y],
      [side, clamp(about.bottom + GAP, GAP, lowest)],
      [side, GAP],
      [side, lowest],
    ];
    for (const [left, top] of spots) {
      const box = { left, top, right: left + width, bottom: top + height };
      const outside =
        left < GAP || top < GAP || box.right > view.width - GAP || box.bottom > view.height - GAP;
      if (outside && best) continue;
      const cost =
        (outside ? 1e9 : 0) +
        overlap(box, about) +
        4 * pictures.reduce((sum, picture) => sum + overlap(box, picture), 0);
      if (!best || cost < best.cost) best = { spot: { left, top, width }, cost };
      if (cost === 0) return best.spot;
    }
  }
  const { left, top, width } = best!.spot;
  return { left: Math.max(GAP, left), top: Math.max(GAP, top), width };
}
