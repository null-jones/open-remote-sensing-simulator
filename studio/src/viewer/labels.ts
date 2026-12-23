/** Where the number of a mark goes: beside it, clear of every mark and number already there. */
export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

const overlap = (a: Box, b: Box) =>
  Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x)) *
  Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));

export function placeLabel(mark: Box, width: number, height: number, taken: readonly Box[]): Box {
  const gap = 3;
  const [left, right] = [mark.x - width - gap, mark.x + mark.width + gap];
  const [above, below] = [mark.y - height / 2, mark.y + mark.height - height / 2];
  const middle = mark.x + (mark.width - width) / 2;
  const places = [
    [right, above],
    [left, above],
    [right, below],
    [left, below],
    [middle, mark.y - height - gap],
    [middle, mark.y + mark.height + gap],
  ].map(([x, y]) => ({ x: x!, y: y!, width, height }));
  const covered = (box: Box) => taken.reduce((sum, t) => sum + overlap(box, t), 0);
  return places.reduce((best, box) => (covered(box) < covered(best) ? box : best));
}
