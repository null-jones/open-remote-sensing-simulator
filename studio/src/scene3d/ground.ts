// The height of a drawn terrain under any point: what is laid on it (the sensor's footprint, the
// pins, the surroundings) follows the very triangles that are drawn. No three.js here.

/** Triangles of a ground mesh in the view's axes (x east, y up, z south). */
export class GroundHeights {
  private cells: Uint32Array[] = [];
  private low = [Infinity, Infinity];
  private size = 1;
  private across = 1;
  private down = 1;

  constructor(
    private positions: ArrayLike<number>,
    private indices: ArrayLike<number>,
  ) {
    const faces = indices.length / 3;
    const high = [-Infinity, -Infinity];
    for (let v = 0; v < positions.length; v += 3) {
      this.low[0] = Math.min(this.low[0]!, positions[v]!);
      this.low[1] = Math.min(this.low[1]!, positions[v + 2]!);
      high[0] = Math.max(high[0]!, positions[v]!);
      high[1] = Math.max(high[1]!, positions[v + 2]!);
    }
    if (!faces) return;
    const [wide, deep] = [high[0]! - this.low[0]!, high[1]! - this.low[1]!];
    // About two triangles a square.
    this.size = Math.max(Math.sqrt((wide * deep * 2) / faces), 1e-6);
    this.across = Math.floor(wide / this.size) + 1;
    this.down = Math.floor(deep / this.size) + 1;
    const held: number[][] = Array.from({ length: this.across * this.down }, () => []);
    for (let f = 0; f < faces; f += 1) {
      const xs = [0, 1, 2].map((k) => positions[3 * indices[3 * f + k]!]!);
      const zs = [0, 1, 2].map((k) => positions[3 * indices[3 * f + k]! + 2]!);
      const [i0, i1] = [this.column(Math.min(...xs)), this.column(Math.max(...xs))];
      const [j0, j1] = [this.row(Math.min(...zs)), this.row(Math.max(...zs))];
      for (let j = j0; j <= j1; j += 1)
        for (let i = i0; i <= i1; i += 1) held[j * this.across + i]!.push(f);
    }
    this.cells = held.map((list) => Uint32Array.from(list));
  }

  private column(x: number) {
    return Math.min(Math.max(Math.floor((x - this.low[0]!) / this.size), 0), this.across - 1);
  }

  private row(z: number) {
    return Math.min(Math.max(Math.floor((z - this.low[1]!) / this.size), 0), this.down - 1);
  }

  /** The height of the ground at `(x, z)`; off the mesh, that of the nearest edge of the
   * nearest triangle of its square, else of the nearest vertex. */
  height(x: number, z: number): number {
    const p = this.positions;
    let nearest = Infinity;
    let beside = 0;
    for (const f of this.cells[this.row(z) * this.across + this.column(x)] ?? []) {
      const [a, b, c] = [0, 1, 2].map((k) => 3 * this.indices[3 * f + k]!) as [
        number,
        number,
        number,
      ];
      const [ux, uz, uy] = [p[b]! - p[a]!, p[b + 2]! - p[a + 2]!, p[b + 1]! - p[a + 1]!];
      const [vx, vz, vy] = [p[c]! - p[a]!, p[c + 2]! - p[a + 2]!, p[c + 1]! - p[a + 1]!];
      const area = ux * vz - uz * vx;
      if (area === 0) continue;
      const s = ((x - p[a]!) * vz - (z - p[a + 2]!) * vx) / area;
      const t = (ux * (z - p[a + 2]!) - uz * (x - p[a]!)) / area;
      if (s >= -1e-6 && t >= -1e-6 && s + t <= 1 + 1e-6) return p[a + 1]! + s * uy + t * vy;
      for (const v of [a, b, c]) {
        const away = Math.hypot(p[v]! - x, p[v + 2]! - z);
        if (away < nearest) [nearest, beside] = [away, p[v + 1]!];
      }
    }
    if (nearest < Infinity) return beside;
    for (let v = 0; v < p.length; v += 3) {
      const away = Math.hypot(p[v]! - x, p[v + 2]! - z);
      if (away < nearest) [nearest, beside] = [away, p[v + 1]!];
    }
    return beside;
  }

  /** How near the ground comes to a point, to within the spacing of the vertices looked at:
   * what the near plane must not cut. */
  distance(x: number, y: number, z: number): number {
    const p = this.positions;
    const step = Math.max(1, Math.floor(p.length / 3 / 20_000));
    let nearest = Infinity;
    for (let v = 0; v < p.length; v += 3 * step)
      nearest = Math.min(nearest, Math.hypot(p[v]! - x, p[v + 1]! - y, p[v + 2]! - z));
    return Math.max(nearest - this.size * Math.sqrt(step), 0);
  }
}

/** `count + 1` points from `a` to `b` in plan. */
export function between(
  a: readonly number[],
  b: readonly number[],
  count: number,
): [number, number][] {
  return Array.from({ length: count + 1 }, (_, i) => [
    a[0]! + ((b[0]! - a[0]!) * i) / count,
    a[1]! + ((b[1]! - a[1]!) * i) / count,
  ]);
}
