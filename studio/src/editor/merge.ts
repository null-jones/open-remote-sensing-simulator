import { diff3Merge, diffIndices } from 'node-diff3';

export type Hunk =
  | { type: 'same'; lines: string[] }
  | { type: 'clash'; mine: string[]; theirs: string[]; base: string[] };

/** A three-way, line by line merge of two edits of `base`. */
export function merge(mine: string, base: string, theirs: string): Hunk[] {
  const regions = diff3Merge(mine.split('\n'), base.split('\n'), theirs.split('\n'), {
    excludeFalseConflicts: true,
  });
  return regions.flatMap((r): Hunk[] =>
    r.ok ? [{ type: 'same', lines: r.ok }] : byLine(r.conflict!.a, r.conflict!.o, r.conflict!.b),
  );
}

export type Choice = 'mine' | 'theirs' | 'both';

/** True when `side` only rewrote lines of `base` in place: nothing was added, removed or moved. */
const replaces = (base: string[], side: string[]) =>
  diffIndices(base, side).every((d) => d.buffer1[1] === d.buffer2[1]);

/**
 * Edits to neighbouring lines arrive as one clash. When both sides only rewrote lines, settle
 * each line by itself, so that only a line both changed is asked about.
 */
function byLine(mine: string[], base: string[], theirs: string[]): Hunk[] {
  if (!replaces(base, mine) || !replaces(base, theirs))
    return [{ type: 'clash', mine, theirs, base }];
  const out: Hunk[] = [];
  base.forEach((original, i) => {
    const a = mine[i]!;
    const b = theirs[i]!;
    const settled = a === original || a === b ? b : b === original ? a : undefined;
    const last = out[out.length - 1];
    if (settled !== undefined) {
      if (last?.type === 'same') last.lines.push(settled);
      else out.push({ type: 'same', lines: [settled] });
    } else if (last?.type === 'clash') {
      last.mine.push(a);
      last.theirs.push(b);
      last.base.push(original);
    } else out.push({ type: 'clash', mine: [a], theirs: [b], base: [original] });
  });
  return out;
}

/** The lines `side` added after all of `base`, or null if it did anything else. */
function added(side: string[], base: string[]): string[] | null {
  const kept = base.every((line, i) => side[i] === line);
  return kept && side.length > base.length ? side.slice(base.length) : null;
}

/**
 * Both edits of one clash, or null when they cannot both be kept: that needs one side to have only
 * added lines. Theirs comes first, except that lines added by them follow your rewrite.
 */
export function both(clash: Extract<Hunk, { type: 'clash' }>): string[] | null {
  const mine = added(clash.mine, clash.base);
  if (mine) return [...clash.theirs, ...mine];
  const theirs = added(clash.theirs, clash.base);
  return theirs ? [...clash.mine, ...theirs] : null;
}

/** The text that results from these choices. */
export function resolve(hunks: Hunk[], choices: Choice[]): string {
  let clash = 0;
  return hunks
    .flatMap((h) => {
      if (h.type === 'same') return h.lines;
      const pick = choices[clash++] ?? 'mine';
      if (pick === 'both') return both(h) ?? h.mine;
      return pick === 'mine' ? h.mine : h.theirs;
    })
    .join('\n');
}
