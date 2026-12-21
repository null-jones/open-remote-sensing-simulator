import { diff3Merge } from 'node-diff3';

export type Hunk =
  { type: 'same'; lines: string[] } | { type: 'clash'; mine: string[]; theirs: string[] };

/** A three-way, line by line merge of two edits of `base`. */
export function merge(mine: string, base: string, theirs: string): Hunk[] {
  const regions = diff3Merge(mine.split('\n'), base.split('\n'), theirs.split('\n'), {
    excludeFalseConflicts: true,
  });
  return regions.flatMap((r): Hunk[] =>
    r.ok ? [{ type: 'same', lines: r.ok }] : byLine(r.conflict!.a, r.conflict!.o, r.conflict!.b),
  );
}

/**
 * Edits to neighbouring lines arrive as one clash. When nobody added or removed a line, settle
 * each line by itself, so that only a line both changed is asked about.
 */
function byLine(mine: string[], base: string[], theirs: string[]): Hunk[] {
  if (mine.length !== base.length || theirs.length !== base.length)
    return [{ type: 'clash', mine, theirs }];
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
    } else out.push({ type: 'clash', mine: [a], theirs: [b] });
  });
  return out;
}

export function resolve(hunks: Hunk[], choices: ('mine' | 'theirs')[]): string {
  let clash = 0;
  return hunks
    .flatMap((h) => {
      if (h.type === 'same') return h.lines;
      const pick = choices[clash++] ?? 'mine';
      return pick === 'mine' ? h.mine : h.theirs;
    })
    .join('\n');
}
