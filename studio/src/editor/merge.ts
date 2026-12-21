import { diff3Merge } from 'node-diff3';

export type Hunk =
  { type: 'same'; lines: string[] } | { type: 'clash'; mine: string[]; theirs: string[] };

/** A three-way, line by line merge of two edits of `base`. */
export function merge(mine: string, base: string, theirs: string): Hunk[] {
  const regions = diff3Merge(mine.split('\n'), base.split('\n'), theirs.split('\n'), {
    excludeFalseConflicts: true,
  });
  return regions.map((r) =>
    r.ok
      ? { type: 'same', lines: r.ok }
      : { type: 'clash', mine: r.conflict!.a, theirs: r.conflict!.b },
  );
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
