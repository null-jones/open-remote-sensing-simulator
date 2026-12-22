/** What limits a picture, as caveats: a short title each, the run's own words inside. */
import type { Caveat, Severity } from '../ui';

const TITLES: [RegExp, string, Severity][] = [
  [/^Preview:/, 'Preview quality', 'caution'],
  [/^The sun comes from/, 'Sun from the run', 'note'],
  [/^Layout:/, 'Scene layout', 'caution'],
  [/^Leaf transmittance/, 'Leaf transmittance', 'note'],
  [/^Renderer:/, 'Renderer warnings', 'caution'],
  [/^Typed-in leaves/, 'Opaque leaves', 'caution'],
  [/^Typed-in spectra|^Illustrative spectra/, 'Typed-in spectra', 'caution'],
  [/^Noise|noise/, 'Noise', 'note'],
  [/[Ff]ill(ed)? /, 'Filled spectra', 'note'],
  [/^No gas absorption/, 'No gas absorption', 'caution'],
  [/^The solar spectrum is a synthetic/, 'Synthetic sun', 'caution'],
  [/^Surroundings|surroundings/, 'Surroundings', 'note'],
  [/^One view angle/, 'One view angle', 'note'],
  [/^surface_reflectance/, 'Albedo, not image', 'note'],
  [/blur/i, 'Blur', 'note'],
];

/** A title and severity for one of the run's notes; an unknown one is named by its first words. */
export function titleOf(note: string): { title: string; severity: Severity } {
  const known = TITLES.find(([pattern]) => pattern.test(note));
  if (known) return { title: known[1], severity: known[2] };
  const words = note.split(/[\s:]+/).slice(0, 3);
  return { title: words.join(' ').replace(/[.,;]$/, ''), severity: 'note' };
}

export function caveatsOf(notes: readonly string[], partial: boolean): Caveat[] {
  const found = notes.map((note) => ({ ...titleOf(note), detail: <p>{note}</p> }));
  if (partial)
    found.unshift({
      title: 'Incomplete',
      severity: 'bad',
      detail: <p>The job that wrote this did not succeed: it may be incomplete.</p>,
    });
  // A title stands for one caveat: further notes of the same kind join it.
  const byTitle = new Map<string, Caveat>();
  for (const item of found) {
    const before = byTitle.get(item.title);
    byTitle.set(
      item.title,
      before
        ? {
            ...before,
            detail: (
              <>
                {before.detail}
                {item.detail}
              </>
            ),
          }
        : item,
    );
  }
  return [...byTitle.values()];
}
