/** Short words for a generated form field: the name, with its unit (CLAUDE.md "Units") apart. */
const UNITS = new Set(['s', 'm', 'nm', 'deg', 'px', 'mb', 'gb']);

export function fieldLabel(name: string): string {
  const words = name.split('_');
  const unit = words.length > 1 && UNITS.has(words.at(-1)!) ? words.pop() : undefined;
  const text = words.join(' ');
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}${unit ? ` (${unit})` : ''}`;
}

/** A parameter's description as text on screen: reStructuredText's quoting taken off. */
export const fieldHelp = (description: string) => description.replaceAll('``', '');
