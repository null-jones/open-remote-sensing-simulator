/** A material's identifier as a person would say it: `grass_thin` is "Thin grass". */
const BEFORE = new Set(
  'black blue dark dry green grey light lush new old polished red silver thin wet white yellow'.split(
    ' ',
  ),
);

export function materialName(id: string): string {
  const words = id.replace(/^illustrative_/, '').split('_');
  const last = words[words.length - 1]!;
  if (words.length > 1 && BEFORE.has(last)) words.unshift(words.pop()!);
  const text = words.join(' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}
