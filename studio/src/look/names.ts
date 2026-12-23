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

/** The one value of a spectrum that is the same in every band, as of a calibration panel. */
export function flatLevel(values: readonly (number | null)[] | undefined): number | undefined {
  const found = values?.filter((v): v is number => v !== null) ?? [];
  if (!found.length || Math.max(...found) - Math.min(...found) > 0.005) return undefined;
  return found[0];
}

/** Names that are shared get the reflectance, where it is flat: "Panel 5 %" and "Panel 60 %". */
export function tellApart(names: readonly string[], levels: readonly (number | undefined)[]) {
  return names.map((name, i) => {
    const level = levels[i];
    const shared = names.indexOf(name) !== names.lastIndexOf(name);
    return shared && level !== undefined ? `${name} ${Math.round(level * 100)} %` : name;
  });
}
