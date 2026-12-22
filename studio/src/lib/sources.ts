/** What Set up shows when the address names nothing: the first run, else the first scene. */
export function defaultSource<D extends { kind: string; name: string }>(
  documents: readonly D[],
): D | undefined {
  return documents.find((d) => d.kind === 'run') ?? documents.find((d) => d.kind === 'scene');
}
