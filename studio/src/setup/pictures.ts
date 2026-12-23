/** The shipped scenes' pictures (see pictures/CREDITS.md). */
const pictures = import.meta.glob<string>('./pictures/*.webp', {
  eager: true,
  import: 'default',
});

export const pictureOf = (scene: string) => pictures[`./pictures/${scene}.webp`];
