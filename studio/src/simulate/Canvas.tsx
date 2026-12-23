import { useEffect, useRef } from 'react';

/** How long a change of the picture takes, from the design's own token (0 for less motion). */
const moveMs = (element: Element) => {
  const value = getComputedStyle(element).getPropertyValue('--ui-move').trim();
  return value.endsWith('ms') ? parseFloat(value) : parseFloat(value) * 1000 || 0;
};

/**
 * The picture, drawn on one canvas so that a new one never blanks the old: what changed (the
 * newly finished tiles) fades in over the old pixels, the rest does not move.
 */
export function Canvas(props: { image: ImageBitmap; label: string; version: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { image } = props;
  useEffect(() => {
    const canvas = ref.current!;
    const same = canvas.width === image.width && canvas.height === image.height;
    const before = same && canvas.dataset['drawn'] ? document.createElement('canvas') : undefined;
    if (before) {
      before.width = image.width;
      before.height = image.height;
      before.getContext('2d')!.drawImage(canvas, 0, 0);
    } else {
      canvas.width = image.width;
      canvas.height = image.height;
    }
    const context = canvas.getContext('2d', { willReadFrequently: false })!;
    const duration = before ? moveMs(canvas) : 0;
    const paint = (part: number) => {
      context.globalAlpha = 1;
      if (before && part < 1) context.drawImage(before, 0, 0);
      context.globalAlpha = part;
      context.drawImage(image, 0, 0);
      context.globalAlpha = 1;
      canvas.dataset['drawn'] = 'true';
    };
    if (!duration) {
      paint(1);
      return;
    }
    let frame = 0;
    let start: number | undefined;
    const step = (now: number) => {
      start ??= now;
      const part = Math.min(1, (now - start) / duration);
      paint(part);
      if (part < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [image]);
  return <canvas ref={ref} role="img" aria-label={props.label} data-version={props.version} />;
}
