/** How large the images of a set are drawn, so that they fill the room they have. */
import { useLayoutEffect, useState, type RefObject } from 'react';

/** Above this an image shows nothing more. */
export const MOST_PX = 512;

/** The largest side at which `n` squares fit into `width` × `height`, no smaller than `least`
 * (then the room scrolls) and no larger than the width. */
export function tileSide(n: number, width: number, height: number, gap: number, least: number) {
  const most = Math.max(least, Math.min(MOST_PX, Math.floor(width)));
  for (let side = most; side > least; side -= 1) {
    const across = Math.floor((width + gap) / (side + gap));
    const down = Math.floor((height + gap) / (side + gap));
    if (across >= 1 && across * down >= n) return side;
  }
  return least;
}

/** The side to draw at, for the box `ref` is inside (its padding taken off). */
export function useTiles(
  ref: RefObject<HTMLElement | null>,
  n: number,
  gap: number,
  least: number,
) {
  const [side, setSide] = useState(least);
  useLayoutEffect(() => {
    const room = ref.current?.parentElement;
    if (!room) return;
    const measure = () => {
      const style = getComputedStyle(room);
      const width =
        room.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      const height =
        room.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
      if (width > 0) setSide(tileSide(n, width, height, gap, least));
    };
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(room);
    return () => watch.disconnect();
  }, [ref, n, gap, least]);
  return side;
}

/** The size of picture to ask for: what the screen shows it at, in steps the server can keep. */
export const askFor = (side: number) =>
  Math.min(1024, Math.max(128, Math.ceil((side * (window.devicePixelRatio || 1)) / 128) * 128));
