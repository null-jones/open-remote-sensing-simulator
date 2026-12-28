/** Where focus goes when what had it is replaced: said before the change, taken once it is
 * there. */
import { useEffect, useRef } from 'react';

let wanted: string | undefined;

export const focusNext = (selector: string) => void (wanted = selector);

/** Takes it where it is there; `onArrival` is for a page that appears with focus nowhere. */
export function useFocusNext(onArrival?: string) {
  const arrived = useRef(false);
  useEffect(() => {
    const nowhere = !arrived.current && document.activeElement === document.body;
    arrived.current = true;
    const selector = wanted ?? (nowhere ? onArrival : undefined);
    const found = selector ? document.querySelector<HTMLElement>(selector) : null;
    if (!found) return;
    found.focus();
    wanted = undefined;
  });
}
