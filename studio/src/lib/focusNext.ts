/** Where focus goes when what had it is replaced: said before the change, taken once it is
 * there. */
import { useEffect } from 'react';

let wanted: string | undefined;

export const focusNext = (selector: string) => void (wanted = selector);

export function useFocusNext(otherwise?: string) {
  useEffect(() => {
    const at = document.activeElement;
    const selector = wanted ?? (at === document.body ? otherwise : undefined);
    const found = selector ? document.querySelector<HTMLElement>(selector) : null;
    if (!found) return;
    found.focus();
    wanted = undefined;
  });
}
