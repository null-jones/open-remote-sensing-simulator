import { useRef } from 'react';

/** Stops a second click from starting the same thing before the first has re-rendered. */
export function useOnce() {
  const busy = useRef(false);
  return {
    start(run: () => void) {
      if (busy.current) return;
      busy.current = true;
      run();
    },
    done: () => {
      busy.current = false;
    },
  };
}
