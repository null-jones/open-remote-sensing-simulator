import { useEffect, useRef } from 'react';

/** A value as of the last render, for a clean-up that runs when the component goes. */
export function useLatest<T>(value: T) {
  const latest = useRef(value);
  useEffect(() => {
    latest.current = value;
  });
  return latest;
}
