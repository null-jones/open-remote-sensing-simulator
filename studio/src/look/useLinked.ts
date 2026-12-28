/** A canvas's view, kept as the part of the ground in view, so that it can be shared. */
import { useCallback, useMemo, useState } from 'react';

import type { Size, View } from '../viewer/math';
import { gazeOf, viewOf, type Gaze, type Place } from './place';

export function useLinked(place: Place, gaze: Gaze | null, setGaze: (gaze: Gaze | null) => void) {
  const [fitted, setFitted] = useState<View | null>(null);
  const [size, setSize] = useState<Size>();
  // With a gaze the view follows from it and from the size; without one the canvas fits itself.
  const view = useMemo(
    () => (gaze ? (size ? viewOf(gaze, size, place) : null) : fitted),
    [gaze, size, place, fitted],
  );
  const onView = useCallback(
    (next: View, byItself?: boolean) => {
      if (byItself) setFitted(next);
      else if (size) setGaze(gazeOf(next, size, place));
    },
    [size, place, setGaze],
  );
  const onFit = useCallback(() => setGaze(null), [setGaze]);
  return { view, onView, onSize: setSize, onFit, anchored: gaze !== null };
}
