/** A few pixels around a pin, enlarged, with the pin's own pixel marked. */
import { useEffect, useRef } from 'react';

import type { Picture } from '../viewer/ImageCanvas';

const REACH = 7;
const CELL = 6;
const SIDE = (2 * REACH + 1) * CELL;

export function Loupe({ picture, row, col }: { picture?: Picture; row: number; col: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = canvas.current!.getContext('2d');
    if (!g) return;
    g.clearRect(0, 0, SIDE, SIDE);
    if (!picture) return;
    g.imageSmoothingEnabled = false;
    const d = picture.downsample;
    const n = 2 * REACH + 1;
    g.drawImage(
      picture.bitmap,
      (col - REACH) / d,
      (row - REACH) / d,
      n / d,
      n / d,
      0,
      0,
      SIDE,
      SIDE,
    );
    g.strokeStyle = '#000';
    g.lineWidth = 3;
    g.strokeRect(REACH * CELL, REACH * CELL, CELL, CELL);
    g.strokeStyle = '#fff';
    g.lineWidth = 1;
    g.strokeRect(REACH * CELL, REACH * CELL, CELL, CELL);
  }, [picture, row, col]);
  return (
    <canvas ref={canvas} className="look-loupe" width={SIDE} height={SIDE} aria-hidden="true" />
  );
}
