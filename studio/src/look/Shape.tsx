/** Pins differ by number and shape, not by colour alone. */
import { shapeOf } from '../viewer/shapes';
import { pinColor } from '../viewer/useSelections';

export function PinMark({ slot, area }: { slot: number; area?: boolean }) {
  const shape = area ? 'square' : shapeOf(slot);
  return (
    <span
      className="look-pin"
      data-shape={shape}
      style={{ '--pin': pinColor(slot) } as React.CSSProperties}
    >
      <span aria-hidden="true">{slot + 1}</span>
    </span>
  );
}
