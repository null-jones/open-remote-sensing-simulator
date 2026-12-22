/** The pixel looked at: where it is, what it shows and how much of it that is. */
import { Readings, Value } from '../ui';
import type { Picture } from '../viewer/ImageCanvas';
import { format } from '../viewer/math';
import type { Selection } from '../viewer/useSelections';
import { Loupe } from './Loupe';
import type { PinFacts } from './pins';

export function PinPanel(props: {
  selection: Selection;
  facts: PinFacts;
  picture: Picture | undefined;
}) {
  const { selection: s, facts } = props;
  return (
    <section className="look-section" aria-label="Picked pixel">
      <div className="look-pixel">
        <Loupe
          picture={props.picture}
          row={s.row + Math.floor((s.rows - 1) / 2)}
          col={s.col + Math.floor((s.cols - 1) / 2)}
        />
        <h2>
          {s.area
            ? `Area ${s.slot + 1}`
            : (facts.material?.replaceAll('_', ' ') ?? `Pixel ${s.slot + 1}`)}
        </h2>
      </div>
      <Readings
        items={[
          ...(facts.share === undefined
            ? []
            : [['Share', <Value value={facts.share * 100} digits={0} unit="%" />] as const]),
          ...(facts.shadow === undefined
            ? []
            : [['Shadow', <Value value={facts.shadow * 100} digits={0} unit="%" />] as const]),
          s.area
            ? (['Area', `${format(s.rows, 6)} × ${format(s.cols, 6)} px`] as const)
            : (['Pixel', `${s.row}, ${s.col}`] as const),
        ]}
      />
    </section>
  );
}
