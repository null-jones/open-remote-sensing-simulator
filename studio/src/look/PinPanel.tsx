/** The pixel looked at: where it is, what it shows and how much of it that is. */
import { Info, Readings, Value } from '../ui';
import type { Picture } from '../viewer/ImageCanvas';
import { format } from '../viewer/math';
import type { Selection } from '../viewer/useSelections';
import { Loupe } from './Loupe';
import { materialName } from './names';
import type { PinFacts } from './pins';

export function PinPanel(props: {
  selection: Selection;
  name: string;
  facts: PinFacts;
  /** The typed-in materials of the pixel or area, where they make up enough of it. */
  unmeasured: readonly string[];
  picture: Picture | undefined;
}) {
  const { selection: s, facts, unmeasured } = props;
  return (
    <section className="look-section" aria-label="Picked pixel">
      <div className="look-pixel">
        <Loupe
          picture={props.picture}
          row={s.row + Math.floor((s.rows - 1) / 2)}
          col={s.col + Math.floor((s.cols - 1) / 2)}
        />
        <h2>{props.name}</h2>
      </div>
      <Readings
        items={[
          ...facts.shares.map(
            // The heading names the largest.
            (m, i) =>
              [
                i ? materialName(m.material) : 'Share',
                <Value value={m.share * 100} digits={0} unit="%" />,
              ] as const,
          ),
          ...(facts.depth_m === undefined
            ? []
            : [['Depth', <Value value={facts.depth_m} digits={1} unit="m" />] as const]),
          ...(facts.shadow === undefined
            ? []
            : [['Shadow', <Value value={facts.shadow * 100} digits={0} unit="%" />] as const]),
          s.area
            ? (['Area', `${format(s.rows, 6)} × ${format(s.cols, 6)} px`] as const)
            : (['Pixel', `${s.row}, ${s.col}`] as const),
        ]}
      />
      {unmeasured.length > 0 && (
        <p className="look-typed">
          <span className="look-caution">≈ Not measured</span>
          <Info title="Not measured">
            <p>Typed into the scene, not measured: {unmeasured.map(materialName).join(', ')}.</p>
          </Info>
        </p>
      )}
    </section>
  );
}
