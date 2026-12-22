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
  /** Materials of the pixel whose spectrum was typed in. */
  unmeasured: readonly string[];
  /** Only the class of the pixel is known: the materials are those of its class. */
  byClass: boolean;
  picture: Picture | undefined;
}) {
  const { selection: s, facts, unmeasured, byClass } = props;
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
            <p>
              {byClass
                ? `This class wears spectra typed into the scene, not measured: ${unmeasured.map(materialName).join(', ')}.`
                : `${unmeasured.map(materialName).join(' and ')}: the spectrum was typed into the scene, not measured.`}
            </p>
          </Info>
        </p>
      )}
    </section>
  );
}
